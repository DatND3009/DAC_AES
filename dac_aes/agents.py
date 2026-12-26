import copy
import math

import torch
from torch.nn import functional as F

from .networks import ActionValue, Actor, DACActor, SAC2018Actor, mlp


def optimize_all(updates):
    """Compute all gradients before changing parameters, as in the TF graphs."""
    gradients = []
    for index, (optimizer, loss) in enumerate(updates):
        parameters = [p for group in optimizer.param_groups for p in group["params"]]
        grads = torch.autograd.grad(loss, parameters, retain_graph=index + 1 < len(updates))
        gradients.append((optimizer, parameters, grads))
    for optimizer, parameters, grads in gradients:
        optimizer.zero_grad(set_to_none=True)
        for parameter, grad in zip(parameters, grads):
            parameter.grad = grad
        optimizer.step()


@torch.no_grad()
def soft_update(online, target, tau):
    for param, target_param in zip(online.parameters(), target.parameters()):
        target_param.lerp_(param, tau)


class ActorCritic:
    actor_type = Actor

    def __init__(self, config, device, scheduler):
        self.device, self.config = device, config
        self.observation_dim = getattr(config, "observation_dim", 2)
        self.action_dim = getattr(config, "action_dim", 2)
        self.actor = self.actor_type(config.hidden_dim, self.observation_dim, self.action_dim).to(device)
        self.q1 = ActionValue(config.hidden_dim, self.observation_dim, self.action_dim).to(device)
        self.q2 = ActionValue(config.hidden_dim, self.observation_dim, self.action_dim).to(device)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=config.policy_lr)
        self.q_opt = torch.optim.Adam([*self.q1.parameters(), *self.q2.parameters()], lr=config.q_lr)
        self.aes = scheduler
        self.losses = {}

    @torch.no_grad()
    def action(self, state):
        action, _ = self.actor.sample(torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0))
        return action[0].cpu().numpy()

    @staticmethod
    def critic_loss(q1, q2, target):
        # Upstream uses a separate Adam for each Q. The parameter sets are
        # disjoint, so a joint optimizer with this sum gives the same gradients.
        return 0.5 * (F.mse_loss(q1, target) + F.mse_loss(q2, target))

    def metrics(self):
        metrics = {name: value.item() for name, value in self.losses.items()}
        metrics["temperature"] = self.temperature
        if self.aes is not None:
            metrics.update(self.aes.scalars())
        return metrics

    def actor_loss(self, state, action, terms):
        return terms.mean()


class SAC(ActorCritic):
    """SAC v2: twin Q/Q targets, automatic temperature, no V network."""

    def __init__(self, config, device, scheduler=None):
        super().__init__(config, device, scheduler)
        self.q1_target = copy.deepcopy(self.q1).requires_grad_(False)
        self.q2_target = copy.deepcopy(self.q2).requires_grad_(False)
        self.temperature = self.aes.value if self.aes is not None else 1.0
        if self.aes is None:
            self.log_temperature = torch.zeros(1, device=device, requires_grad=True)
            self.temperature_opt = torch.optim.Adam([self.log_temperature], lr=config.policy_lr)

    def update(self, batch, step):
        state, action, reward, next_state, done = batch
        discount = self.config.gamma * (1 - done)
        with torch.no_grad():
            next_action, next_log_pi = self.actor.sample(next_state)
            next_q = torch.minimum(self.q1_target(next_state, next_action),
                                   self.q2_target(next_state, next_action))
            target = reward + discount * (next_q - self.temperature * next_log_pi)
        q1, q2 = self.q1(state, action), self.q2(state, action)
        if self.aes is not None:
            self.temperature = self.aes.update(torch.cat((q1.detach() - target, q2.detach() - target)))
            target = reward + discount * (next_q - self.temperature * next_log_pi)
        critic_loss = self.critic_loss(q1, q2, target)

        new_action, log_pi = self.actor.sample(state)
        q = torch.minimum(self.q1(state, new_action), self.q2(state, new_action))
        actor_loss = self.actor_loss(state, new_action, self.temperature * log_pi - q)
        updates = [(self.q_opt, critic_loss), (self.actor_opt, actor_loss)]
        self.losses = {"critic_loss": critic_loss.detach(), "actor_loss": actor_loss.detach(),
                       "policy_entropy": -log_pi.detach().mean()}
        if self.aes is None:
            # Original log-alpha loss; target entropy = -dim(action).
            temperature_loss = -(self.log_temperature * (log_pi.detach() - action.shape[-1])).mean()
            updates.append((self.temperature_opt, temperature_loss))
            self.losses["temperature_loss"] = temperature_loss.detach()
        optimize_all(updates)
        if self.aes is None:
            self.temperature = self.log_temperature.detach().exp().item()
        # One policy/temperature update per critic update, without AES's delay.
        soft_update(self.q1, self.q1_target, self.config.tau)
        soft_update(self.q2, self.q2_target, self.config.tau)


class SAC_2018(ActorCritic):
    """Original SAC: twin Q, V/target V, fixed entropy coefficient of one.

    Source: https://github.com/haarnoja/sac/blob/master/sac/algos/sac.py
    GaussianPolicy, uniform action prior, reparameterized policy gradients.
    The common training config supplies the maze experiment's hyperparameters.
    """

    actor_type = SAC2018Actor

    def __init__(self, config, device, reward_scale=1.0):
        if not math.isfinite(reward_scale) or reward_scale <= 0:
            raise ValueError("reward_scale must be finite and positive")
        super().__init__(config, device, scheduler=None)
        self.reward_scale = reward_scale
        self.temperature = 1.0
        self.value = mlp(self.observation_dim, 1, config.hidden_dim).to(device)
        # Upstream creates target V separately and calls its Polyak op once
        # in _init_training, rather than making a hard copy of online V.
        self.value_target = mlp(self.observation_dim, 1, config.hidden_dim).to(device).requires_grad_(False)
        self.value_opt = torch.optim.Adam(self.value.parameters(), lr=config.q_lr)
        soft_update(self.value, self.value_target, config.tau)

    def update(self, batch, step):
        state, action, reward, next_state, done = batch
        with torch.no_grad():
            target = (self.reward_scale * reward
                      + self.config.gamma * (1 - done) * self.value_target(next_state))
        critic_loss = self.critic_loss(self.q1(state, action), self.q2(state, action), target)

        # One policy sample is shared by the actor and value losses upstream.
        new_action, log_pi = self.actor.sample(state)
        q1_pi = self.q1(state, new_action)
        q2_pi = self.q2(state, new_action)
        value_target = (torch.minimum(q1_pi, q2_pi) - log_pi).detach()
        value_loss = 0.5 * F.mse_loss(self.value(state), value_target)
        # Keep Q1 here: this is the actor loss in the original SAC repository.
        # GaussianPolicy does not register Normal.reg_loss_t in the TF
        # REGULARIZATION_LOSSES collection, so no extra penalty is applied.
        actor_loss = (log_pi - q1_pi).mean()
        optimize_all([(self.q_opt, critic_loss), (self.actor_opt, actor_loss),
                      (self.value_opt, value_loss)])
        soft_update(self.value, self.value_target, self.config.tau)
        self.losses = {"critic_loss": critic_loss.detach(), "actor_loss": actor_loss.detach(),
                       "value_loss": value_loss.detach(), "policy_entropy": -log_pi.detach().mean()}


class DAC(ActorCritic):
    """Fixed-mixture DAC in reward/beta units, with the paper's min-Q actor."""

    actor_type = DACActor
    reward_normalized = True

    def __init__(self, config, device, mix_weight, temperature, scheduler=None, ratio_epsilon=1e-6):
        if not 0 < mix_weight < 1 or temperature <= 0:
            raise ValueError("Invalid DAC mixture weight or temperature")
        if not torch.finfo(torch.float32).eps <= ratio_epsilon < 0.5:
            raise ValueError("ratio_epsilon must be representable in float32 and less than 0.5")
        super().__init__(config, device, scheduler)
        self.rho = mix_weight
        self.ratio_epsilon = ratio_epsilon
        self.temperature = self.aes.value if self.aes is not None else temperature
        self.value = mlp(self.observation_dim, 1, config.hidden_dim).to(device)
        # The published DAC code initializes target V independently, then runs
        # one Polyak update at initialization (SAC v2 instead uses a hard copy).
        self.value_target = mlp(self.observation_dim, 1, config.hidden_dim).to(device).requires_grad_(False)
        self.ratio = ActionValue(config.hidden_dim, self.observation_dim, self.action_dim).to(device)
        self.value_opt = torch.optim.Adam(self.value.parameters(), lr=config.q_lr)
        self.ratio_opt = torch.optim.Adam(self.ratio.parameters(), lr=config.q_lr)
        soft_update(self.value, self.value_target, self.config.tau)

    def ratio_probability(self, state, action):
        return self.ratio(state, action).sigmoid().clamp(self.ratio_epsilon, 1 - self.ratio_epsilon)

    def log_ratio(self, state, action):
        return self.ratio_probability(state, action).log()

    def temperature_updates(self, mixture_entropy):
        return []

    @property
    def entropy_weight(self):
        return 1.0 if self.reward_normalized else self.temperature

    def scaled_reward(self, reward):
        return reward / self.temperature if self.reward_normalized else reward

    def actor_objective(self, state, action, log_pi, log_ratio, q):
        return self.actor_loss(state, action, self.entropy_weight*self.rho*(log_pi-log_ratio)-q)

    def update(self, batch, step):
        state, action, reward, next_state, done = batch
        with torch.no_grad():
            target = self.scaled_reward(reward) + (1 - done) * self.config.gamma * self.value_target(next_state)
        q1, q2 = self.q1(state, action), self.q2(state, action)
        if self.aes is not None:
            self.temperature = self.aes.update(torch.cat((q1.detach() - target, q2.detach() - target)))
            with torch.no_grad():
                target = self.scaled_reward(reward) + (1 - done) * self.config.gamma * self.value_target(next_state)
        critic_loss = self.critic_loss(q1, q2, target)

        # The upstream TF graph shares this policy sample across all losses.
        new_action, log_pi = self.actor.sample(state)
        ratio_pi = self.ratio_probability(state, new_action)
        ratio_replay = self.ratio_probability(state, action)
        log_ratio_pi = ratio_pi.log()
        log_ratio_replay = ratio_replay.log()
        ratio_loss = -(self.rho * log_ratio_pi
                       + (1 - self.rho) * torch.log1p(-ratio_replay)).mean()

        q1_pi, q2_pi = self.q1(state, new_action), self.q2(state, new_action)
        with torch.no_grad():
            surprise_pi = log_ratio_pi - math.log(self.rho) - log_pi
            surprise_replay = log_ratio_replay - math.log(self.rho) - self.actor.log_prob(state, action)
            action_dim = action.shape[-1]
            entropy = self.rho * surprise_pi + (1 - self.rho) * surprise_replay.clamp(-action_dim, action_dim)
            value_target = torch.minimum(q1_pi, q2_pi) + self.entropy_weight * entropy
        value_loss = 0.5 * F.mse_loss(self.value(state), value_target)
        # The paper specifies clipped double Q for the actor as well as V.
        actor_loss = self.actor_objective(state, new_action, log_pi, log_ratio_pi,
                                          torch.minimum(q1_pi, q2_pi))
        updates = [(self.q_opt, critic_loss), (self.actor_opt, actor_loss),
                   (self.value_opt, value_loss), (self.ratio_opt, ratio_loss)]
        updates.extend(self.temperature_updates(entropy))
        optimize_all(updates)
        soft_update(self.value, self.value_target, self.config.tau)
        self.losses = {"critic_loss": critic_loss.detach(), "actor_loss": actor_loss.detach(),
                       "value_loss": value_loss.detach(), "ratio_loss": ratio_loss.detach(),
                       "mixture_entropy": entropy.mean(), "policy_entropy": -log_pi.detach().mean()}


class RefinedActions:
    from .action_processing import RefinedDACActor as actor_type

    def actor_loss(self, state, action, terms):
        at_boundary = self.actor.processor.boundary_quadrants(state).any(-1)
        if not at_boundary.any().item():
            return terms.mean()
        source = tuple(t[at_boundary] for t in self.actor._sample_source)
        processor = self.actor.processor
        phases = processor.batch_phases
        with processor.context(None if phases is None else phases[at_boundary]):
            score = self.actor.log_prob(state[at_boundary], action[at_boundary].detach(), source=source)
        with torch.no_grad():
            selected_state = state[at_boundary]
            if hasattr(self, 'value'):
                baseline = self.value(selected_state)
            else:
                zero = torch.zeros_like(action[at_boundary])
                baseline = torch.minimum(self.q1(selected_state, zero), self.q2(selected_state, zero))
            advantage = terms[at_boundary]+baseline
        return (terms[~at_boundary].sum()+(score*advantage).sum())/len(state)

    def update(self, batch, step):
        phases = batch[5].squeeze(-1).long() if len(batch) == 6 else None
        with self.actor.processor.context(phases):
            return super().update(batch[:5], step)

    def set_action_phase(self, phase):
        self.actor.processor.set_phase(phase)

    def configure_environment(self, env):
        if getattr(self.config, 'cuda', False) and torch.device(self.device).type != 'cuda':
            raise RuntimeError('Refine requested CUDA but PyTorch cannot use it; CPU fallback is disabled')
        self.actor.configure(env.make_action_processor().to(self.device))

    @torch.no_grad()
    def action(self, state):
        state = torch.as_tensor(state, dtype=torch.float64, device=self.device).unsqueeze(0)
        action = self.actor.sample_action(state)
        return action[0].cpu().numpy()

    @torch.no_grad()
    def process_action(self, state, action):
        state = torch.as_tensor(state, dtype=torch.float64, device=self.device).unsqueeze(0)
        action = torch.as_tensor(action, dtype=torch.float64, device=self.device).unsqueeze(0)
        return self.actor.process(state, action)[0].cpu().numpy()


class DACRefine(RefinedActions, DAC):
    pass


class SACRefine(RefinedActions, SAC):
    pass


class DACDynamicAlpha(DAC):
    """State-dependent mixture alpha (DAC Appendix C.1); fixed beta.

    The alpha network uses 0.5 + 0.49 * sigmoid(logit), with L2 on all
    weights and biases, as in seungyulhan/dac's mlp_alpha.
    """

    def __init__(self, config, device, temperature=1.0, control_coefficient=-4.0,
                 alpha_regularization=1e-3, ratio_epsilon=1e-6):
        if not math.isfinite(control_coefficient):
            raise ValueError("control_coefficient must be finite")
        if not math.isfinite(alpha_regularization) or alpha_regularization < 0:
            raise ValueError("alpha_regularization must be finite and nonnegative")
        super().__init__(config, device, mix_weight=0.5, temperature=temperature,
                         ratio_epsilon=ratio_epsilon)
        self.control_coefficient = control_coefficient
        self.alpha_regularization = alpha_regularization
        self.alpha_network = mlp(self.observation_dim, 1, config.hidden_dim).to(device)
        self.alpha_opt = torch.optim.Adam(self.alpha_network.parameters(), lr=config.policy_lr)

    def mixture_alpha(self, state):
        return 0.5 + 0.49 * self.alpha_network(state).sigmoid()

    def alpha_objective(self, alpha, log_ratio_pi, log_pi, log_ratio_replay, log_pi_replay):
        # Hold actor/ratio fixed when minimizing over xi. Keep the explicit
        # log(alpha) dependence and replay clipping from the original TF loss.
        log_alpha = alpha.log()
        policy_surprise = log_ratio_pi.detach() - log_alpha - log_pi.detach()
        replay_surprise = log_ratio_replay.detach() - log_alpha - log_pi_replay.detach()
        entropy = alpha * policy_surprise + (1 - alpha) * replay_surprise.clamp(-self.action_dim, self.action_dim)
        return (entropy - alpha * self.control_coefficient).mean()

    def update(self, batch, step):
        state, action, reward, next_state, done = batch
        alpha = self.mixture_alpha(state)
        rho = alpha.detach()
        with torch.no_grad():
            target = self.scaled_reward(reward) + (1 - done) * self.config.gamma * self.value_target(next_state)
        critic_loss = self.critic_loss(self.q1(state, action), self.q2(state, action), target)
        new_action, log_pi = self.actor.sample(state)
        ratio_pi = self.ratio_probability(state, new_action)
        ratio_replay = self.ratio_probability(state, action)
        log_ratio_pi, log_ratio_replay = ratio_pi.log(), ratio_replay.log()
        ratio_loss = -(rho * log_ratio_pi + (1 - rho) * torch.log1p(-ratio_replay)).mean()
        q1_pi, q2_pi = self.q1(state, new_action), self.q2(state, new_action)
        with torch.no_grad():
            log_pi_replay = self.actor.log_prob(state, action)
            surprise_pi = log_ratio_pi - rho.log() - log_pi
            surprise_replay = log_ratio_replay - rho.log() - log_pi_replay
            entropy = rho * surprise_pi + (1 - rho) * surprise_replay.clamp(-self.action_dim, self.action_dim)
            value_target = torch.minimum(q1_pi, q2_pi) + self.entropy_weight * entropy
        value_loss = 0.5 * F.mse_loss(self.value(state), value_target)
        actor_loss = self.actor_loss(state, new_action,
                                     self.entropy_weight*rho*(log_pi-log_ratio_pi)
                                     - torch.minimum(q1_pi, q2_pi))
        alpha_loss = self.alpha_objective(alpha, log_ratio_pi, log_pi, log_ratio_replay, log_pi_replay)
        alpha_reg = 0.5 * self.alpha_regularization * sum(p.square().sum() for p in self.alpha_network.parameters())
        updates = [(self.q_opt, critic_loss), (self.actor_opt, actor_loss),
                   (self.value_opt, value_loss), (self.ratio_opt, ratio_loss),
                   (self.alpha_opt, alpha_loss + alpha_reg)]
        updates.extend(self.temperature_updates(entropy))
        optimize_all(updates)
        soft_update(self.value, self.value_target, self.config.tau)
        self.losses = {"critic_loss": critic_loss.detach(), "actor_loss": actor_loss.detach(),
                       "value_loss": value_loss.detach(), "ratio_loss": ratio_loss.detach(),
                       "alpha_loss": alpha_loss.detach(), "alpha_reg_loss": alpha_reg.detach(),
                       "alpha_mean": rho.mean(), "alpha_min": rho.min(), "alpha_max": rho.max(),
                       "mixture_entropy": entropy.mean(), "policy_entropy": -log_pi.detach().mean()}

    def metrics(self):
        return {**super().metrics(), "beta": self.temperature,
                "alpha_control_coefficient": self.control_coefficient}


class DACDynamicBeta(DAC):
    """DAC with fixed mixture alpha and automatic beta targeting mixture entropy.

    The controller uses the same clipped policy/replay entropy estimate as
    the value target. target_entropy is a lower bound on this estimate.
    """

    reward_normalized = False

    def __init__(self, config, device, mix_weight=0.5, temperature=1.0,
                 target_entropy=-2.0, ratio_epsilon=1e-6):
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Initial beta must be finite and positive")
        if not math.isfinite(target_entropy):
            raise ValueError("target_entropy must be finite")
        super().__init__(config, device, mix_weight, temperature, ratio_epsilon=ratio_epsilon)
        self.target_entropy = target_entropy
        self.log_temperature = torch.tensor([math.log(temperature)], device=device, requires_grad=True)
        self.temperature_opt = torch.optim.Adam([self.log_temperature], lr=config.policy_lr)

    def temperature_updates(self, mixture_entropy):
        # Gradient w.r.t. log(beta) is H_mix - H_target: an entropy deficit
        # increases beta. Detach keeps this loss from updating other networks.
        loss = (self.log_temperature * (mixture_entropy.detach() - self.target_entropy)).mean()
        self._temperature_loss = loss.detach()
        return [(self.temperature_opt, loss)]

    def update(self, batch, step):
        super().update(batch, step)
        self.temperature = self.log_temperature.detach().exp().item()
        self.losses["temperature_loss"] = self._temperature_loss

    def metrics(self):
        return {**super().metrics(), "beta": self.temperature, "target_entropy": self.target_entropy}


class DACDynamicAlphaBeta(DACDynamicAlpha):
    """State-dependent DAC alpha plus automatic beta targeting mixture entropy."""

    reward_normalized = False

    def __init__(self, config, device, temperature=1.0, target_entropy=-2.0,
                 control_coefficient=-4.0, alpha_regularization=1e-3, ratio_epsilon=1e-6):
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Initial beta must be finite and positive")
        if not math.isfinite(target_entropy):
            raise ValueError("target_entropy must be finite")
        super().__init__(config, device, temperature, control_coefficient,
                         alpha_regularization, ratio_epsilon)
        self.target_entropy = target_entropy
        self.log_temperature = torch.tensor([math.log(temperature)], device=device, requires_grad=True)
        self.temperature_opt = torch.optim.Adam([self.log_temperature], lr=config.policy_lr)

    def temperature_updates(self, mixture_entropy):
        return DACDynamicBeta.temperature_updates(self, mixture_entropy)

    def update(self, batch, step):
        super().update(batch, step)
        self.temperature = self.log_temperature.detach().exp().item()
        self.losses["temperature_loss"] = self._temperature_loss

    def metrics(self):
        return {**super().metrics(), "target_entropy": self.target_entropy}


class DACDynamicAlphaRefine(RefinedActions, DACDynamicAlpha):
    pass


class DACDynamicBetaRefine(RefinedActions, DACDynamicBeta):
    pass


class DACDynamicAlphaBetaRefine(RefinedActions, DACDynamicAlphaBeta):
    pass
