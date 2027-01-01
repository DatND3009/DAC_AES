import hashlib
import json
import math
import random
import sys
from contextlib import nullcontext
from pathlib import Path

import gymnasium
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from hydra.utils import instantiate
from omegaconf import OmegaConf

from .._networks import mlp
from ..action_processing import RefinedActions
from ..coverage import Coverage
from ..replay import ReplayBuffer
from ..tracking import log_metrics, start_run, upload_and_prune, source_metadata
from ..visits import record_visits


class ActionValue(nn.Module):
    def __init__(self, width, observation_dim=2, action_dim=2):
        """Build an MLP mapping concatenated state/action inputs to one scalar."""
        super().__init__()
        self.model = mlp(observation_dim + action_dim, 1, width)

    def forward(self, state, action):
        """Return one scalar for each state-action pair."""
        inputs = torch.cat((state, action), dim=-1).to(self.model[0].weight.dtype)
        return self.model(inputs)


class Actor(nn.Module):
    def __init__(self, width, observation_dim=2, action_dim=2):
        """Build a Gaussian policy with a shared mean/log-standard-deviation output layer."""
        super().__init__()
        # Both upstream policies split one linear output into mean/log std.
        self.model = mlp(observation_dim, 2 * action_dim, width)

    def distribution(self, state):
        """Return a diagonal Gaussian with log standard deviations clipped to [-20, 2]."""
        mean, log_std = self.model(state.to(self.model[0].weight.dtype)).chunk(2, dim=-1)
        log_std = log_std.clamp(-20.0, 2.0)
        return torch.distributions.Normal(mean, log_std.exp())

    @staticmethod
    def squashed_log_prob(distribution, raw):
        """Return the joint log-density after the tanh change of variables."""
        log_jacobian = 2.0 * (math.log(2.0) - raw - F.softplus(-2.0 * raw))
        return (distribution.log_prob(raw) - log_jacobian).sum(dim=-1, keepdim=True)

    def sample(self, state):
        """Draw a reparameterized tanh action and return its joint log-density."""
        distribution = self.distribution(state)
        raw = distribution.rsample()
        return raw.tanh(), self.squashed_log_prob(distribution, raw)

    def log_prob(self, state, action):
        """Evaluate the joint log-density of supplied bounded actions."""
        distribution = self.distribution(state)
        action = action.to(distribution.loc.dtype)
        raw = torch.atanh(action.clamp(-1 + 1e-6, 1 - 1e-6))
        return self.squashed_log_prob(distribution, raw)


class DACActor(Actor):
    """Density conventions in seungyulhan/dac's GaussianPolicy."""

    @staticmethod
    def squashed_log_prob(distribution, raw):
        """Return the joint log-density after the tanh change of variables."""
        correction = (1.0 - raw.tanh().square() + 1e-6).log()
        return (distribution.log_prob(raw) - correction).sum(dim=-1, keepdim=True)

    def log_prob(self, state, action):
        """Evaluate replay-action log-density using the DAC 1e-3 inward shift."""
        # Upstream shrinks replay actions before applying atanh.
        distribution = self.distribution(state)
        action = action.to(distribution.loc.dtype)
        raw = torch.atanh(action - action.sign() * 1e-3)
        return self.squashed_log_prob(distribution, raw)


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
    """Apply target <- (1 - tau) * target + tau * online without gradients."""
    for param, target_param in zip(online.parameters(), target.parameters()):
        target_param.lerp_(param, tau)


class ActorCritic:
    actor_type = Actor

    def __init__(self, config, device, scheduler):
        """Initialize the actor, twin Q networks and their optimizers on device."""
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
        """Sample one action from the current state without retaining gradients."""
        action, _ = self.actor.sample(torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0))
        return action[0].cpu().numpy()

    @staticmethod
    def _mse(prediction, target):
        """Compute the MSE used by this agent."""
        return F.mse_loss(prediction, target)

    def critic_loss(self, q1, q2, target):
        """Return half the sum of the two Q-network MSE losses."""
        # Upstream uses a separate Adam for each Q. The parameter sets are
        # disjoint, so a joint optimizer with this sum gives the same gradients.
        return 0.5 * (self._mse(q1, target) + self._mse(q2, target))

    def metrics(self):
        """Return detached training scalars and the current entropy coefficient."""
        metrics = {name: value.item() for name, value in self.losses.items()}
        metrics["temperature"] = self.temperature
        if self.aes is not None:
            metrics.update(self.aes.scalars())
        return metrics


class DAC(ActorCritic):
    """Fixed-mixture DAC in reward/beta units, with the paper's min-Q actor."""

    actor_type = DACActor
    reward_normalized = True

    def __init__(self, config, device, mix_weight, temperature, scheduler=None, ratio_epsilon=1e-6):
        """Initialize fixed-alpha DAC, its ratio estimator and an independent target V."""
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
        """Estimate clipped R = alpha*pi / (alpha*pi + (1-alpha)*q), the discriminator posterior."""
        return self.ratio(state, action).sigmoid().clamp(self.ratio_epsilon, 1 - self.ratio_epsilon)

    def log_ratio(self, state, action):
        """Return log R for the clipped mixture-discriminator estimate."""
        return self.ratio_probability(state, action).log()

    def temperature_updates(self, mixture_entropy):
        """Return no entropy-controller update for fixed or AES-controlled beta."""
        return []

    @property
    def entropy_weight(self):
        """Return 1 in reward/beta units, otherwise the current beta."""
        return 1.0 if self.reward_normalized else self.temperature

    def scaled_reward(self, reward):
        """Divide reward by beta only when reward-normalized DAC is selected."""
        return reward / self.temperature if self.reward_normalized else reward

    def actor_objective(self, state, action, log_pi, log_ratio, q):
        """Average entropy_weight * alpha * (log_pi - log_R) - Q over policy actions."""
        return (self.entropy_weight*self.rho*(log_pi-log_ratio)-q).mean()

    def update(self, batch, step):
        """Update Q, actor, V and R using one shared policy sample per state."""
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
        value_loss = 0.5 * self._mse(self.value(state), value_target)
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


class DACRefine(RefinedActions, DAC):
    pass


class DACDynamicAlpha(DAC):
    """State-dependent mixture alpha (DAC Appendix C.1); fixed beta.

    The alpha network uses 0.5 + 0.49 * sigmoid(logit), with L2 on all
    weights and biases, as in seungyulhan/dac's mlp_alpha.
    """

    def __init__(self, config, device, temperature=1.0, control_coefficient=-4.0,
                 alpha_regularization=1e-3, ratio_epsilon=1e-6):
        """Add a state-dependent mixture-weight network and its L2 penalty."""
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
        """Map alpha-network logits to 0.5 + 0.49 * sigmoid(logit)."""
        return 0.5 + 0.49 * self.alpha_network(state).sigmoid()

    def alpha_objective(self, alpha, log_ratio_pi, log_pi, log_ratio_replay, log_pi_replay):
        """Minimize the alpha objective while detaching the actor and ratio terms."""
        # Hold actor/ratio fixed when minimizing over xi. Keep the explicit
        # log(alpha) dependence and replay clipping from the original TF loss.
        log_alpha = alpha.log()
        policy_surprise = log_ratio_pi.detach() - log_alpha - log_pi.detach()
        replay_surprise = log_ratio_replay.detach() - log_alpha - log_pi_replay.detach()
        entropy = alpha * policy_surprise + (1 - alpha) * replay_surprise.clamp(-self.action_dim, self.action_dim)
        return (entropy - alpha * self.control_coefficient).mean()

    def update(self, batch, step):
        """Update DAC and state-dependent alpha from the same replay minibatch."""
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
        value_loss = 0.5 * self._mse(self.value(state), value_target)
        actor_loss = (self.entropy_weight*rho*(log_pi-log_ratio_pi)
                      - torch.minimum(q1_pi, q2_pi)).mean()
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
        """Add beta and the alpha control coefficient to the training scalars."""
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
        """Add a log-beta controller targeting the clipped mixture-entropy estimate."""
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Initial beta must be finite and positive")
        if not math.isfinite(target_entropy):
            raise ValueError("target_entropy must be finite")
        super().__init__(config, device, mix_weight, temperature, ratio_epsilon=ratio_epsilon)
        self.target_entropy = target_entropy
        self.log_temperature = torch.tensor([math.log(temperature)], device=device, requires_grad=True)
        self.temperature_opt = torch.optim.Adam([self.log_temperature], lr=config.policy_lr)

    def temperature_updates(self, mixture_entropy):
        """Build the log-beta loss from detached mixture entropy minus its target."""
        # Gradient w.r.t. log(beta) is H_mix - H_target: an entropy deficit
        # increases beta. Detach keeps this loss from updating other networks.
        loss = (self.log_temperature * (mixture_entropy.detach() - self.target_entropy)).mean()
        self._temperature_loss = loss.detach()
        return [(self.temperature_opt, loss)]

    def update(self, batch, step):
        """Update DAC, then refresh beta from its optimized log-parameter."""
        super().update(batch, step)
        self.temperature = self.log_temperature.detach().exp().item()
        self.losses["temperature_loss"] = self._temperature_loss

    def metrics(self):
        """Include beta and target mixture entropy in the training scalars."""
        return {**super().metrics(), "beta": self.temperature, "target_entropy": self.target_entropy}


class DACDynamicAlphaBeta(DACDynamicAlpha):
    """State-dependent DAC alpha plus automatic beta targeting mixture entropy."""

    reward_normalized = False

    def __init__(self, config, device, temperature=1.0, target_entropy=-2.0,
                 control_coefficient=-4.0, alpha_regularization=1e-3, ratio_epsilon=1e-6):
        """Combine state-dependent alpha with automatic mixture-entropy beta."""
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
        """Reuse the mixture-entropy controller for log beta."""
        return DACDynamicBeta.temperature_updates(self, mixture_entropy)

    def update(self, batch, step):
        """Update dynamic-alpha DAC and refresh the optimized beta value."""
        super().update(batch, step)
        self.temperature = self.log_temperature.detach().exp().item()
        self.losses["temperature_loss"] = self._temperature_loss

    def metrics(self):
        """Add the target mixture entropy to the dynamic-alpha metrics."""
        return {**super().metrics(), "target_entropy": self.target_entropy}


class DACDynamicAlphaRefine(RefinedActions, DACDynamicAlpha):
    pass


class DACDynamicBetaRefine(RefinedActions, DACDynamicBeta):
    pass


class DACDynamicAlphaBetaRefine(RefinedActions, DACDynamicAlphaBeta):
    pass


def train(cfg, output):
    """Run one configured experiment with local outputs and optional W&B upload."""
    if output.exists():
        raise FileExistsError(f"Run directory already exists: {output}")
    with start_run(cfg) as run:
        if run is not None:
            run.define_metric("env_step")
            for prefix in ("train", "exploration", "aes"):
                run.define_metric(f"{prefix}/*", step_metric="env_step")
        train_environment(cfg, output, run)
        if run is not None:
            upload_and_prune(run, output, cfg.wandb_cfg)


def train_environment(cfg, output, run):
    """Collect transitions, update the agent and save metrics, visits and actor weights."""
    tr = cfg.training
    if min(tr.total_steps, tr.buffer_size, tr.batch_size, tr.log_every) < 1:
        raise ValueError("Training steps, buffer, batch size and frequencies must be positive")
    if tr.learning_starts < 0:
        raise ValueError("learning_starts must be nonnegative")
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if tr.cuda and torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(tr.cpu_threads)

    env = instantiate(cfg.env)
    state, reset_info = env.reset(seed=cfg.seed)
    env.action_space.seed(cfg.seed)
    if (not isinstance(env.observation_space, gymnasium.spaces.Box)
            or not isinstance(env.action_space, gymnasium.spaces.Box)
            or len(env.observation_space.shape) != 1 or len(env.action_space.shape) != 1):
        raise ValueError("Current agents require flat continuous observation/action spaces")
    observation_dim, action_dim = env.observation_space.shape[0], env.action_space.shape[0]
    if not (np.all(env.action_space.low == -1) and np.all(env.action_space.high == 1)):
        raise ValueError("Current policies require action bounds [-1, 1]; use an action-rescaling wrapper")
    agent_config = OmegaConf.merge(OmegaConf.to_container(tr, resolve=True),
                                  {"observation_dim": observation_dim, "action_dim": action_dim})
    agent_spec = OmegaConf.create(OmegaConf.to_container(cfg.variant.agent, resolve=True))
    agent_spec.config = agent_config
    agent = instantiate(agent_spec, device=device)
    if hasattr(agent, 'configure_environment'):
        agent.configure_environment(env)
    replay = ReplayBuffer(tr.buffer_size, cfg.seed, device, observation_dim, action_dim,
                          coordinate_dtype=getattr(env, 'coordinate_dtype', np.float32),
                          store_action_phase=hasattr(agent, 'set_action_phase') and hasattr(env, 'prepare_step'))
    coverage = Coverage(env, tr.total_steps)

    output.mkdir(parents=True, exist_ok=False)
    metadata = {"config": OmegaConf.to_container(cfg, resolve=True), "device": str(device),
                "python": sys.version.split()[0], "gymnasium": gymnasium.__version__,
                "torch": torch.__version__, "numpy": np.__version__,
                "layout": getattr(env, "layout", type(env).__name__), "observation_transform": "identity",
                "implementation": "pytorch_port",
                "observation_dim": observation_dim, "action_dim": action_dim,
                "critic_convention": "reward_divided_by_beta" if getattr(agent, "reward_normalized", False)
                                     else "beta_times_entropy",
                "source_sha256": {str(p.relative_to(Path(__file__).resolve().parents[1])): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted(Path(__file__).resolve().parents[1].rglob("*.py"))}}
    if coverage.enabled:
        metadata["visit_history"] = {"file": "visited_cells.npy", "grid_shape": list(coverage.shape),
                                     "encoding": "cell_id = y * width + x; one post-action visit per step"}
    if hasattr(agent, 'process_action'):
        metadata['action_processing'] = {
            'method': 'salpha_first_contact_backoff',
            'proposal': 'diagonal_gaussian',
            'log_prob': 'gaussian_interior_radial_face_integral_backoff_jacobian',
            'wall_backoff': env.wall_backoff,
            'wall_backoff_near_wall': 'half_remaining_normal_distance',
            'density_source': 'omron-sinicx/action-constrained-RL-benchmark@c6c09f8c22740c40b573f7e04afd37288cb0b31e',
            'density_function': 'alpha_distribution.radial_integral_gaussian',
            'action_bounds': [-1, 1],
            'replay_action': 'processed', 'loss_action': 'processed',
            'execution': 'processed_displacement_without_second_collision_projection',
            'coordinate_dtype': 'float64'}
        metadata['action_processing']['numerics_version'] = tr.action_processing_version
        metadata['action_processing']['replay_geometry'] = 'layout_at_collection' if env.door_drift else 'static'
    elif getattr(env,'layout',None)=='maze_custom_v6':
        metadata['action_processing']={
            'method':'tanh_legacy_gridmap','proposal':'diagonal_gaussian',
            'log_prob':'tanh_change_of_variables','replay_action':'tanh',
            'loss_action':'tanh','execution':'original_gridmap_try_move',
            'coordinate_dtype':'float64'}
    if run is not None:
        metadata["wandb_run_id"] = run.id
    metadata["source"] = source_metadata()
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"{cfg.mode.name}/{cfg.variant.name}, seed={cfg.seed}, device={device}", flush=True)

    snapshots = set(tr.heatmap_steps) | set(coverage.phase_starts[1:]) | {tr.total_steps}
    total_reward = episode_reward = 0.0
    episode_length = completed_episodes = 0
    target_hits = np.zeros(len(getattr(env, "target_cells", [])), dtype=int)

    def write_episode(log, step, event, **values):
        """Write and flush one episode boundary record."""
        log.write(json.dumps({"step": step, "event": event, **values}) + "\n")
        log.flush()

    with (
        (record_visits(output / "visited_cells.npy", tr.total_steps, coverage.shape)
         if coverage.enabled else nullcontext(None)) as visits,
        (output / "coverage.jsonl").open("w", encoding="utf-8") as log,
        (output / "episodes.jsonl").open("w", encoding="utf-8") as episode_log,
        (output / "events.jsonl").open("w", encoding="utf-8") as event_log,
    ):
        write_episode(episode_log, 0, "start", **reset_info)
        for step in range(1, tr.total_steps + 1):
            action_context = ()
            if hasattr(env, 'prepare_step'):
                state, phase = env.prepare_step()
                if hasattr(agent, 'set_action_phase'):
                    agent.set_action_phase(phase)
                    action_context = (phase,)
            # The upstream maze exposes raw (x, y); no extra rescaling is applied.
            action = env.action_space.sample() if step <= tr.learning_starts else agent.action(state)
            if step <= tr.learning_starts and hasattr(agent, 'process_action'):
                action = agent.process_action(state, action)
            next_state, reward, terminated, truncated, info = env.step(action)
            replay.add(state, action, reward, next_state, terminated, *action_context)

            cell = coverage.record(next_state, info, step)
            if visits is not None:
                visits[step - 1] = cell
            total_reward += reward
            episode_reward += reward
            episode_length += 1
            hit = info.get("target_hit", -1)
            if info.get("door_changed", False):
                event_log.write(json.dumps({"step": step, "event": "door_change", "phase": info["phase"],
                                            "door_openings": info["door_openings"],
                                            "door_projection": info.get("door_projection"),
                                            **info.get("door_change_details", {})}) + "\n")
            for event in info.get("events", ()):
                event_log.write(json.dumps({"step": step, **event}) + "\n")
            if hit >= 0:
                target_hits[hit] += 1
                event_log.write(json.dumps({"step": step, "event": "target_hit", "target": hit, "reward": reward}) + "\n")

            state = next_state
            if terminated or truncated:
                completed_episodes += 1
                write_episode(episode_log, step, "end", episode=completed_episodes - 1,
                              length=episode_length, episode_return=episode_reward,
                              unique_targets=info.get("unique_targets", 0))
                episode_reward = 0.0
                episode_length = 0
                if step < tr.total_steps:
                    state, reset_info = env.reset()
                    write_episode(episode_log, step, "start", **reset_info)
            if step > tr.learning_starts:
                agent.update(replay.sample(tr.batch_size), step - 1)
            if step % tr.log_every == 0 or step in snapshots:
                row = {"step": step, **coverage.metrics(info), "total_reward": total_reward,
                       "completed_episodes": completed_episodes, **agent.metrics()}
                row.update({f"target_{i}_hits": int(value) for i, value in enumerate(target_hits)})
                log.write(json.dumps(row, allow_nan=False) + "\n")
                if visits is not None:
                    visits.flush()
                event_log.flush()
                log.flush()
                log_metrics(run, row)
                print(f"step={step} cells={row.get('visited_cells', '-')} reward={total_reward:g} "
                      f"temperature={row['temperature']:.5g}", flush=True)
            if step in snapshots:
                coverage.snapshot(output / f"visits_{step:06d}.npz")

    summary = {"total_steps": tr.total_steps, "total_reward": total_reward,
               "completed_episodes": completed_episodes, "target_hits": target_hits.tolist(),
               **coverage.summary(tr.total_steps)}
    torch.save(agent.actor.state_dict(), output / "actor.pt")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    env.close()
    print(f"Results: {output}")


if __name__ == "__main__":
    from ._cli import launch

    launch(train, 'dac')
