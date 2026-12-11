import copy
import math

import torch
from torch.nn import functional as F

from .networks import ActionValue, Actor, mlp


def optimize(optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


@torch.no_grad()
def soft_update(online, target, tau):
    for param, target_param in zip(online.parameters(), target.parameters()):
        target_param.lerp_(param, tau)


class ActorCritic:
    def __init__(self, config, device, scheduler):
        self.device, self.config = device, config
        self.actor = Actor(config.hidden_dim).to(device)
        self.q1 = ActionValue(config.hidden_dim).to(device)
        self.q2 = ActionValue(config.hidden_dim).to(device)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=config.policy_lr)
        self.q_opt = torch.optim.Adam([*self.q1.parameters(), *self.q2.parameters()], lr=config.q_lr)
        self.aes = scheduler

    @torch.no_grad()
    def action(self, state):
        action, _ = self.actor.sample(torch.as_tensor(state, device=self.device).unsqueeze(0))
        return action[0].cpu().numpy()

    def critic_update(self, q1, q2, target):
        loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        optimize(self.q_opt, loss)
        return loss.detach()

    def metrics(self):
        metrics = {name: value.item() for name, value in self.losses.items()}
        metrics["temperature"] = self.temperature
        if self.aes is not None:
            metrics.update(self.aes.scalars())
        return metrics


class SAC(ActorCritic):
    def __init__(self, config, device, policy_frequency, scheduler=None):
        if policy_frequency < 1:
            raise ValueError("policy_frequency must be positive")
        super().__init__(config, device, scheduler)
        self.policy_frequency = policy_frequency
        self.q1_target = copy.deepcopy(self.q1).requires_grad_(False)
        self.q2_target = copy.deepcopy(self.q2).requires_grad_(False)
        self.temperature = self.aes.value if self.aes is not None else 1.0
        if self.aes is None:
            self.log_temperature = torch.zeros(1, device=device, requires_grad=True)
            self.temperature_opt = torch.optim.Adam([self.log_temperature], lr=config.q_lr)
        self.losses = {}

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
        self.losses["critic_loss"] = self.critic_update(q1, q2, target)

        # Match the delayed actor schedule in the AES release.
        if step % self.policy_frequency == 0:
            self.q1.requires_grad_(False)
            self.q2.requires_grad_(False)
            for _ in range(self.policy_frequency):
                new_action, log_pi = self.actor.sample(state)
                q = torch.minimum(self.q1(state, new_action), self.q2(state, new_action))
                actor_loss = (self.temperature * log_pi - q).mean()
                optimize(self.actor_opt, actor_loss)
                self.losses["actor_loss"] = actor_loss.detach()
                self.losses["policy_entropy"] = -log_pi.detach().mean()
                if self.aes is None:
                    with torch.no_grad():
                        _, log_pi = self.actor.sample(state)
                    temperature_loss = (-self.log_temperature.exp() * (log_pi - 2)).mean()
                    optimize(self.temperature_opt, temperature_loss)
                    self.temperature = self.log_temperature.detach().exp().item()
                    self.losses["temperature_loss"] = temperature_loss.detach()
            self.q1.requires_grad_(True)
            self.q2.requires_grad_(True)
        soft_update(self.q1, self.q1_target, self.config.tau)
        soft_update(self.q2, self.q2_target, self.config.tau)


class DAC(ActorCritic):
    def __init__(self, config, device, mix_weight, temperature, scheduler=None):
        if not 0 < mix_weight < 1 or temperature <= 0:
            raise ValueError("Invalid DAC mixture weight or temperature")
        super().__init__(config, device, scheduler)
        self.rho = mix_weight
        self.temperature = self.aes.value if self.aes is not None else temperature
        self.value = mlp(2, 1, config.hidden_dim).to(device)
        self.value_target = copy.deepcopy(self.value).requires_grad_(False)
        self.ratio = ActionValue(config.hidden_dim).to(device)
        self.value_opt = torch.optim.Adam(self.value.parameters(), lr=config.q_lr)
        self.ratio_opt = torch.optim.Adam(self.ratio.parameters(), lr=config.q_lr)
        self.losses = {}

    def log_ratio(self, state, action):
        return F.logsigmoid(self.ratio(state, action)).clamp(math.log(1e-6), math.log1p(-1e-6))

    def update(self, batch, step):
        state, action, reward, next_state, done = batch
        with torch.no_grad():
            target = reward + (1 - done) * self.config.gamma * self.value_target(next_state)
            policy_action, _ = self.actor.sample(state)
        q1, q2 = self.q1(state, action), self.q2(state, action)
        if self.aes is not None:
            self.temperature = self.aes.update(torch.cat((q1.detach() - target, q2.detach() - target)))
        self.losses["critic_loss"] = self.critic_update(q1, q2, target)

        policy_logits = self.ratio(state, policy_action)
        replay_logits = self.ratio(state, action)
        ratio_loss = -(self.rho * F.logsigmoid(policy_logits)
                       + (1 - self.rho) * F.logsigmoid(-replay_logits)).mean()
        optimize(self.ratio_opt, ratio_loss)

        # Original DAC clips the contribution from actions sampled from replay.
        with torch.no_grad():
            new_action, log_pi = self.actor.sample(state)
            mix_surprise_pi = self.log_ratio(state, new_action) - math.log(self.rho) - log_pi
            mix_surprise_replay = self.log_ratio(state, action) - math.log(self.rho) - self.actor.log_prob(state, action)
            entropy = self.rho * mix_surprise_pi + (1 - self.rho) * mix_surprise_replay.clamp(-2, 2)
            value_target = (torch.minimum(self.q1(state, new_action), self.q2(state, new_action))
                            + self.temperature * entropy)
        value_loss = F.mse_loss(self.value(state), value_target)
        optimize(self.value_opt, value_loss)

        self.q1.requires_grad_(False)
        self.ratio.requires_grad_(False)
        new_action, log_pi = self.actor.sample(state)
        # Use Q1 for the actor, as in the authors' published implementation.
        actor_loss = (self.temperature * self.rho * (log_pi - self.log_ratio(state, new_action))
                      - self.q1(state, new_action)).mean()
        optimize(self.actor_opt, actor_loss)
        self.q1.requires_grad_(True)
        self.ratio.requires_grad_(True)
        soft_update(self.value, self.value_target, self.config.tau)
        self.losses.update(actor_loss=actor_loss.detach(), value_loss=value_loss.detach(),
                           ratio_loss=ratio_loss.detach(), mixture_entropy=entropy.mean(),
                           policy_entropy=-log_pi.detach().mean())
