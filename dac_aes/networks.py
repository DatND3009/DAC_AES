import math

import torch
from torch import nn
from torch.nn import functional as F


def initialize(layer):
    if isinstance(layer, nn.Linear):
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)


class FloatInputSequential(nn.Sequential):
    def forward(self, inputs):
        return super().forward(inputs.to(self[0].weight.dtype))


def mlp(inputs, outputs, width):
    model = FloatInputSequential(
        nn.Linear(inputs, width), nn.ReLU(),
        nn.Linear(width, width), nn.ReLU(),
        nn.Linear(width, outputs),
    )
    model.apply(initialize)
    return model


class ActionValue(nn.Module):
    def __init__(self, width, observation_dim=2, action_dim=2):
        super().__init__()
        self.model = mlp(observation_dim + action_dim, 1, width)

    def forward(self, state, action):
        inputs = torch.cat((state, action), dim=-1).to(self.model[0].weight.dtype)
        return self.model(inputs)


class Actor(nn.Module):
    def __init__(self, width, observation_dim=2, action_dim=2):
        super().__init__()
        # Both upstream policies split one linear output into mean/log std.
        self.model = mlp(observation_dim, 2 * action_dim, width)

    def distribution(self, state):
        mean, log_std = self.model(state.to(self.model[0].weight.dtype)).chunk(2, dim=-1)
        log_std = log_std.clamp(-20.0, 2.0)
        return torch.distributions.Normal(mean, log_std.exp())

    @staticmethod
    def squashed_log_prob(distribution, raw):
        log_jacobian = 2.0 * (math.log(2.0) - raw - F.softplus(-2.0 * raw))
        return (distribution.log_prob(raw) - log_jacobian).sum(dim=-1, keepdim=True)

    def sample(self, state):
        distribution = self.distribution(state)
        raw = distribution.rsample()
        return raw.tanh(), self.squashed_log_prob(distribution, raw)

    def log_prob(self, state, action):
        distribution = self.distribution(state)
        action = action.to(distribution.loc.dtype)
        raw = torch.atanh(action.clamp(-1 + 1e-6, 1 - 1e-6))
        return self.squashed_log_prob(distribution, raw)


class SAC2018Actor(Actor):
    """GaussianPolicy's tanh density in haarnoja/sac (ICML 2018)."""

    @staticmethod
    def squashed_log_prob(distribution, raw):
        correction = (1.0 - raw.tanh().square() + 1e-6).log()
        return (distribution.log_prob(raw) - correction).sum(dim=-1, keepdim=True)


class DACActor(Actor):
    """Density conventions in seungyulhan/dac's GaussianPolicy."""

    @staticmethod
    def squashed_log_prob(distribution, raw):
        correction = (1.0 - raw.tanh().square() + 1e-6).log()
        return (distribution.log_prob(raw) - correction).sum(dim=-1, keepdim=True)

    def log_prob(self, state, action):
        # Upstream shrinks replay actions before applying atanh.
        distribution = self.distribution(state)
        action = action.to(distribution.loc.dtype)
        raw = torch.atanh(action - action.sign() * 1e-3)
        return self.squashed_log_prob(distribution, raw)
