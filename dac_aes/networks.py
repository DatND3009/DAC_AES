import math

import torch
from torch import nn
from torch.nn import functional as F


def mlp(inputs, outputs, width):
    return nn.Sequential(
        nn.Linear(inputs, width), nn.ReLU(),
        nn.Linear(width, width), nn.ReLU(),
        nn.Linear(width, outputs),
    )


class ActionValue(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.model = mlp(4, 1, width)

    def forward(self, state, action):
        return self.model(torch.cat((state, action), dim=-1))


class Actor(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.model = nn.Sequential(nn.Linear(2, width), nn.ReLU(),
                                   nn.Linear(width, width), nn.ReLU())
        self.mean = nn.Linear(width, 2)
        self.log_std = nn.Linear(width, 2)

    def distribution(self, state):
        features = self.model(state)
        mean = self.mean(features)
        log_std = -5.0 + 3.5 * (self.log_std(features).tanh() + 1.0)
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
        raw = torch.atanh(action.clamp(-1 + 1e-6, 1 - 1e-6))
        return self.squashed_log_prob(self.distribution(state), raw)
