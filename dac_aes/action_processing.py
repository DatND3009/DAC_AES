import math

import numpy as np
import torch
from torch import nn

from .networks import Actor


def obstacle_rectangles(mask):
    active, rectangles = {}, []
    for y in range(mask.shape[0] + 1):
        row = mask[y] if y < mask.shape[0] else np.zeros(mask.shape[1], dtype=bool)
        edges = np.flatnonzero(np.diff(np.r_[False, row, False]))
        runs = set(zip(edges[::2].tolist(), edges[1::2].tolist()))
        for span in list(active):
            if span not in runs:
                rectangles.append((span[0], active.pop(span), span[1], y))
        for span in runs:
            active.setdefault(span, y)
    return rectangles


class CollisionActionFold(nn.Module):
    def __init__(self, mask, backoff=0.01):
        super().__init__()
        if not 0 < backoff < 0.5:
            raise ValueError('Action backoff must lie between 0 and 0.5 grid units')
        self.backoff = float(backoff)
        rectangles = torch.tensor(obstacle_rectangles(mask), dtype=torch.float64).reshape(-1, 4)
        self.register_buffer('rectangles', rectangles)
        self.register_buffer('bounds', torch.tensor(mask.shape[::-1], dtype=torch.float64))

    def geometry(self, state, action):
        state, action = state.double(), action.double()
        radius = action.norm(dim=-1, keepdim=True)
        direction = action / radius.clamp_min(1e-15)
        default = torch.zeros_like(direction)
        default[..., 0] = 1
        direction = torch.where(radius > 1e-15, direction, default)
        moving = direction.abs() > 1e-14
        divisor = torch.where(moving, direction, torch.ones_like(direction))
        outer = torch.where(direction > 0, (self.bounds-state)/divisor, -state/divisor)
        outer = torch.where(moving, outer, torch.full_like(outer, math.inf))
        distance = outer.amin(dim=-1, keepdim=True)
        if len(self.rectangles):
            low, high = self.rectangles[:, :2], self.rectangles[:, 2:]
            first = (low-state.unsqueeze(-2))/divisor.unsqueeze(-2)
            second = (high-state.unsqueeze(-2))/divisor.unsqueeze(-2)
            inside = ((state.unsqueeze(-2) >= low) & (state.unsqueeze(-2) <= high))
            entry = torch.where(moving.unsqueeze(-2), torch.minimum(first, second),
                                torch.where(inside, -math.inf, math.inf))
            exit_ = torch.where(moving.unsqueeze(-2), torch.maximum(first, second),
                                torch.where(inside, math.inf, -math.inf))
            entry, exit_ = entry.amax(-1), exit_.amin(-1)
            hit = (entry >= 0) & (exit_ > 0) & (exit_ >= entry)
            distance = torch.minimum(distance, torch.where(hit, entry, math.inf).amin(-1, keepdim=True))
        maximum = 1/direction.abs().amax(dim=-1, keepdim=True).clamp_min(1e-15)
        width = torch.minimum(torch.full_like(distance, self.backoff), distance*0.5)
        return radius, direction, distance, maximum, width

    def forward(self, state, proposed):
        radius, direction, distance, maximum, width = self.geometry(state, proposed)
        collision = radius > distance
        denominator = (maximum-distance).clamp_min(1e-15)
        folded = distance-width*(radius-distance)/denominator
        # Only a numerical tie at the surface is moved inward by this guard.
        folded = torch.minimum(folded, distance-1e-10).clamp_min(0)
        result = torch.where(collision, folded*direction, proposed.double())
        return result

    def inverse_branch(self, state, processed):
        radius, direction, distance, maximum, width = self.geometry(state, processed)
        span = (maximum-distance).clamp_min(1e-15)
        safe_width = width.clamp_min(1e-15)
        preimage_radius = distance+(distance-radius)*span/safe_width
        branch = ((distance < maximum) & (width > 0) & (radius > 0)
                  & (radius >= distance-width) & (radius <= distance)
                  & (preimage_radius <= maximum+1e-10))
        preimage = (preimage_radius*direction).clamp(-1+1e-12, 1-1e-12)
        log_inverse_jacobian = (preimage_radius.clamp_min(1e-15)/radius.clamp_min(1e-15)).log()
        log_inverse_jacobian += (span/safe_width).log()
        supported = (radius <= distance+1e-10) & (processed.abs() < 1).all(-1, keepdim=True)
        return preimage, log_inverse_jacobian, branch, supported


class RefinedDACActor(Actor):
    def configure(self, processor):
        self.processor = processor

    def process(self, state, proposed):
        return self.processor(state, proposed)

    def base_log_prob(self, state, action, distribution):
        mean, std = distribution.loc.double(), distribution.scale.double()
        bounded = action.double().clamp(-1+1e-12, 1-1e-12)
        raw = torch.atanh(bounded)
        normal = torch.distributions.Normal(mean, std)
        return Actor.squashed_log_prob(normal, raw)

    def log_prob(self, state, action, distribution=None, source=None):
        distribution = self.distribution(state) if distribution is None else distribution
        direct = self.base_log_prob(state, action, distribution)
        preimage, correction, branch, supported = self.processor.inverse_branch(state, action)
        folded = self.base_log_prob(state, preimage, distribution)+correction
        if source is not None:
            raw, proposed = source
            normal = torch.distributions.Normal(distribution.loc.double(), distribution.scale.double())
            source_log_prob = Actor.squashed_log_prob(normal, raw)
            radius, _, distance, _, _ = self.processor.geometry(state, proposed)
            was_folded = radius > distance
            direct = torch.where(was_folded, direct, source_log_prob)
            folded = torch.where(was_folded, source_log_prob+correction, folded)
        folded = torch.where(branch, folded, torch.full_like(folded, -math.inf))
        result = torch.logaddexp(direct, folded)
        return torch.where(supported, result, torch.full_like(result, -math.inf)).float()

    def sample(self, state):
        distribution = self.distribution(state)
        raw = distribution.rsample().double()
        proposed = raw.tanh().clamp(-1+1e-12, 1-1e-12)
        processed = self.process(state, proposed)
        return processed, self.log_prob(state, processed, distribution, source=(raw, proposed))
