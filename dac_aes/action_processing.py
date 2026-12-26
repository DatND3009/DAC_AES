import math
from contextlib import contextmanager

import numpy as np
import torch
from torch import nn

from .networks import Actor
from .salpha import radial_integral_gaussian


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


class CollisionActionProjection(nn.Module):
    def __init__(self, mask, phase_masks=None, wall_backoff=1e-4):
        super().__init__()
        if not math.isfinite(wall_backoff) or wall_backoff <= 0:
            raise ValueError('SAlpha wall_backoff must be finite and positive')
        self.wall_backoff = wall_backoff
        rectangles = torch.tensor(obstacle_rectangles(mask), dtype=torch.float64).reshape(-1, 4)
        self.register_buffer('rectangles', rectangles)
        self.batch_phases = None
        if phase_masks is not None:
            phases = [obstacle_rectangles(phase_mask) for phase_mask in phase_masks]
            count = max(map(len, phases))
            bank = [phase+[phase[0]]*(count-len(phase)) for phase in phases]
            self.register_buffer('rectangle_bank', torch.tensor(bank, dtype=torch.float64))
            self.rectangles = self.rectangle_bank[0]
        self.register_buffer('bounds', torch.tensor(mask.shape[::-1], dtype=torch.float64))

    def set_phase(self, phase):
        if hasattr(self, 'rectangle_bank'):
            self.rectangles = self.rectangle_bank[phase]
        elif phase != 0:
            raise ValueError('Static action processor has no drift phases')

    @contextmanager
    def context(self, phases):
        previous = self.batch_phases
        self.batch_phases = phases
        try:
            yield
        finally:
            self.batch_phases = previous

    def _rectangles(self):
        if self.batch_phases is not None and hasattr(self, 'rectangle_bank'):
            return self.rectangle_bank[self.batch_phases]
        return self.rectangles

    def geometry(self, state, action):
        state, action = state.double(), action.double()
        radius = torch.hypot(action[:, :1], action[:, 1:])
        direction = action / torch.where(radius > 0, radius, torch.ones_like(radius))
        default = torch.zeros_like(direction)
        default[..., 0] = 1
        direction = torch.where(radius > 0, direction, default)
        moving = direction != 0
        divisor = torch.where(moving, direction, torch.ones_like(direction))
        spatial_delta = torch.where(direction > 0, self.bounds-state, -state)
        outer_delta = spatial_delta.clamp(-1.0, 1.0)
        outer = outer_delta / divisor
        outer = torch.where(moving, outer, torch.full_like(outer, math.inf))
        distance, axis = outer.min(dim=-1, keepdim=True)
        delta = outer_delta.gather(-1, axis)
        spatial = (spatial_delta.abs() <= 1.0).gather(-1, axis)
        if len(self.rectangles):
            rectangles = self._rectangles()
            low, high = rectangles[..., :2], rectangles[..., 2:]
            first = (low-state.unsqueeze(-2))/divisor.unsqueeze(-2)
            second = (high-state.unsqueeze(-2))/divisor.unsqueeze(-2)
            near_delta = torch.where(direction.unsqueeze(-2) > 0, low-state.unsqueeze(-2), high-state.unsqueeze(-2))
            inside = ((state.unsqueeze(-2) > low) & (state.unsqueeze(-2) < high))
            entry = torch.where(moving.unsqueeze(-2), torch.minimum(first, second),
                                torch.where(inside, -math.inf, math.inf))
            exit_ = torch.where(moving.unsqueeze(-2), torch.maximum(first, second),
                                torch.where(inside, math.inf, -math.inf))
            entry, entry_axis = entry.max(-1)
            exit_ = exit_.amin(-1)
            hit = (entry >= 0) & (exit_ > 0) & (exit_ >= entry)
            wall_distance, wall = torch.where(hit, entry, math.inf).min(-1, keepdim=True)
            wall_axis = entry_axis.gather(-1, wall)
            wall_delta = near_delta.gather(-2, wall.unsqueeze(-1).expand(-1, -1, 2)).squeeze(-2)
            closer = wall_distance <= distance
            distance = torch.where(closer, wall_distance, distance)
            axis = torch.where(closer, wall_axis, axis)
            delta = torch.where(closer, wall_delta.gather(-1, wall_axis), delta)
            spatial = spatial | closer
        return radius, distance, axis, delta, spatial

    def backed_delta(self, delta, spatial):
        setback = torch.minimum(torch.full_like(delta, self.wall_backoff), delta.abs()*0.5)
        backed = delta-delta.sign()*setback
        backed = torch.nextafter(backed, torch.zeros_like(backed))
        return torch.where(spatial, backed, delta)

    def forward(self, state, proposed):
        proposed = proposed.double()
        with torch.no_grad():
            radius, distance, axis, delta, spatial = self.geometry(state, proposed)
            end_normal = (state+proposed).gather(-1, axis)
            wall_normal = state.gather(-1, axis)+delta
            collision = (radius > distance) | (spatial & (end_normal == wall_normal))
            delta = self.backed_delta(delta, spatial)
        normal = proposed.gather(-1, axis)
        denominator = torch.where(collision, normal, 1.0)
        wall_delta = torch.where(collision, delta, 0.0)
        contact = (proposed * (wall_delta/denominator)).scatter(-1, axis, wall_delta)
        return torch.where(collision, contact, proposed)


class RefinedDACActor(Actor):
    def configure(self, processor):
        self.processor = processor

    def process(self, state, proposed):
        return self.processor(state, proposed)

    def distribution(self, state):
        mean, log_std = self.model(state).double().chunk(2, dim=-1)
        return torch.distributions.Normal(mean, log_std.clamp(-20.0, 2.0).exp())

    @staticmethod
    def _wall_log_prob(action, axis, mean, scale, direction=None):
        # AlphaGaussianDistribution.log_prob_from_params, with an axis-aligned face.
        vector = action if direction is None else direction
        length = torch.hypot(vector[:, :1], vector[:, 1:])
        unit = vector/length
        cosine = unit.gather(-1, axis).squeeze(-1).abs()
        normal = action.gather(-1, axis).squeeze(-1).abs()
        log_radius = normal.log()-cosine.log()
        outside = radial_integral_gaussian(mean, scale.log(), torch.zeros_like(mean), action,
                                           direction=unit, radius=normal/cosine,
                                           log_radius=log_radius)
        return (outside-normal.log()+2*cosine.log()).unsqueeze(-1)

    def log_prob(self, state, action):
        distribution = self.distribution(state)
        return self._projected_log_prob(state, action, distribution)

    def _projected_log_prob(self, state, action, distribution, proposal=None):
        radius, distance, axis, delta, spatial = self.processor.geometry(state, action)
        backed = self.processor.backed_delta(delta, spatial)
        at_wall = ((action.gather(-1, axis) == backed) & (radius > 0)).squeeze(-1)
        result = distribution.log_prob(action).sum(-1, keepdim=True)
        contraction = backed[at_wall]/delta[at_wall]
        contact = (action[at_wall]/contraction).scatter(-1, axis[at_wall], delta[at_wall])
        # Backoff scales a 2D face's length by contraction.
        result[at_wall] = (self._wall_log_prob(contact, axis[at_wall],
                                              distribution.loc[at_wall], distribution.scale[at_wall],
                                              None if proposal is None else proposal[at_wall])
                           - contraction.log())
        supported = radius <= distance+8*torch.finfo(action.dtype).eps*radius
        return torch.where(supported, result, -math.inf)

    def sample_action(self, state):
        return self.process(state, self.distribution(state).rsample())

    def sample(self, state):
        distribution = self.distribution(state)
        proposal = distribution.rsample()
        action = self.process(state, proposal)
        return action, self._projected_log_prob(state, action, distribution, proposal)
