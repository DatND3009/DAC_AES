import math
from contextlib import contextmanager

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


class CollisionActionProjection(nn.Module):
    def __init__(self, mask, phase_masks=None):
        super().__init__()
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
        radius = action.norm(dim=-1, keepdim=True)
        direction = action / torch.where(radius > 0, radius, torch.ones_like(radius))
        default = torch.zeros_like(direction)
        default[..., 0] = 1
        direction = torch.where(radius > 0, direction, default)
        moving = direction != 0
        divisor = torch.where(moving, direction, torch.ones_like(direction))
        outer_delta = torch.where(direction > 0, self.bounds-state, -state)
        outer = outer_delta / divisor
        outer = torch.where(moving, outer, torch.full_like(outer, math.inf))
        distance, axis = outer.min(dim=-1, keepdim=True)
        delta = outer_delta.gather(-1, axis)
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
            closer = wall_distance < distance
            distance = torch.where(closer, wall_distance, distance)
            axis = torch.where(closer, wall_axis, axis)
            delta = torch.where(closer, wall_delta.gather(-1, wall_axis), delta)
        return radius > distance, axis, delta

    def forward(self, state, proposed):
        proposed = proposed.double()
        with torch.no_grad():
            collision, axis, delta = self.geometry(state, proposed)
        normal = proposed.gather(-1, axis)
        denominator = torch.where(collision, normal, 1.0)
        wall_delta = torch.where(collision, delta, 0.0)
        contact = (proposed * (wall_delta/denominator)).scatter(-1, axis, wall_delta)
        return torch.where(collision, contact, proposed)


class RefinedDACActor(Actor):
    _open_one = math.nextafter(1.0, 0.0)

    def configure(self, processor):
        self.processor = processor

    def process(self, state, proposed):
        return self.processor(state, proposed)

    def _pre_tanh(self, action):
        return action.double().clamp(-self._open_one, self._open_one).atanh()

    @staticmethod
    def _log_prob_from_latent(latent, distribution):
        mean, scale = distribution.loc.double(), distribution.scale.double()
        epsilon = (latent-mean)/scale
        log_gaussian = -0.5*(epsilon.square()+math.log(2.0*math.pi)) - scale.log()
        log_jacobian = 2.0*(math.log(2.0)-latent-torch.nn.functional.softplus(-2.0*latent))
        return (log_gaussian-log_jacobian).sum(-1, keepdim=True)

    def log_prob(self, state, action):
        return self._log_prob_from_latent(self._pre_tanh(action), self.distribution(state))

    def sample_action(self, state):
        return self.process(state, self.distribution(state).rsample().double().tanh())

    def sample(self, state):
        distribution = self.distribution(state)
        latent = distribution.rsample().double()
        proposal = latent.tanh()
        action = self.process(state, proposal)
        refined = (action != proposal).any(-1, keepdim=True)
        final_latent = torch.where(refined, self._pre_tanh(action), latent)
        return action, self._log_prob_from_latent(final_latent, distribution)
