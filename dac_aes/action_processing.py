import math
from contextlib import contextmanager

import numpy as np
import torch
from torch import nn

from .networks import Actor


class _StableLogNormalCDF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        ctx.save_for_backward(value)
        return torch.special.log_ndtr(value)

    @staticmethod
    def backward(ctx, gradient):
        value, = ctx.saved_tensors
        central = value.clamp_min(-10)
        ratio = (-0.5*central.square()-0.5*math.log(2*math.pi)
                 -torch.special.log_ndtr(central)).exp()
        tail = (-value).clamp_min(10)
        inverse = tail.reciprocal()
        tail_ratio = tail+inverse*(1+inverse.square()*(-2+inverse.square()*(10-74*inverse.square())))
        return gradient*torch.where(value < -10, tail_ratio, ratio)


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
    def __init__(self, mask, backoff=0.01, phase_masks=None):
        super().__init__()
        if not 0 < backoff < 0.5:
            raise ValueError('Action backoff must lie between 0 and 0.5 grid units')
        self.backoff = float(backoff)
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
        self.register_buffer('quadrants', torch.tensor([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]],
                                                     dtype=torch.float64), persistent=False)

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
        outer = torch.where(direction > 0, (self.bounds-state)/divisor, -state/divisor)
        outer = torch.where(moving, outer, torch.full_like(outer, math.inf))
        distance = outer.amin(dim=-1, keepdim=True)
        if len(self.rectangles):
            rectangles = self._rectangles()
            low, high = rectangles[..., :2], rectangles[..., 2:]
            first = (low-state.unsqueeze(-2))/divisor.unsqueeze(-2)
            second = (high-state.unsqueeze(-2))/divisor.unsqueeze(-2)
            inside = ((state.unsqueeze(-2) > low) & (state.unsqueeze(-2) < high))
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
        denominator = (maximum-distance).clamp_min(torch.finfo(torch.float64).tiny)
        folded = (distance-width)+width*((maximum-radius)/denominator).clamp(0, 1)
        result = torch.where(collision, folded*direction, proposed.double())
        return result

    def inverse_branch(self, state, processed):
        radius, direction, distance, maximum, width = self.geometry(state, processed)
        possible = (distance < maximum) & (width > 0)
        span = torch.where(possible, maximum-distance, torch.ones_like(distance))
        safe_width = torch.where(possible, width, torch.ones_like(width))
        preimage_radius = distance+(distance-radius)*span/safe_width
        tolerance = 16*torch.finfo(torch.float64).eps*state.double().abs().amax(-1, keepdim=True).clamp_min(1)
        branch = (possible & (radius > 0) & (radius >= distance-width-tolerance)
                  & (radius <= distance+tolerance))
        preimage_radius = torch.minimum(torch.maximum(preimage_radius, distance), maximum)
        preimage = (preimage_radius*direction).clamp(-1+1e-12, 1-1e-12)
        tiny = torch.finfo(torch.float64).tiny
        log_inverse_jacobian = preimage_radius.clamp_min(tiny).log()-radius.clamp_min(tiny).log()
        log_inverse_jacobian += span.log()-safe_width.log()
        supported = (radius <= distance+1e-10) & (processed.abs() < 1).all(-1, keepdim=True)
        return preimage, log_inverse_jacobian, branch, supported

    def boundary_quadrants(self, state):
        state = state.double()
        negative, positive = self.quadrants < 0, self.quadrants > 0
        blocked = (((state[:, None, :] == 0) & negative)
                   | ((state[:, None, :] == self.bounds) & positive)).any(-1)
        if len(self.rectangles):
            point = state[:, None, :]
            rectangles = self._rectangles()
            low, high = rectangles[..., :2], rectangles[..., 2:]
            interior = (point > low) & (point < high)
            enters = (interior[:, None, :, :]
                      | ((point == low)[:, None, :, :] & positive[None, :, None, :])
                      | ((point == high)[:, None, :, :] & negative[None, :, None, :]))
            blocked = blocked | enters.all(-1).any(-1)
        return blocked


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
            radius, _, distance, maximum, width = self.processor.geometry(state, proposed)
            was_folded = radius > distance
            direct = torch.where(was_folded, direct, source_log_prob)
            output_radius = action.norm(dim=-1, keepdim=True)
            known_fold = was_folded & (output_radius > 0) & (width > 0)
            tiny = torch.finfo(torch.float64).tiny
            forward_correction = (radius.clamp_min(tiny).log()-output_radius.clamp_min(tiny).log()
                                  +(maximum-distance).clamp_min(tiny).log()-width.clamp_min(tiny).log())
            folded = torch.where(known_fold, source_log_prob+forward_correction, folded)
            branch = branch | known_fold
        folded = torch.where(branch, folded, torch.full_like(folded, -math.inf))
        result = torch.logaddexp(direct, folded)
        result = torch.where(supported, result, torch.full_like(result, -math.inf))
        blocked = self.processor.boundary_quadrants(state)
        has_atom = blocked.any(-1, keepdim=True)
        standardized = distribution.loc.double()/distribution.scale.double()
        standardized = torch.where(has_atom, standardized, torch.zeros_like(standardized))
        log_quadrant = _StableLogNormalCDF.apply(standardized[:, None, :]*self.processor.quadrants).sum(-1)
        log_quadrant = torch.where(blocked, log_quadrant, -math.inf)
        log_quadrant = torch.where(has_atom, log_quadrant, torch.zeros_like(log_quadrant))
        log_zero_mass = torch.logsumexp(log_quadrant, -1, keepdim=True).clamp_max(0)
        zero = (action == 0).all(-1, keepdim=True)
        return torch.where(has_atom & zero, log_zero_mass, result).float()

    def sample_action(self, state):
        raw = self.distribution(state).rsample().double()
        return self.process(state, raw.tanh().clamp(-1+1e-12, 1-1e-12))

    def sample(self, state):
        distribution = self.distribution(state)
        raw = distribution.rsample().double()
        proposed = raw.tanh().clamp(-1+1e-12, 1-1e-12)
        processed = self.process(state, proposed)
        self._sample_source = (raw.detach(), proposed.detach())
        return processed, self.log_prob(state, processed, distribution, source=(raw, proposed))
