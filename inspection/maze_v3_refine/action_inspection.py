import json

import numpy as np
import torch

from dac_aes.action_processing import RefinedDACActor


def finite_values(tensor):
    """Convert tensors to JSON-safe lists, replacing nonfinite entries with None."""
    array = tensor.detach().cpu().numpy()
    values = array.astype(object)
    values[~np.isfinite(array)] = None
    return values.tolist()


class ActionInspection:
    """Record how the current policy scores movement in selected step windows."""

    def __init__(self, settings, agent, training):
        """Configure trace windows, anchor states and direction/length proposals."""
        if not isinstance(agent.actor, RefinedDACActor):
            raise ValueError("Action inspection requires a v3 refine policy")
        self.agent = agent
        self.windows = [tuple(window) for window in settings.windows]
        if any(not training.learning_starts < start <= stop <= training.total_steps
               for start, stop in self.windows):
            raise ValueError("Inspection windows must lie within the policy-driven steps")
        self.probe_every = int(settings.probe_every)
        if self.probe_every < 1:
            raise ValueError("inspection.probe_every must be positive")
        self.anchor_states = torch.as_tensor(settings.anchor_states, dtype=torch.float64,
                                             device=agent.device).reshape(-1, 2)
        self.compare_initial_layout = bool(settings.get("compare_initial_layout", False))
        directions = torch.tensor([(1, 0), (-1, 0), (0, 1), (0, -1),
                                   (1, 1), (-1, 1), (1, -1), (-1, -1)],
                                  dtype=torch.float64, device=agent.device)
        directions /= directions.norm(dim=1, keepdim=True)
        self.proposals = torch.cat([directions * length for length in (0.25, 0.85)])

    def active(self, step):
        """Test whether the step lies in a policy-inspection window."""
        return any(start <= step <= stop for start, stop in self.windows)

    def scores(self, state, action, log_pi):
        """Report Q, log-density, ratio and entropy contributions for candidate actions."""
        agent = self.agent
        q_min = torch.minimum(agent.q1(state, action), agent.q2(state, action))
        result = {"log_pi": log_pi, "q_min": q_min}
        if hasattr(agent, "ratio_probability"):
            ratio = agent.ratio_probability(state, action)
            bonus = agent.entropy_weight * agent.rho * (ratio.log() - log_pi)
            result["ratio"] = ratio
        else:
            bonus = -agent.temperature * log_pi
        result["actor_bonus"] = bonus
        result["actor_score"] = q_min + bonus
        return {name: finite_values(value.squeeze(-1)) for name, value in result.items()}

    def replay_neighbors(self, replay, position):
        """Return up to 24 closest replay transitions within one coordinate unit."""
        states, actions = replay.arrays[:2]
        states, actions = states[:replay.size], actions[:replay.size]
        distances = np.square(states - position).sum(axis=1)
        nearby = np.flatnonzero(distances <= 1.0)
        closest = nearby[np.argsort(distances[nearby], kind="stable")[:24]]
        return {
            "within_1_unit": int(nearby.size),
            "states": states[closest].tolist(),
            "actions": actions[closest].tolist(),
            "distance": np.sqrt(distances[closest]).tolist(),
        }

    def initial_layout_actions(self, states, proposals):
        """Project proposals using layout zero, omitting states inside its walls."""
        actor = self.agent.actor
        rectangles = actor.processor.rectangle_bank[0]
        points = states.unsqueeze(1)
        inside_wall = ((points >= rectangles[:, :2]) & (points < rectangles[:, 2:])).all(dim=-1).any(dim=-1)
        valid = ~inside_wall
        with actor.processor.context(0):
            projected = actor.process(states[valid], proposals[valid]) if valid.any() else proposals[:0]
        actions = iter(finite_values(projected))
        return [next(actions) if is_valid else None for is_valid in valid.cpu().tolist()]

    def probes(self, states, replay, compare_layout):
        """Score fixed proposals at current/anchor states and attach nearby replay data."""
        actor = self.agent.actor
        count = len(self.proposals)
        batch = states.repeat_interleave(count, dim=0)
        proposals = self.proposals.repeat(len(states), 1)
        distribution = actor.distribution(batch)
        executed = actor.process(batch, proposals)
        log_pi = actor._projected_log_prob(batch, executed, distribution, proposals)
        scores = self.scores(batch, executed, log_pi)
        proposed_values = finite_values(self.proposals)
        executed_values = finite_values(executed)
        initial_actions = self.initial_layout_actions(batch, proposals) if compare_layout else None
        locations = states.detach().cpu().numpy()
        result = []
        for index, position in enumerate(locations):
            rows = slice(index * count, (index + 1) * count)
            group = {
                "kind": "visited" if index == 0 else "anchor",
                "state": position.tolist(),
                "mean": finite_values(distribution.loc[rows.start]),
                "std": finite_values(distribution.scale[rows.start]),
                "proposals": proposed_values,
                "executed": executed_values[rows],
                "nearby_replay": self.replay_neighbors(replay, position),
                **{name: values[rows] for name, values in scores.items()},
            }
            if initial_actions is not None:
                group["initial_layout_executed"] = initial_actions[rows]
            result.append(group)
        return result

    @torch.no_grad()
    def action(self, state, step, phase, replay):
        """Sample one actor action and return its executable displacement and diagnostic record."""
        actor = self.agent.actor
        position = torch.as_tensor(state, dtype=torch.float64, device=self.agent.device).unsqueeze(0)
        distribution = actor.distribution(position)
        proposal = distribution.rsample()
        executed = actor.process(position, proposal)
        log_pi = actor._projected_log_prob(position, executed, distribution, proposal)
        action = executed[0].cpu().numpy()
        raw = proposal[0].cpu().numpy()
        sample = self.scores(position, executed, log_pi)
        row = {
            "step": step, "phase": phase, "state": state.tolist(),
            "temperature": float(self.agent.temperature),
            "mean": finite_values(distribution.loc[0]),
            "std": finite_values(distribution.scale[0]),
            "proposal": raw.tolist(), "executed": action.tolist(),
            "projected": not np.array_equal(raw, action),
            **{name: values[0] for name, values in sample.items()},
        }
        compare_layout = self.compare_initial_layout and phase > 0
        if compare_layout:
            row["initial_layout_executed"] = self.initial_layout_actions(position, proposal)[0]
        if step % self.probe_every == 0:
            row["probes"] = self.probes(torch.cat((position, self.anchor_states)), replay, compare_layout)
        return action, row

    @staticmethod
    def record(stream, row, next_state, reward, terminated):
        """Write sampled-action diagnostics together with the realized transition."""
        row.update(next_state=next_state.tolist(), reward=float(reward), terminated=bool(terminated))
        stream.write(json.dumps(row, allow_nan=False) + "\n")
