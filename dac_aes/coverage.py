import numpy as np


class Coverage:
    def __init__(self, env, total_steps):
        """Initialize cumulative and per-phase occupancy counters for grid environments."""
        self.enabled = hasattr(env, "WIDTH") and hasattr(env, "HEIGHT")
        self.diagnostics = getattr(env, "diagnostics", None)
        self.phase_starts = [0]
        self.dynamic_phases = getattr(env, "dynamic_drift_schedule", False)
        if getattr(env, "door_drift", False) and not self.dynamic_phases:
            self.phase_starts += [s for s in env.drift_steps if s < total_steps]
        self.first_crossing = [None] * len(self.phase_starts)
        if self.enabled:
            self.shape = (int(env.HEIGHT), int(env.WIDTH))
            self.counts = np.zeros(self.shape, dtype=np.int64)
            self.phases = ([np.zeros(self.shape, dtype=np.int64)] if self.dynamic_phases
                           else np.zeros((len(self.phase_starts), *self.shape), dtype=np.int64))

    def record(self, observation, info, step):
        """Record one post-action cell and return its row-major integer cell ID."""
        if not self.enabled:
            return None
        phase = int(info["phase"]) if "phase" in info else "ABC".index(info.get("door", "A"))
        if self.dynamic_phases and phase == len(self.phases):
            self.phase_starts.append(int(info["phase_start"]))
            self.first_crossing.append(None)
            self.phases.append(np.zeros(self.shape, dtype=np.int64))
        x, y = np.clip(np.floor(observation[:2]).astype(int), 0, np.array(self.shape[::-1]) - 1)
        self.counts[y, x] += 1
        self.phases[phase][y, x] += 1
        if info.get("crossed_door", False) and self.first_crossing[phase] is None:
            self.first_crossing[phase] = step - self.phase_starts[phase]
        return y * self.shape[1] + x

    def metrics(self, info):
        """Return unique-cell counts and the first-crossing delay for the active phase."""
        if not self.enabled:
            return {}
        phase = int(info["phase"]) if "phase" in info else "ABC".index(info.get("door", "A"))
        result = {"door": info.get("door", str(phase)), "phase": phase,
                "visited_cells": int(np.count_nonzero(self.counts)),
                "phase_cells": int(np.count_nonzero(self.phases[phase])),
                "first_crossing_steps": self.first_crossing[phase]}
        if self.diagnostics is not None:
            result.update(self.diagnostics())
        return result

    def snapshot(self, path):
        """Save cumulative and per-phase visit counts to a compressed NPZ."""
        if self.enabled:
            np.savez_compressed(path, cumulative=self.counts, per_phase=self.phases)

    def summary(self, total_steps):
        """Summarize visited cells and time bounds for every observed door phase."""
        if not self.enabled:
            return {}
        return {"visited_cells": int(np.count_nonzero(self.counts)), "phases": [
            {"door": f"phase_{i}" if self.dynamic_phases else chr(65 + i), "start": start, "stop": stop,
             "visited_cells": int(np.count_nonzero(self.phases[i])),
             "first_crossing_steps": self.first_crossing[i]}
            for i, (start, stop) in enumerate(zip(self.phase_starts, self.phase_starts[1:] + [total_steps]))]}
