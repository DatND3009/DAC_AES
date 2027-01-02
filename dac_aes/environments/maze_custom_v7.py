import math

import numpy as np

from .maze_custom_v6 import MazeCustomV6


class MazeCustomV7(MazeCustomV6):
    layout = "maze_custom_v7"
    EPISODE_LENGTHS = (1000,)

    def __init__(self, *, noise_mode, noise_min=0.0, noise_max=0.2,
                 noise_period=5000, episode_length=1000, door_drift=False,
                 protocol_revision=1, **kwargs):
        """Add seeded actuator-noise drift to v6's fixed-door, reset1k maze."""
        if noise_mode not in ("abrupt", "linear"):
            raise ValueError("Maze v7 noise_mode must be abrupt or linear")
        if episode_length != 1000 or door_drift or protocol_revision != 1:
            raise ValueError("Maze v7 requires reset1k, fixed doors and revision 1")
        if (not math.isfinite(noise_min) or not math.isfinite(noise_max)
                or not 0 <= noise_min <= noise_max):
            raise ValueError("Noise amplitudes must be finite and 0 <= min <= max")
        if int(noise_period) != noise_period or noise_period < 2:
            raise ValueError("Noise period must be an integer of at least two steps")
        self.noise_mode = noise_mode
        self.noise_min, self.noise_max = float(noise_min), float(noise_max)
        self.noise_period = int(noise_period)
        super().__init__(episode_length=episode_length, door_drift=False,
                         protocol_revision=2, **kwargs)
        self.protocol_revision = protocol_revision

    def noise_amplitude(self, step):
        """Return c for a zero-based global action step, independent of episode resets."""
        if self.noise_mode == "linear":
            fraction = (step % self.noise_period) / (self.noise_period - 1)
            return self.noise_min + (self.noise_max - self.noise_min) * fraction
        phase = step // self.noise_period
        if phase != self._amplitude_phase:
            rng = np.random.default_rng(np.random.SeedSequence([self._noise_seed, phase, 1701]))
            self._amplitude = float(rng.uniform(self.noise_min, self.noise_max))
            self._amplitude_phase = phase
        return self._amplitude

    def reset(self, *, seed=None, options=None):
        """Reset the agent; restart independent noise streams only on an explicit seed."""
        if seed is not None:
            self._noise_seed = int(seed)
            self._noise_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 1702]))
            self._amplitude_phase = -1
            self._noise_count = self._noise_clipped = 0
            self._noise_displacement = np.zeros(2, dtype=np.float64)
            self._noise_norm = 0.0
        state, info = super().reset(seed=seed, options=options)
        phase = self.steps // self.noise_period
        info.update(phase=phase, phase_start=phase * self.noise_period,
                    noise_mode=self.noise_mode, noise_phase=phase,
                    noise_period=self.noise_period, noise_amplitude=self.noise_amplitude(self.steps))
        return state, info

    def _advance_action(self, action):
        """Add independent signed noise, clip to [-1,1], then use v6 collision handling."""
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (2,) or not np.isfinite(action).all() or (np.abs(action) > 1).any():
            raise ValueError("Expected two finite tanh action components in [-1,1]")
        self._last_amplitude = self.noise_amplitude(self.steps)
        perturbation = self._noise_rng.uniform(-1.0, 1.0, size=2) * self._last_amplitude
        noisy = action + perturbation
        executed = np.clip(noisy, -1.0, 1.0)
        applied = executed - action
        self._noise_count += 1
        self._noise_clipped += int(np.any(noisy != executed))
        self._noise_displacement += applied
        self._noise_norm += float(np.linalg.norm(applied))
        return super()._advance_action(executed)

    def step(self, action):
        """Expose noise phases for coverage while keeping the door layout permanently fixed."""
        state, reward, terminated, truncated, info = super().step(action)
        action_step = self.steps - 1
        phase = action_step // self.noise_period
        info.update(phase=phase, phase_start=phase * self.noise_period, door="static",
                    noise_phase=phase, noise_amplitude=self._last_amplitude)
        for event in info["events"]:
            if event["event"] == "room_crossing":
                event.update(phase=phase, steps_since_drift=self.steps - phase * self.noise_period)
        if action_step % self.noise_period == 0:
            info["events"].append({"event": "action_noise_phase", "phase": phase,
                                   "mode": self.noise_mode, "start": action_step,
                                   "stop": action_step + self.noise_period,
                                   "amplitude_start": self.noise_amplitude(action_step),
                                   "amplitude_stop": self.noise_amplitude(action_step + self.noise_period - 1)})
        return state, reward, terminated, truncated, info

    def diagnostics(self):
        """Return action-noise statistics since the previous log and clear those counters."""
        count = self._noise_count
        result = {"noise_phase": (self.steps - 1) // self.noise_period,
                  "action_noise_amplitude": self._last_amplitude,
                  "action_noise_cycle_step": (self.steps - 1) % self.noise_period + 1,
                  "action_noise_clip_fraction": self._noise_clipped / count,
                  "action_noise_applied_dx": float(self._noise_displacement[0] / count),
                  "action_noise_applied_dy": float(self._noise_displacement[1] / count),
                  "action_noise_applied_norm": self._noise_norm / count}
        self._noise_count = self._noise_clipped = 0
        self._noise_displacement[:] = 0.0
        self._noise_norm = 0.0
        return result

    def action_processing_metadata(self):
        """Describe environment-side noise and the unchanged actor/replay density convention."""
        return {"method": "tanh_actuator_noise_legacy_gridmap", "proposal": "diagonal_gaussian",
                "log_prob": "tanh_change_of_variables", "replay_action": "tanh_before_noise",
                "loss_action": "tanh_before_noise", "coordinate_dtype": "float64",
                "execution": "clip(tanh_action+uniform_noise,-1,1), then original_gridmap_try_move",
                "noise": {"mode": self.noise_mode, "min_amplitude": self.noise_min,
                          "max_amplitude": self.noise_max, "period": self.noise_period,
                          "distribution": "independent Uniform(-c,c) per coordinate and step",
                          "clock": "global zero-based action step, including warmup",
                          "linear_endpoints": "step k*period: min; step (k+1)*period-1: max",
                          "episode_reset": "preserve phase and random stream",
                          "rng": "SeedSequence([seed,phase,1701]) for abrupt amplitude; [seed,1702] for noise"}}
