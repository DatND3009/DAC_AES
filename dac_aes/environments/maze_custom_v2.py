import numpy as np

from .maze_custom_v1 import MazeCustomV1


class MazeCustomV2(MazeCustomV1):
    layout = "maze_custom_v2"
    DOOR_WIDTH = 10
    DOOR_START_RANGES = ((3, 35), (56, 88))

    def __init__(self, *, episode_length=1000, door_drift=False, target_mode="fixed",
                 drift_steps=(30000, 60000, 90000, 120000), door_min_jump=15,
                 fixed_targets=((25, 25), (75, 25), (25, 75))):
        """Configure independently jumping doors with the v1 target and reward rules."""
        if int(door_min_jump) != door_min_jump or not self.DOOR_WIDTH <= door_min_jump <= 16:
            raise ValueError("door_min_jump must be an integer from 10 to 16")
        self.door_min_jump = int(door_min_jump)
        self.door_layouts = []
        super().__init__(episode_length=episode_length, door_drift=door_drift,
                         target_mode=target_mode, drift_steps=drift_steps,
                         fixed_targets=fixed_targets)
        self._make_door_schedule(0)

    def _make_door_schedule(self, seed):
        """Sample independent door jumps without consuming policy or replay RNG."""
        initial = tuple(tuple(pair) for pair in self.OPENINGS)
        self.door_layouts = [(initial, initial)]
        for phase in range(1, len(self.drift_steps) + 1):
            rng = np.random.default_rng(np.random.SeedSequence([seed, phase, 1297]))
            axes = []
            for old_axis in self.door_layouts[-1]:
                openings = []
                for (low, high), (old_start, _) in zip(self.DOOR_START_RANGES, old_axis):
                    starts = np.arange(low, high + 1)
                    candidates = starts[np.abs(starts - old_start) >= self.door_min_jump]
                    start = int(rng.choice(candidates))
                    openings.append((start, start + self.DOOR_WIDTH))
                axes.append(tuple(openings))
            self.door_layouts.append(tuple(axes))

    def _apply_phase(self, phase):
        """Rebuild the grid using the selected door layout."""
        vertical, horizontal = self.door_layouts[phase]
        self._set_grid(horizontal, vertical_openings=vertical)

    def _door_info(self):
        """Return the current door openings in serializable form."""
        vertical, horizontal = self.door_layouts[self.phase]
        return {"vertical": [list(pair) for pair in vertical],
                "horizontal": [list(pair) for pair in horizontal]}

    def reset(self, *, seed=None, options=None):
        """Reset to start and select targets and layout for the new episode."""
        if seed is not None:
            self._make_door_schedule(int(seed))
            self._apply_phase(0)
            self.phase = 0
        return super().reset(seed=seed, options=options)
