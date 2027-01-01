import numpy as np

from ..maze import DacMaze


class MazeCustomV1(DacMaze):
    layout = "maze_custom_v1"
    TARGET_ROOMS = (0, 1, 2)
    DOOR_LAYOUTS = (((15, 25), (75, 85)), ((30, 40), (60, 70)), ((15, 25), (75, 85)))

    def __init__(self, *, episode_length=1000, door_drift=False, target_mode="fixed",
                 drift_steps=(50000, 100000), fixed_targets=((25, 25), (75, 25), (25, 75))):
        """Configure three targets, episode resets and the A-B-A door schedule."""
        if episode_length is not None and episode_length < 1:
            raise ValueError("episode_length must be positive")
        if target_mode not in ("fixed", "episode"):
            raise ValueError("target_mode must be 'fixed' or 'episode'")
        self.drift_steps = tuple(int(step) for step in drift_steps)
        if (not self.drift_steps or self.drift_steps[0] <= 0
                or any(a >= b for a, b in zip(self.drift_steps, self.drift_steps[1:]))
                or (episode_length is not None and any(step % episode_length for step in self.drift_steps))):
            raise ValueError("Increasing positive drift steps must coincide with episode boundaries")
        if type(self) is MazeCustomV1 and len(self.drift_steps) != 2:
            raise ValueError("Maze custom v1 requires two door changes")
        super().__init__(episode_length=episode_length)
        self.door_drift = door_drift
        self.target_mode = target_mode
        raw_targets = np.asarray(fixed_targets)
        if (raw_targets.shape != (len(self.TARGET_ROOMS), 2)
                or not np.equal(raw_targets, np.floor(raw_targets)).all()):
            raise ValueError("Expected one integer (x, y) target cell per assigned room")
        self.fixed_targets = raw_targets.astype(int)
        for cell, room in zip(self.fixed_targets, self.TARGET_ROOMS):
            if not np.all((cell >= 0) & (cell < 100)) or self.room_at(cell + 0.5) != room:
                raise ValueError("Each target must be inside its assigned room")
        if np.any(np.all(self.fixed_targets == (0, 0), axis=1)):
            raise ValueError("A target cannot overlap the reset cell")
        self.target_cells = self.fixed_targets.copy()
        self.episode = -1
        self.phase = 0
        self._target_seed = 0

    def _apply_phase(self, phase):
        """Rebuild the grid using the selected door layout."""
        self._set_grid(self.DOOR_LAYOUTS[phase])

    def _door_info(self):
        """Return the current door openings in serializable form."""
        return [list(pair) for pair in self.DOOR_LAYOUTS[self.phase]]

    def reset(self, *, seed=None, options=None):
        """Reset to start and select targets and layout for the new episode."""
        if seed is not None:
            self._target_seed = int(seed)
            self.steps = 0
            self.episode = -1
        self.episode += 1
        phase = sum(self.steps >= step for step in self.drift_steps) if self.door_drift else 0
        if phase != self.phase:
            self._apply_phase(phase)
        self.phase = phase
        self.episode_target_hits = np.zeros(len(self.TARGET_ROOMS), dtype=int)
        if self.target_mode == "episode":
            # Independent of actions, replay sampling, and algorithm RNG consumption.
            rng = np.random.default_rng(np.random.SeedSequence([self._target_seed, self.episode, 731]))
            self.target_cells = rng.integers(5, 43, size=(len(self.TARGET_ROOMS), 2))
            for cell, room in zip(self.target_cells, self.TARGET_ROOMS):
                cell += (53 * (room % 2), 53 * (room // 2))
        else:
            self.target_cells = self.fixed_targets.copy()
        state, info = super().reset(seed=seed, options=options)
        info.update(episode=self.episode, phase=self.phase,
                    target_cells=self.target_cells.tolist(),
                    door_openings=self._door_info())
        return state, info

    def step(self, action):
        """Advance once; reward entry into a target cell, not time spent inside it."""
        previous = self._grid.agentCurrentLoc
        previous_cell = np.clip(np.floor([previous.x, previous.y]).astype(int), 0, 99)
        state, _, terminated, truncated, info = super().step(action)
        cell = np.clip(np.floor(state).astype(int), 0, 99)
        entered = (np.all(self.target_cells == cell, axis=1)
                   & ~np.all(self.target_cells == previous_cell, axis=1))
        hit = int(np.flatnonzero(entered)[0]) if entered.any() else -1
        if hit >= 0:
            self.episode_target_hits[hit] += 1
        info.update(door=chr(65 + self.phase), phase=self.phase, target_hit=hit,
                    unique_targets=int(np.count_nonzero(self.episode_target_hits)))
        return state, float(hit >= 0), terminated, truncated, info
