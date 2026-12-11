"""Continuous two-room maze traced from the lower half of DAC Figure 1(a)."""

import gymnasium as gym
import numpy as np


class DacHalfMaze(gym.Env):
    """Static DAC-style exploration, optionally with two doorway changes.

    Wall coordinates are reconstructed from the figure. An invalid move
    leaves the position unchanged. Reset starts a new episode while keeping
    the interaction clock for the run.
    """

    WIDTH = 100.0
    HEIGHT = 50.0
    WALL_LEFT = 48.0
    WALL_RIGHT = 53.0
    OPENINGS = ((15.0, 25.0), (30.0, 40.0), (3.0, 13.0))
    # Parts of the original horizontal wall inside the lower-half crop.
    TOP_WALLS = ((0.0, 15.0, 48.0, 50.0),
                 (25.0, 75.0, 48.0, 50.0),
                 (85.0, 100.0, 48.0, 50.0))

    def __init__(self, *, door_drift=False, episode_length=1000, drift_steps=(100000, 200000)):
        super().__init__()
        if episode_length < 1:
            raise ValueError("episode_length must be positive")
        if len(drift_steps) != 2 or not 0 < drift_steps[0] < drift_steps[1]:
            raise ValueError("Expected two increasing positive drift steps")
        if door_drift and any(step % episode_length for step in drift_steps):
            raise ValueError("Drift steps must coincide with episode boundaries")
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            low=np.zeros(2, dtype=np.float32),
            high=np.array([self.WIDTH, self.HEIGHT], dtype=np.float32),
        )
        self.door_drift = door_drift
        self.episode_length = episode_length
        self.drift_steps = tuple(drift_steps)
        self.steps = 0
        self._elapsed = 0
        self._position = np.array([0.5, 0.5])
        self._last_room = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._elapsed = 0
        self._position[:] = (0.5, 0.5)
        self._last_room = 0
        return self._position.astype(np.float32), {}

    @staticmethod
    def _hits_wall(start, end, wall):
        """Check the whole movement segment against a closed rectangle."""
        left, right, bottom, top = wall
        enter, leave = 0.0, 1.0
        for origin, dest, low, high in zip(start, end, (left, bottom), (right, top)):
            delta = dest - origin
            if delta == 0:
                if not low <= origin <= high:
                    return False
                continue
            a, b = sorted(((low - origin) / delta, (high - origin) / delta))
            enter, leave = max(enter, a), min(leave, b)
            if enter > leave:
                return False
        return True

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (2,) or not np.isfinite(action).all() or (np.abs(action) > 1).any():
            raise ValueError("Expected two finite action components in [-1, 1]")

        # Use the number of completed interactions before applying the action.
        door = sum(self.steps >= step for step in self.drift_steps) if self.door_drift else 0
        low, high = self.OPENINGS[door]
        walls = (*self.TOP_WALLS, (self.WALL_LEFT, self.WALL_RIGHT, 0.0, low),
                 (self.WALL_LEFT, self.WALL_RIGHT, high, self.HEIGHT))
        candidate = self._position + action
        x, y = candidate
        collision = not (0 <= x < self.WIDTH and 0 <= y < self.HEIGHT)
        if not collision:
            collision = any(self._hits_wall(self._position, candidate, wall) for wall in walls)
        if not collision:
            self._position = candidate

        crossed = False
        x = self._position[0]
        if x < self.WALL_LEFT or x > self.WALL_RIGHT:
            room = int(x > self.WALL_RIGHT)
            crossed = room != self._last_room
            self._last_room = room

        self.steps += 1
        self._elapsed += 1
        info = {"door": "ABC"[door], "crossed_door": crossed, "collision": collision}
        return self._position.astype(np.float32), 0.0, False, self._elapsed >= self.episode_length, info
