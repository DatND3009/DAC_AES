"""DAC's original four-room layout and the legacy half-maze drift experiment."""

import gymnasium as gym
import numpy as np


class DacMaze(gym.Env):
    """100 x 100 pure-exploration maze recovered from the authors' GME_NP_pure.

    Layout recovered from GME_NP_pure in seungyulhan/dac, commit 3595d872.
    Movement stops at the first wall/border contact, following GridMap.
    """

    WIDTH = HEIGHT = 100.0
    WALL_LEFT, WALL_RIGHT = 48.0, 53.0
    OPENINGS = ((15.0, 25.0), (75.0, 85.0))
    WALLS = ((48.0, 53.0, 0.0, 15.0),
             (48.0, 53.0, 25.0, 75.0),
             (48.0, 53.0, 85.0, 100.0),
             (0.0, 15.0, 48.0, 53.0),
             (25.0, 75.0, 48.0, 53.0),
             (85.0, 100.0, 48.0, 53.0))
    layout = "dac_four_rooms"

    def __init__(self, *, episode_length=1000):
        super().__init__()
        if episode_length < 1:
            raise ValueError("episode_length must be positive")
        self.episode_length = episode_length
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(0.0, 100.0, shape=(2,), dtype=np.float32)
        self.obstacle_mask = np.zeros((100, 100), dtype=bool)
        for left, right, bottom, top in self.WALLS:
            self.obstacle_mask[int(bottom):int(top), int(left):int(right)] = True
        self.steps = self._elapsed = 0
        self._position = np.array([0.5, 0.5], dtype=np.float64)
        self._last_room = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._elapsed = 0
        self._position[:] = (0.5, 0.5)
        self._last_room = 0
        return self._position.astype(np.float32), {"room": 0}

    @staticmethod
    def _snap(position):
        # GridMap's round_if_needed uses this tolerance at grid intersections.
        nearest = np.rint(position)
        return np.where(np.abs(position - nearest) < 1e-4, nearest, position)

    @classmethod
    def _move(cls, position, action):
        start = cls._snap(position)
        fraction = 1.0
        collision = False
        for origin, delta, limit in zip(start, action, (cls.WIDTH, cls.HEIGHT)):
            # GridMap also prevents tangential travel along the outside border.
            if (origin == 0 and delta <= 0) or (origin == limit and delta >= 0):
                return start.copy(), True
            if delta:
                contact = ((limit if delta > 0 else 0.0) - origin) / delta
                if 0 <= contact <= fraction:
                    fraction, collision = contact, True
        for left, right, bottom, top in cls.WALLS:
            enter, leave = -np.inf, np.inf
            for origin, delta, low, high in zip(start, action, (left, bottom), (right, top)):
                if delta == 0:
                    if not low <= origin <= high:
                        break
                else:
                    first, last = sorted(((low - origin) / delta, (high - origin) / delta))
                    enter, leave = max(enter, first), min(leave, last)
            else:
                # A contact at t=0 may be left when moving away from the wall.
                if enter <= leave and leave > 0 and 0 <= max(enter, 0) <= fraction:
                    fraction, collision = max(enter, 0), True
        result = start + fraction * action if collision else position + action
        if collision:
            result = cls._snap(result)
        return result, collision

    @classmethod
    def room_at(cls, position):
        x, y = position
        if cls.WALL_LEFT <= x <= cls.WALL_RIGHT or cls.WALL_LEFT <= y <= cls.WALL_RIGHT:
            return None  # Inside a doorway or on a wall face.
        return int(x > cls.WALL_RIGHT) + 2 * int(y > cls.WALL_RIGHT)

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (2,) or not np.isfinite(action).all() or (np.abs(action) > 1).any():
            raise ValueError("Expected two finite action components in [-1, 1]")
        self._position, collision = self._move(self._position, action)
        room = self.room_at(self._position)
        crossed = room is not None and room != self._last_room
        if room is not None:
            self._last_room = room
        self.steps += 1
        self._elapsed += 1
        info = {"door": "A", "room": room, "crossed_door": crossed, "collision": collision}
        return self._position.astype(np.float32), 0.0, False, self._elapsed >= self.episode_length, info


class DacHalfMaze(gym.Env):
    """Static DAC-style exploration, optionally with two doorway changes.

    Wall coordinates are reconstructed from the figure. An invalid move
    leaves the position unchanged. Reset starts a new episode while keeping
    the interaction clock for the run.
    """

    WIDTH = 100.0
    HEIGHT = 50.0
    layout = "legacy_half_maze"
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
