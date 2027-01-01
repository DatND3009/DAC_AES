import gymnasium as gym
import numpy as np

from ._gridmap import BlockCoorDelta, GridMap2D, GridMapEnv


class DacMaze(gym.Env):
    """Gymnasium adapter over DAC's original four-room GridMap dynamics."""

    WIDTH = HEIGHT = 100.0
    WALL_LEFT, WALL_RIGHT = 48.0, 53.0
    OPENINGS = ((15.0, 25.0), (75.0, 85.0))
    layout = "dac_four_rooms"
    observation_dtype = np.float32

    def __init__(self, *, episode_length=1000, door_drift=False):
        """Build the four-room continuous maze and its Gymnasium spaces."""
        super().__init__()
        if episode_length is not None and episode_length < 1:
            raise ValueError("episode_length must be positive")
        if door_drift:
            raise ValueError("Use MazeCustomV1 or DacHalfMaze for moving doors")
        self.episode_length = episode_length
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(0.0, 100.0, shape=(2,), dtype=np.float32)

        self._set_grid(self.OPENINGS)
        self.steps = self._elapsed = 0
        self._last_room = 0

    def _set_grid(self, openings, *, vertical_openings=None):
        """Rebuild the GridMap from horizontal and vertical door openings."""
        vertical_openings = openings if vertical_openings is None else vertical_openings
        # Exact GME_NP_pure geometry; subclasses can select the doorway intervals.
        grid = GridMap2D(100, 100, outOfBoundValue=0)
        grid.valueStartingBlock = grid.valueEndingBlock = 0
        grid.valueNormalBlock = grid.valueObstacleBlock = 0
        grid.initialize()
        grid.set_starting_block((0, 0))
        for i in range(5):
            for j in range(100):
                if not any(low <= j < high for low, high in openings):
                    grid.add_obstacle((48 + i, j))
                if not any(low <= j < high for low, high in vertical_openings):
                    grid.add_obstacle((j, 48 + i))
        self._grid = GridMapEnv(name="DAC pure exploration", gridMap=grid)
        self._grid.reset()
        self.obstacle_mask = np.zeros((100, 100), dtype=bool)
        for row, column in grid.obstacleIndices:
            self.obstacle_mask[row, column] = True

    def reset(self, *, seed=None, options=None):
        """Reset to (0.5, 0.5) and clear episode-local trajectory state."""
        super().reset(seed=seed)
        coor = self._grid.reset()
        self._elapsed = 0
        self._last_room = 0
        return np.array([coor.x, coor.y], dtype=self.observation_dtype), {"room": 0}

    @classmethod
    def room_at(cls, position):
        """Map a position to BL=0, BR=1, TL=2, TR=3, or None in a passage."""
        x, y = position
        if cls.WALL_LEFT <= x <= cls.WALL_RIGHT or cls.WALL_LEFT <= y <= cls.WALL_RIGHT:
            return None
        return int(x > cls.WALL_RIGHT) + 2 * int(y > cls.WALL_RIGHT)

    def _advance(self, action):
        """Return (next_position, reward, terminated) from the legacy collision solver."""
        coor, reward, terminated, _ = self._grid.step(BlockCoorDelta(action[0], action[1]))
        return np.array([coor.x, coor.y], dtype=np.float64), reward, terminated

    def step(self, action):
        """Advance one displacement and report episode and doorway-crossing metadata."""
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (2,) or not np.isfinite(action).all() or (np.abs(action) > 1).any():
            raise ValueError("Expected two finite action components in [-1, 1]")
        previous = self._grid.agentCurrentLoc
        candidate = np.array([previous.x, previous.y]) + action
        position, reward, terminated = self._advance(action)
        collision = not np.allclose(position, candidate, rtol=0, atol=1e-4)
        room = self.room_at(position)
        crossed = room is not None and room != self._last_room
        if room is not None:
            self._last_room = room
        self.steps += 1
        self._elapsed += 1
        info = {"door": "A", "room": room, "crossed_door": crossed, "collision": collision}
        truncated = self.episode_length is not None and self._elapsed >= self.episode_length
        return position.astype(self.observation_dtype), float(reward), terminated, truncated, info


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
        """Build the two-room environment used by the AES comparison."""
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
        """Reset the two-room agent to (0.5, 0.5) and clear its episode counters."""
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
        """Advance once and report whether the current doorway was crossed."""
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
