import gymnasium as gym
import numpy as np

from .._gridmap import BlockCoor, BlockCoorDelta
from ..action_processing import CollisionActionProjection
from .maze_custom_v3 import MazeCustomV3


class MazeCustomV3Refine(MazeCustomV3):
    layout = 'maze_custom_v3_refine'
    observation_dtype = np.float64

    def __init__(self, *, protocol_revision=1, door_drift=False, target_mode='fixed', wall_backoff=1e-4, **kwargs):
        """Configure v3 with SAlpha actions and float64 coordinates."""
        if protocol_revision != 1:
            raise ValueError('v3 refine requires protocol_revision=1')
        super().__init__(protocol_revision=2, door_drift=door_drift, target_mode=target_mode, **kwargs)
        self.protocol_revision = protocol_revision
        self.wall_backoff = wall_backoff
        self.observation_space = gym.spaces.Box(0., 100., shape=(2,), dtype=np.float64)
        self.coordinate_dtype = np.float64
        self._pending_drift = {}

    def reset(self, *, seed=None, options=None):
        """Reset to start and select targets and layout for the new episode."""
        previous_phase = self.phase
        state, info = super().reset(seed=seed, options=options)
        self._pending_drift = {}
        if seed is None and self.phase != previous_phase:
            self._pending_drift = dict(door_changed=True, door_openings=self._door_info(),
                                       door_projection=None)
        return state, info

    def make_action_processor(self):
        """Build SAlpha projection geometry for the available door phases."""
        masks = None
        if self.door_drift:
            masks = []
            for vertical, horizontal in self.door_layouts:
                horizontal_wall = np.ones_like(self.obstacle_mask)
                vertical_wall = np.ones_like(self.obstacle_mask)
                for low, high in horizontal:
                    horizontal_wall[:, int(low):int(high)] = False
                for low, high in vertical:
                    vertical_wall[int(low):int(high), :] = False
                horizontal_wall[:48, :] = horizontal_wall[53:, :] = False
                vertical_wall[:, :48] = vertical_wall[:, 53:] = False
                masks.append(horizontal_wall | vertical_wall)
        return CollisionActionProjection(self.obstacle_mask, masks, self.wall_backoff)

    def prepare_step(self):
        """Apply due drift when safe and return the current observation and phase."""
        phase = sum(self.steps >= boundary for boundary in self.drift_steps) if self.door_drift else 0
        if phase != self.phase:
            projection = self._apply_phase(phase)
            self.phase = phase
            self._pending_drift = dict(door_changed=True, door_openings=self._door_info(),
                                       door_projection=projection)
        position = self._grid.agentCurrentLoc
        return np.array([position.x, position.y], dtype=np.float64), self.phase

    def step(self, action):
        """Execute the processed action and attach pending door-change metadata."""
        state, reward, terminated, truncated, info = super().step(action)
        info.update(self._pending_drift)
        self._pending_drift = {}
        return state, reward, terminated, truncated, info

    def _advance(self, action):
        """Apply the processed displacement without a second collision projection."""
        old = self._grid.agentCurrentLoc
        start = np.array([old.x, old.y], dtype=np.float64)
        end = start+action
        coor = BlockCoor(*end)
        self._grid.agentCurrentLoc = coor
        self._grid.agentCurrentAct = BlockCoorDelta(*action)
        self._grid.agentLocs.append(BlockCoor(*end))
        self._grid.agentActs.append(self._grid.agentCurrentAct)
        self._grid.nSteps += 1
        return end, 0., False
