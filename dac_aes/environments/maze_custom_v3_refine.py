import gymnasium as gym
import numpy as np

from .._gridmap import BlockCoor, BlockCoorDelta
from ..action_processing import CollisionActionFold, obstacle_rectangles
from .maze_custom_v3 import MazeCustomV3


class MazeCustomV3Refine(MazeCustomV3):
    layout = 'maze_custom_v3_refine'
    observation_dtype = np.float64

    def __init__(self, *, protocol_revision=1, action_backoff=0.01,
                 door_drift=False, target_mode='fixed', **kwargs):
        if protocol_revision != 1 or door_drift or target_mode != 'fixed':
            raise ValueError('v3 refine revision 1 supports steady/fixed targets only')
        super().__init__(protocol_revision=2, door_drift=False, target_mode='fixed', **kwargs)
        self.protocol_revision = protocol_revision
        self.action_backoff = float(action_backoff)
        self._obstacle_rectangles = np.array(obstacle_rectangles(self.obstacle_mask), dtype=float)
        self.observation_space = gym.spaces.Box(0., 100., shape=(2,), dtype=np.float64)
        self.coordinate_dtype = np.float64

    def make_action_processor(self):
        return CollisionActionFold(self.obstacle_mask, self.action_backoff)

    def _advance(self, action):
        old = self._grid.agentCurrentLoc
        start = np.array([old.x, old.y], dtype=np.float64)
        end = start+action
        if np.any(end < -1e-9) or np.any(end > 100+1e-9):
            raise ValueError('Processed action leaves the maze')
        for x0, y0, x1, y1 in self._obstacle_rectangles:
            lower, upper = np.array([x0, y0]), np.array([x1, y1])
            moving = np.abs(action) > 1e-14
            divisor = np.where(moving, action, 1.)
            a, b = (lower-start)/divisor, (upper-start)/divisor
            inside = (start >= lower) & (start <= upper)
            entry = np.where(moving, np.minimum(a,b), np.where(inside,-np.inf,np.inf)).max()
            exit_ = np.where(moving, np.maximum(a,b), np.where(inside,np.inf,-np.inf)).min()
            if exit_ > max(entry,0.)+1e-10 and entry < 1.-1e-9:
                raise ValueError('Unprocessed action crosses an obstacle')
        coor = BlockCoor(*end)
        self._grid.agentCurrentLoc = coor
        self._grid.agentCurrentAct = BlockCoorDelta(*action)
        self._grid.agentLocs.append(BlockCoor(*end))
        self._grid.agentActs.append(self._grid.agentCurrentAct)
        self._grid.nSteps += 1
        return end, 0., False
