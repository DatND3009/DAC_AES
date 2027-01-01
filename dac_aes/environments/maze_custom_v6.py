import numpy as np

from .._gridmap import BlockCoor,BlockCoorDelta
from ..maze import DacMaze
from .maze_custom_v5 import MazeCustomV5


class MazeCustomV6(MazeCustomV5):
    layout = "maze_custom_v6"
    EPISODE_LENGTHS=(1000,5000)
    def __init__(self, *, episode_length=1000, protocol_revision=2, **kwargs):
        """Configure legacy tanh actions/collisions and a 1k or 5k reset limit."""
        if episode_length not in (1000,5000) or protocol_revision!=2:
            raise ValueError("Maze v6 uses legacy collisions, revision 2, and reset after 1000 or 5000 steps")
        self._collision_phase=None
        super().__init__(episode_length=episode_length,protocol_revision=1,**kwargs)
        self.protocol_revision=protocol_revision

    def _in_passage(self):
        """Treat only the open interval (48, 53) on either axis as a passage."""
        x,y=self.position
        # Exact contact with a wall face is not inside a passage.
        return 48<x<53 or 48<y<53

    def _advance_action(self,action):
        """Return the next position using the original GridMap collision solver."""
        action=np.asarray(action,dtype=np.float64)
        if action.shape!=(2,) or not np.isfinite(action).all() or (np.abs(action)>1).any():
            raise ValueError("Expected two finite tanh action components in [-1,1]")
        if self._collision_phase!=self.phase:
            vertical,horizontal=self.door_layouts[self.phase]
            DacMaze._set_grid(self,horizontal,vertical_openings=vertical)
            self._collision_phase=self.phase
        position,_,_=self._grid.try_move(BlockCoor(*self.position),BlockCoorDelta(*action))
        return np.array([position.x,position.y],dtype=np.float64)
