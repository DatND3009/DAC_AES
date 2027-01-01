import numpy as np

from .._gridmap import BlockCoor
from .maze_custom_v2 import MazeCustomV2


class MazeCustomV3(MazeCustomV2):
    layout = "maze_custom_v3"
    TARGET_ROOMS = (1, 2)

    def __init__(self, *, fixed_targets=((75, 25), (25, 75)), episode_length=None,
                 protocol_revision=2, **kwargs):
        """Configure two adjacent-room targets and reward-triggered resets."""
        if episode_length is not None:
            raise ValueError("Custom v3 episodes end on target hits, without a step limit")
        if protocol_revision != 2:
            raise ValueError("Custom v3 requires protocol_revision=2")
        self.protocol_revision = protocol_revision
        super().__init__(fixed_targets=fixed_targets, episode_length=None, **kwargs)

    def _apply_phase(self, phase):
        """Change doors while preserving position, projecting it out of any new wall."""
        previous = self._grid.agentCurrentLoc
        position = np.array([previous.x, previous.y], dtype=float)
        super()._apply_phase(phase)
        cell = np.clip(np.floor(position).astype(int), 0, 99)
        projection = None
        if self.obstacle_mask[cell[1], cell[0]]:
            y, x = np.nonzero(~self.obstacle_mask)
            centers = np.column_stack((x + 0.5, y + 0.5))
            nearest = centers[np.argmin(np.square(centers - position).sum(axis=1))]
            projection = {"from": position.tolist(), "to": nearest.tolist()}
            position = nearest
        self._grid.agentCurrentLoc = BlockCoor(*position)
        self._grid.agentLocs = [BlockCoor(*position)]
        room = self.room_at(position)
        if room is not None:
            self._last_room = room
        return projection

    def step(self, action):
        """Apply scheduled drift, advance once and terminate on a target hit."""
        phase = sum(self.steps >= boundary for boundary in self.drift_steps) if self.door_drift else 0
        changed = phase != self.phase
        projection = self._apply_phase(phase) if changed else None
        self.phase = phase
        state, reward, _, _, info = super().step(action)
        info.update(door_changed=changed, reset_on_reward=bool(reward))
        if changed:
            info.update(door_openings=self._door_info(), door_projection=projection)
        return state, reward, bool(reward), False, info
