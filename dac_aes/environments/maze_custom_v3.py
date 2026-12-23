from .maze_custom_v2 import MazeCustomV2


class MazeCustomV3(MazeCustomV2):
    layout = "maze_custom_v3"
    TARGET_ROOMS = (0, 1, 2, 3)

    def __init__(self, *, fixed_targets=((25, 25), (75, 25), (25, 75), (75, 75)), **kwargs):
        super().__init__(fixed_targets=fixed_targets, **kwargs)
