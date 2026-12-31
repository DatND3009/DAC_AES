from .maze_custom_v5 import MazeCustomV5


class MazeCustomV6(MazeCustomV5):
    layout = "maze_custom_v6"
    EPISODE_LENGTH = 10000

    def __init__(self, *, episode_length=10000, **kwargs):
        super().__init__(episode_length=episode_length, **kwargs)
