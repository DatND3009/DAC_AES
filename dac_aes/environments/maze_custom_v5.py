from .maze_custom_v4 import MazeCustomV4


class MazeCustomV5(MazeCustomV4):
    layout = "maze_custom_v5"
    EPISODE_LENGTHS=(5000,10000)

    def __init__(self, *, episode_length=5000, **kwargs):
        """Add a timeout counted anew from each return to start."""
        if episode_length not in self.EPISODE_LENGTHS:
            raise ValueError(f"{self.layout} supports episode_length in {self.EPISODE_LENGTHS}")
        self.episode_length = int(episode_length)
        super().__init__(episode_length=None, **kwargs)

    def reset(self, *, seed=None, options=None):
        """Reset to start and restart the per-episode timeout counter."""
        state, info = super().reset(seed=seed, options=options)
        self.episode_steps = 0
        info.update(episode_steps=0, episode_length=self.episode_length)
        return state, info

    def step(self, action):
        """Truncate after the per-episode step limit unless a target already ended the episode."""
        state, reward, terminated, _, info = super().step(action)
        self.episode_steps += 1
        truncated = not terminated and self.episode_steps >= self.episode_length
        info.update(episode_steps=self.episode_steps, reset_on_timeout=truncated,
                    reset_reason="target_hit" if terminated else "step_limit" if truncated else None)
        if truncated:
            info["events"].append({"event": "episode_timeout", "episode": self.episode,
                                   "episode_steps": self.episode_steps})
        return state, reward, terminated, truncated, info
