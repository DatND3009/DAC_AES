import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, capacity, seed, device, observation_dim=2, action_dim=2,
                 coordinate_dtype=np.float32):
        self.capacity, self.device = capacity, device
        widths = (observation_dim, action_dim, 1, observation_dim, 1)
        self.arrays = tuple(np.empty((capacity, width), dtype=coordinate_dtype if i in (0, 1, 3) else np.float32)
                            for i, width in enumerate(widths))
        self.rng = np.random.default_rng(seed)
        self.position = self.size = 0

    def add(self, *values):
        for array, value in zip(self.arrays, values):
            array[self.position] = value
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        indices = self.rng.integers(0, self.size, size=batch_size)
        return tuple(torch.as_tensor(array[indices], device=self.device) for array in self.arrays)
