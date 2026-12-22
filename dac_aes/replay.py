import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, capacity, seed, device, observation_dim=2, action_dim=2):
        self.capacity, self.device = capacity, device
        self.arrays = tuple(np.empty((capacity, width), dtype=np.float32)
                            for width in (observation_dim, action_dim, 1, observation_dim, 1))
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
