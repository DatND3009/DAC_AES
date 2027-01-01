import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, capacity, seed, device, observation_dim=2, action_dim=2,
                 coordinate_dtype=np.float32, store_action_phase=False):
        """Allocate a seeded circular buffer; coordinate_dtype applies to state, action and next_state."""
        self.capacity, self.device = capacity, device
        widths = (observation_dim, action_dim, 1, observation_dim, 1)
        self.arrays = tuple(np.empty((capacity, width), dtype=coordinate_dtype if i in (0, 1, 3) else np.float32)
                            for i, width in enumerate(widths))
        if store_action_phase:
            self.arrays += (np.empty((capacity, 1), dtype=np.int64),)
        self.rng = np.random.default_rng(seed)
        self.position = self.size = 0

    def add(self, *values):
        """Append one transition in configured field order, overwriting the oldest when full."""
        if len(values) != len(self.arrays):
            raise ValueError('Replay transition does not match the configured fields')
        for array, value in zip(self.arrays, values):
            array[self.position] = value
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        """Sample (state, action, reward, next_state, terminated[, phase]) uniformly with replacement."""
        indices = self.rng.integers(0, self.size, size=batch_size)
        return tuple(torch.as_tensor(array[indices], device=self.device) for array in self.arrays)
