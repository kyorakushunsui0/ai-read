"""PyTorch Dataset for channel prediction."""

import numpy as np
import torch
from torch.utils.data import Dataset


class ChannelPredictionDataset(Dataset):
    """Simple map-style dataset for (X, Y) pairs stored as float32 arrays."""

    def __init__(self, X: np.ndarray, Y: np.ndarray):
        self.X = torch.from_numpy(X)
        self.Y = torch.from_numpy(Y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]
