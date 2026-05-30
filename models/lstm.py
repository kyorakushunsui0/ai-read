"""LSTM-based channel predictor.

Input:  (batch, L, 2N)
Output: (batch, 2N)
"""

import torch
import torch.nn as nn


class LSTMPredictor(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, L, 2N)
        out, _ = self.lstm(x)          # (batch, L, hidden_dim)
        last = out[:, -1, :]           # (batch, hidden_dim)
        return self.head(last)         # (batch, 2N)
