"""Longitudinal branch (PyTorch): LSTM over the user's sequence of baseline-normalised (z-scored) session features."""
import torch
from torch import nn


class SessionLSTM(nn.Module):
    def __init__(self, n_features: int, hidden: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)

    def forward(self, seq):                     # seq: (N, T, F)
        out, _ = self.lstm(seq)
        return out[:, -1]                       # (N, hidden): state after the latest session
