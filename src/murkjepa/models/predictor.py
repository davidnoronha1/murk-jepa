"""Predictors for paired images, frame sequences, and action-conditioned inputs."""

import torch
from torch import Tensor, nn


class MLPPredictor(nn.Module):
    def __init__(self, dim: int, hidden: int = 1024):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, z: Tensor) -> Tensor:
        return self.net(z[:, -1] if z.ndim == 3 else z)


class GRUPredictor(nn.Module):
    def __init__(self, dim: int, hidden: int = 512):
        super().__init__()
        self.gru = nn.GRU(dim, hidden, batch_first=True)
        self.out = nn.Linear(hidden, dim)

    def forward(self, z: Tensor) -> Tensor:
        _, hidden = self.gru(z)
        return self.out(hidden[-1])


class ActionMLPPredictor(nn.Module):
    def __init__(self, dim: int, action_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim + action_dim, dim), nn.GELU(),
                                 nn.Linear(dim, dim))

    def forward(self, z: Tensor, a: Tensor) -> Tensor:
        return self.net(torch.cat((z, a), dim=-1))
