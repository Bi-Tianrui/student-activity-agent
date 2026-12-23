"""Small MLP for daytime dysfunction classification."""

from __future__ import annotations

import torch
from torch import nn


class DaytimeMLP(nn.Module):
    def __init__(self, n_features: int = 11, n_classes: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
