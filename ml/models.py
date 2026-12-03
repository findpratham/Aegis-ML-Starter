"""Small neural models for tabular and time-window telemetry."""
from __future__ import annotations
import torch
from torch import nn


class MLP(nn.Module):
    """A dense classifier over a flattened 32-sample telemetry window."""
    def __init__(self, features: int, classes: int, window_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(features * window_size, 96), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(96, 48), nn.ReLU(),
            nn.Linear(48, classes),
        )

    def forward(self, x: torch.Tensor):
        return self.net(x)


class CNN1D(nn.Module):
    """A small temporal convolutional model (not a language model)."""
    def __init__(self, features: int, classes: int, window_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(features, 32, kernel_size=5, padding=2), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, classes),
        )

    def forward(self, x: torch.Tensor):
        return self.net(x.transpose(1, 2))


def build_model(name: str, features: int, classes: int, window_size: int) -> nn.Module:
    if name == "mlp":
        return MLP(features, classes, window_size)
    if name == "1d_cnn":
        return CNN1D(features, classes, window_size)
    raise ValueError(f"Unsupported model: {name}. Choose mlp or 1d_cnn.")
