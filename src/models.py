from __future__ import annotations

import torch.nn as nn


class BaselineMLP(nn.Module):
    def __init__(self, input_dim: int = 5625, num_classes: int = 19):
        """Build the simple baseline MLP classifier."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        """Run a forward pass through the baseline network."""
        return self.net(x)


class RegularizedMLP(nn.Module):
    def __init__(
        self, input_dim: int = 5625, num_classes: int = 19, 
        dropout1: float = 0.40,
        dropout2: float = 0.20,
    ):
        """Build the regularized MLP classifier with dropout layers."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout1),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        """Run a forward pass through the regularized network."""
        return self.net(x)


def build_model(name: str, input_dim: int = 5625, num_classes: int = 19) -> nn.Module:
    """Create a model by name: baseline or regularized."""
    if name == "baseline":
        return BaselineMLP(input_dim=input_dim, num_classes=num_classes)
    if name == "regularized":
        return RegularizedMLP(input_dim=input_dim, num_classes=num_classes)
    raise ValueError(f"Unknown model name: {name}")
