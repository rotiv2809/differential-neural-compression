"""Reusable neural network models."""

import torch
from torch import nn

from differential_neural_compression.activations import gelu


class TeacherMLP(nn.Module):
    def __init__(
        self,
        input_dim: int = 4,
        hidden_dim: int = 24,
        output_dim: int = 3,
    ):
        super().__init__()
        self.l1 = nn.Linear(input_dim, hidden_dim)
        self.l2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.l1(x)
        x = gelu(x)
        x = self.l2(x)
        return x
