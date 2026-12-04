"""Minimal bounded residual head for V6.2."""
from __future__ import annotations

import torch
from torch import nn


class SharedInteractionResidual(nn.Module):
    """Predict a bounded logit correction from paired shared coordinates."""

    def __init__(self, input_dim: int, hidden_dim: int, bound: float, dropout: float) -> None:
        super().__init__()
        self.bound = float(bound)
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, shared_features: torch.Tensor) -> torch.Tensor:
        raw = self.network(shared_features).squeeze(1)
        return self.bound * torch.tanh(raw / self.bound)
