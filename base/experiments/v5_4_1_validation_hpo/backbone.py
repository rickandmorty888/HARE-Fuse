"""Neural components for V5.4 calibrated latent conditional fusion."""
from __future__ import annotations

import torch
from torch import nn


FAMILIES = ("static_fc", "temporal_bold", "dynamic_fc", "smri")


class VectorEncoder(nn.Module):
    def __init__(
        self, input_dim: int, embedding_dim: int, dropout: float = 0.10
    ) -> None:
        super().__init__()
        hidden = max(32, min(64, input_dim // 4))
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )
        self.predictor = nn.Linear(embedding_dim, 1)

    def forward(self, values: torch.Tensor) -> dict[str, torch.Tensor]:
        representation = self.network(values)
        return {
            "representation": representation,
            "logit": self.predictor(representation).squeeze(1),
        }


class TemporalEncoder(nn.Module):
    def __init__(
        self, n_roi: int, embedding_dim: int, dropout: float = 0.10
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(n_roi, 32, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(32, 48, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.LayerNorm(48),
            nn.Linear(48, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )
        self.predictor = nn.Linear(embedding_dim, 1)

    def forward(self, values: torch.Tensor) -> dict[str, torch.Tensor]:
        representation = self.network(values)
        return {
            "representation": representation,
            "logit": self.predictor(representation).squeeze(1),
        }


class FamilyEncoder(nn.Module):
    def __init__(
        self,
        family: str,
        input_dim: int,
        embedding_dim: int = 16,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        if family not in FAMILIES:
            raise ValueError(f"Unknown family: {family}")
        self.family = family
        self.encoder = (
            TemporalEncoder(input_dim, embedding_dim, dropout)
            if family == "temporal_bold"
            else VectorEncoder(input_dim, embedding_dim, dropout)
        )

    def forward(self, values: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.encoder(values)


class ConditionalInnovationResidual(nn.Module):
    """Bounded correction from anchor representation and auxiliary innovation."""

    def __init__(
        self,
        embedding_dim: int = 16,
        hidden_dim: int = 12,
        bound: float = 0.5,
    ) -> None:
        super().__init__()
        self.bound = float(bound)
        # The head sees anchor context, conditional innovation, multiplicative
        # interaction, and absolute innovation. It has no sample-wise gate.
        self.head = nn.Sequential(
            nn.Linear(4 * embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(
        self,
        anchor: torch.Tensor,
        innovation: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        interaction = torch.cat(
            (anchor, innovation, anchor * innovation, innovation.abs()),
            dim=1,
        )
        raw = self.head(interaction).squeeze(1)
        correction = self.bound * torch.tanh(raw / self.bound)
        return {"raw_correction": raw, "correction": correction}


class AnchorOnlyCapacityControl(nn.Module):
    """Capacity-matched control that cannot read an auxiliary representation."""

    def __init__(
        self,
        embedding_dim: int = 16,
        hidden_dim: int = 12,
        bound: float = 0.5,
    ) -> None:
        super().__init__()
        self.bound = float(bound)
        self.surrogate = nn.Linear(embedding_dim, embedding_dim)
        self.head = nn.Sequential(
            nn.Linear(4 * embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, anchor: torch.Tensor) -> dict[str, torch.Tensor]:
        surrogate = self.surrogate(anchor)
        interaction = torch.cat(
            (anchor, surrogate, anchor * surrogate, surrogate.abs()),
            dim=1,
        )
        raw = self.head(interaction).squeeze(1)
        correction = self.bound * torch.tanh(raw / self.bound)
        return {"raw_correction": raw, "correction": correction}
