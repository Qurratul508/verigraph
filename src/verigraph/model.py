from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .text import hashed_bow


class EvidenceReranker(nn.Module):
    """Small interpretable cross-encoder over hashed claim/evidence features."""

    def __init__(self, dimension: int = 2048, hidden: int = 256, dropout: float = 0.15):
        super().__init__()
        self.dimension = dimension
        self.network = nn.Sequential(
            nn.Linear(dimension * 4, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def featurize(self, claims: list[str], passages: list[str]) -> torch.Tensor:
        rows = []
        for claim, passage in zip(claims, passages, strict=True):
            c, p = hashed_bow(claim, self.dimension), hashed_bow(passage, self.dimension)
            rows.append(torch.cat((c, p, torch.abs(c - p), c * p)))
        return torch.stack(rows)

    def forward(self, claims: list[str], passages: list[str]) -> torch.Tensor:
        return self.network(self.featurize(claims, passages)).squeeze(-1)

    def pairwise_loss(
        self, claims: list[str], positive: list[str], negative: list[str], margin: float = 0.2
    ) -> torch.Tensor:
        return F.margin_ranking_loss(
            self(claims, positive), self(claims, negative), torch.ones(len(claims)), margin=margin
        )


class TemperatureScaler(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_temperature = nn.Parameter(torch.zeros(()))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.log_temperature.exp().clamp_min(1e-3)

