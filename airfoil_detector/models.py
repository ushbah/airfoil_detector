"""1D CNN used as a parameter regressor (proposed model) or as a designation classifier."""
from __future__ import annotations

import torch
from torch import nn

INPUT_SCALE = 10.0  # canonical y values are ~0.1; scale them to ~1 for the network


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, kernel_size=5, padding=2),
        nn.BatchNorm1d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv1d(c_out, c_out, kernel_size=5, padding=2),
        nn.BatchNorm1d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool1d(2),
    )


class AirfoilCNN(nn.Module):
    """Input (B, 2, 128): upper and lower surface y at fixed cosine stations.

    The first step derives camber (mean of the surfaces) and thickness (difference) as
    two extra channels: a fixed linear map, so the input is still the 2 x 128 vector,
    but the network does not have to learn that decomposition itself.

    out_dim = 3 -> regressor of (m, p, t); out_dim = N -> classifier over N designations.
    """

    def __init__(self, out_dim: int, width: int = 32, dropout: float = 0.2):
        super().__init__()
        w = width
        self.features = nn.Sequential(
            _block(4, w), _block(w, 2 * w), _block(2 * w, 4 * w), _block(4 * w, 4 * w),
        )
        # 128 stations / 2^4 = 8 positions; keep position information (not global pooling),
        # because *where* camber peaks is one of the targets
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4 * w * 8, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * INPUT_SCALE
        up, lo = x[:, :1], x[:, 1:2]
        x = torch.cat([up, lo, 0.5 * (up + lo), up - lo], dim=1)
        return self.head(self.features(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
