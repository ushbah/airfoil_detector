"""Degrade clean contours so they look like splines extracted from drawings or scans.

Every corruption from the proposal is applied to the raw contour, *before*
canonicalisation, so the model sees exactly what the real pipeline sees.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class NoiseConfig:
    jitter: tuple = (0.001, 0.01)      # Gaussian noise, fraction of chord (0.1-1 %)
    rotation_deg: float = 5.0          # +/- rotation before alignment
    scale: tuple = (0.2, 5.0)          # arbitrary drawing scale
    translate: float = 2.0             # arbitrary drawing offset
    dropout: tuple = (0.10, 0.40)      # fraction of points removed
    te_cut: tuple = (0.02, 0.05)       # fraction of chord truncated at the trailing edge
    te_cut_prob: float = 0.5           # not every extraction loses the TE
    n_points: tuple = (60, 300)        # extracted point count, unevenly spaced

    @classmethod
    def clean(cls) -> "NoiseConfig":
        return cls(jitter=(0, 0), rotation_deg=0, scale=(1, 1), translate=0,
                   dropout=(0, 0), te_cut=(0, 0), te_cut_prob=0, n_points=(200, 200))

    @classmethod
    def fixed(cls, jitter: float, dropout: float, te_cut: float = 0.0) -> "NoiseConfig":
        """Fixed severity, used for the accuracy-vs-noise sweep."""
        return cls(jitter=(jitter, jitter), dropout=(dropout, dropout),
                   te_cut=(te_cut, te_cut), te_cut_prob=1.0 if te_cut else 0.0)


def _uneven_resample(contour: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Re-sample the contour at n points with random, non-uniform arc-length spacing."""
    seg = np.linalg.norm(np.diff(contour, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    s /= s[-1]
    gaps = rng.gamma(shape=2.0, size=n - 1)               # irregular spacing
    u = np.r_[0.0, np.cumsum(gaps)]
    u /= u[-1]
    # keep the leading edge in the sample so dropout, not resampling, decides LE loss
    le = s[np.argmin(contour[:, 0])]
    u = np.unique(np.r_[u, le])
    return np.column_stack([np.interp(u, s, contour[:, 0]), np.interp(u, s, contour[:, 1])])


def corrupt(contour: np.ndarray, cfg: NoiseConfig, rng: np.random.Generator) -> np.ndarray:
    """Apply one random realisation of the extraction noise to a clean Selig contour."""
    pts = _uneven_resample(contour, int(rng.integers(cfg.n_points[0], cfg.n_points[1] + 1)), rng)

    # trailing-edge truncation (chord-wise, before rotation, like a cropped drawing)
    if cfg.te_cut_prob and rng.random() < cfg.te_cut_prob:
        cut = rng.uniform(*cfg.te_cut)
        pts = pts[pts[:, 0] <= 1.0 - cut]

    # point dropout: keep both contour ends so the surfaces stay identifiable
    if cfg.dropout[1] > 0 and len(pts) > 20:
        frac = rng.uniform(*cfg.dropout)
        keep = rng.random(len(pts)) >= frac
        keep[[0, -1]] = True
        pts = pts[keep]

    # measurement jitter
    sigma = rng.uniform(*cfg.jitter)
    if sigma > 0:
        pts = pts + rng.normal(0.0, sigma, pts.shape)

    # arbitrary drawing frame: rotation, scale, offset
    ang = np.deg2rad(rng.uniform(-cfg.rotation_deg, cfg.rotation_deg))
    c, s = np.cos(ang), np.sin(ang)
    pts = pts @ np.array([[c, -s], [s, c]]).T
    pts = pts * rng.uniform(*cfg.scale)
    pts = pts + rng.uniform(-cfg.translate, cfg.translate, size=2)
    return pts
