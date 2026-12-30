"""Catalogue, train/val/test split by airfoil, augmented sample generation, open-set shapes."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import naca
from .augment import NoiseConfig, corrupt
from .geometry import canonicalize

CONTOUR_POINTS = 160  # points per surface used to render clean catalogue contours


@dataclass
class Catalogue:
    """The reference database: every NACA section with its canonical vector and parameters."""
    airfoils: list
    names: np.ndarray       # (N,) designation strings
    vectors: np.ndarray     # (N, 2, 128) canonical clean shapes
    params: np.ndarray      # (N, 3) geometric (m, p, t)
    family: np.ndarray      # (N,) "4" / "5"
    contours: list          # clean Selig contours, for augmentation

    @classmethod
    def build(cls) -> "Catalogue":
        afs = naca.catalogue()
        contours = [a.contour(CONTOUR_POINTS) for a in afs]
        return cls(
            airfoils=afs,
            names=np.array([a.name for a in afs]),
            vectors=np.stack([canonicalize(c) for c in contours]),
            params=np.stack([a.params() for a in afs]).astype(np.float32),
            family=np.array([a.family for a in afs]),
            contours=contours,
        )

    def index(self, name: str) -> int:
        return int(np.flatnonzero(self.names == naca.parse(name).name)[0])

    def __len__(self) -> int:
        return len(self.names)


def split_by_airfoil(n: int, seed: int = 0, frac=(0.8, 0.1, 0.1)):
    """80/10/10 split of airfoil *indices*, so no copy of a test airfoil is seen in training."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    a = int(round(frac[0] * n))
    b = a + int(round(frac[1] * n))
    return np.sort(idx[:a]), np.sort(idx[a:b]), np.sort(idx[b:])


def make_samples(cat: Catalogue, indices: np.ndarray, copies: int, cfg: NoiseConfig,
                 seed: int, include_clean: bool = True):
    """Corrupted copies of the given airfoils -> (X, y_params, y_class).

    X: (S, 2, 128) float32 canonical vectors; y_class indexes the full catalogue.
    """
    rng = np.random.default_rng(seed)
    X, cls = [], []
    for i in indices:
        if include_clean:
            X.append(cat.vectors[i])
            cls.append(i)
        for _ in range(copies):
            try:
                X.append(canonicalize(corrupt(cat.contours[i], cfg, rng)))
                cls.append(i)
            except ValueError:  # an extreme corruption can destroy a surface; skip it
                continue
    cls = np.asarray(cls, dtype=np.int64)
    return np.stack(X).astype(np.float32), cat.params[cls], cls


# ----------------------------------------------------------------------- open-set shapes
def _hicks_henne(x: np.ndarray, loc: float, width: float = 3.0) -> np.ndarray:
    return np.sin(np.pi * x ** (np.log(0.5) / np.log(loc))) ** width


def off_catalogue_shapes(cat: Catalogue, n: int = 300, seed: int = 123):
    """Profiles that are *not* in the catalogue, to test the "no close match" flag.

    Three kinds, n/3 each: over-thick sections (t 28-35 %), over-cambered sections
    (m 11-15 %), and catalogue sections with a smooth Hicks-Henne bump of 1-2 % chord.
    Returns (contours, labels).
    """
    rng = np.random.default_rng(seed)
    x = naca.cosine_stations(CONTOUR_POINTS)
    contours, labels = [], []
    for k in range(n):
        kind = k % 3
        if kind == 0:
            t, m, p = rng.uniform(0.28, 0.35), rng.uniform(0, 0.06), rng.uniform(0.2, 0.6)
            label = f"thick t={t:.2f}"
        elif kind == 1:
            t, m, p = rng.uniform(0.08, 0.20), rng.uniform(0.11, 0.15), rng.uniform(0.2, 0.6)
            label = f"camber m={m:.2f}"
        if kind in (0, 1):
            yc, dyc = naca.camber_4digit(x, m, p)
            up, lo = naca.surfaces(x, yc, dyc, naca.thickness(x, t))
        else:
            base = cat.airfoils[int(rng.integers(len(cat)))]
            c = base.contour(CONTOUR_POINTS)
            up, lo = c[:CONTOUR_POINTS][::-1].copy(), c[CONTOUR_POINTS - 1:].copy()
            amp, loc = rng.uniform(0.01, 0.02) * rng.choice([-1, 1]), rng.uniform(0.2, 0.8)
            surf = up if rng.random() < 0.5 else lo
            surf[:, 1] += amp * _hicks_henne(np.clip(surf[:, 0], 1e-9, 1), loc)
            label = f"{base.name}+bump"
        contours.append(np.vstack([up[::-1], lo[1:]]))
        labels.append(label)
    return contours, labels
