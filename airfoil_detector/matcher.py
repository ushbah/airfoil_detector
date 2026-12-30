"""Turn model outputs into a ranked list of NACA designations, with confidence and open-set flag.

Three identification methods share the same ranking and open-set logic:

* ``knn``         baseline, no training: nearest catalogue shapes by aligned distance.
* ``regressor``   proposed model: CNN predicts (m, p, t); candidates nearest in parameter space.
* ``classifier``  optional: CNN softmax over all catalogue designations.

Each method proposes ``n_candidates`` designations; the final top-k is ranked by RMS
residual against the query (``rerank="rms"``, as in the proposal), by the method's own
score (``rerank="model"``), or, for the regressor, by residual plus parameter distance
(``rerank="hybrid"``, the default, see ``rank``). The best residual is the confidence measure, and a best
residual above the calibrated threshold returns "no close match".
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors

from .dataset import Catalogue
from .geometry import canonicalize, rms_residual
from .models import AirfoilCNN


@dataclass
class Match:
    name: str
    rms: float              # RMS y-deviation from the query, chord units
    confidence: float       # 0.5 at the open-set threshold, -> 1 for a perfect fit
    params: np.ndarray      # catalogue (m, p, t)


@dataclass
class Result:
    method: str
    matches: list
    is_match: bool                      # False -> "no close match"
    predicted_params: np.ndarray | None = None
    query: np.ndarray | None = field(default=None, repr=False)

    @property
    def best(self) -> Match:
        return self.matches[0]


class KNNBaseline:
    """Nearest neighbours on canonical vectors. After canonicalisation (translation,
    rotation and scale removed) Euclidean distance is the aligned (Procrustes-type) distance."""

    def __init__(self, cat: Catalogue):
        self.nn = NearestNeighbors().fit(cat.vectors.reshape(len(cat), -1))

    def candidates(self, X: np.ndarray, k: int):
        d, idx = self.nn.kneighbors(X.reshape(len(X), -1), n_neighbors=k)
        return idx, d  # score: lower is better


def _merge_unique(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise union of two index arrays, keeping a fixed width by padding with each
    row's first entry (duplicates are removed again after ranking)."""
    out = np.empty((len(a), a.shape[1] + b.shape[1]), dtype=a.dtype)
    for r in range(len(a)):
        u = list(dict.fromkeys(np.r_[a[r], b[r]].tolist()))
        out[r] = u + [u[0]] * (out.shape[1] - len(u))
    return out


def _dedupe_top(idx: np.ndarray, vals: np.ndarray, k: int):
    """First k distinct indices per row (rows are already in rank order)."""
    ti = np.empty((len(idx), k), dtype=idx.dtype)
    tv = np.empty((len(idx), k), dtype=vals.dtype)
    for r in range(len(idx)):
        _, first = np.unique(idx[r], return_index=True)
        keep = np.sort(first)[:k]
        ti[r], tv[r] = idx[r, keep], vals[r, keep]
    return ti, tv


class Identifier:
    n_shape_candidates = 10

    def __init__(self, cat: Catalogue, regressor: AirfoilCNN | None = None,
                 classifier: AirfoilCNN | None = None, param_mean=None, param_std=None,
                 threshold: float = 0.01, n_candidates: int = 30, device: str = "cpu"):
        self.cat = cat
        self.knn = KNNBaseline(cat)
        self.regressor = regressor.eval().to(device) if regressor is not None else None
        self.classifier = classifier.eval().to(device) if classifier is not None else None
        self.param_mean = np.asarray(param_mean if param_mean is not None else cat.params.mean(0))
        self.param_std = np.asarray(param_std if param_std is not None else cat.params.std(0))
        self.threshold = float(threshold)
        self.n_candidates = n_candidates
        self.device = device
        self._param_nn = NearestNeighbors().fit(self._z(cat.params))

    # ---------------------------------------------------------------- helpers
    def _z(self, p):
        return (np.asarray(p) - self.param_mean) / self.param_std

    @torch.no_grad()
    def _forward(self, model, X, batch=1024):
        out = []
        for i in range(0, len(X), batch):
            out.append(model(torch.from_numpy(X[i:i + batch]).to(self.device)).cpu().numpy())
        return np.concatenate(out)

    def predict_params(self, X: np.ndarray) -> np.ndarray:
        if self.regressor is None:
            raise RuntimeError("No regressor loaded")
        return self._forward(self.regressor, X) * self.param_std + self.param_mean

    def param_distance(self, p: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Standardised distance between predicted params (B, 3) and candidates (B, K).

        Camber position is meaningless for a symmetric section, so its term is weighted by
        the smaller of the two cambers (full weight from 1 % camber upwards).
        """
        cand = self.cat.params[idx]                                   # (B, K, 3)
        d = (self._z(p)[:, None] - self._z(cand))                     # (B, K, 3)
        w = np.clip(np.minimum(p[:, None, 0], cand[..., 0]) / 0.01, 0.0, 1.0)
        d[..., 1] *= w
        return np.linalg.norm(d, axis=-1)

    def confidence(self, rms):
        return 0.5 ** (np.asarray(rms) / self.threshold)

    # ---------------------------------------------------------------- candidates
    def candidates(self, X: np.ndarray, method: str):
        """(B, n_candidates) catalogue indices ordered by the method's own score,
        plus predicted params for the regressor."""
        k = self.n_candidates
        if method == "knn":
            idx, _ = self.knn.candidates(X, k)
            return idx, None
        if method == "regressor":
            p = self.predict_params(X)
            _, idx = self._param_nn.kneighbors(self._z(p), n_neighbors=k)
            # also admit the closest shapes, so a section the parameter prediction misses
            # (e.g. a symmetric one predicted with a little camber) can still be ranked
            shape_idx, _ = self.knn.candidates(X, self.n_shape_candidates)
            return _merge_unique(idx, shape_idx), p
        if method == "classifier":
            if self.classifier is None:
                raise RuntimeError("No classifier loaded")
            logits = self._forward(self.classifier, X)
            return np.argsort(-logits, axis=1)[:, :k], None
        raise ValueError(f"Unknown method {method!r}")

    def rank(self, X: np.ndarray, method: str = "regressor", rerank: str = "hybrid",
             top_k: int = 5, lam: float = 1.0):
        """Batch identification -> (top_k indices, their RMS, best RMS, predicted params).

        rerank:
          "rms"    - geometric residual only (proposal default; collapses to k-NN under noise)
          "model"  - the method's own order (param distance / softmax / shape distance)
          "hybrid" - regressor only: rms / best_rms + lam * parameter-space distance.
                     Residual alone is dominated by measurement noise, so the learned
                     parameters break the tie between near-identical neighbours.
                     lam = 1 was tuned on the validation split. Other methods fall back to rms.
        """
        idx, p = self.candidates(X, method)
        rms = rms_residual(X[:, None], self.cat.vectors[idx])        # (B, n_candidates)
        if rerank == "hybrid" and p is not None:
            zd = self.param_distance(p, idx)
            floor = np.maximum(rms.min(1, keepdims=True), 1e-5)  # exact catalogue shape -> rms 0
            order = np.argsort(rms / floor + lam * zd, axis=1, kind="stable")
        elif rerank in ("rms", "hybrid"):
            order = np.argsort(rms, axis=1, kind="stable")
        else:
            order = np.tile(np.arange(idx.shape[1]), (len(X), 1))
        top, top_rms = _dedupe_top(np.take_along_axis(idx, order, 1),
                                   np.take_along_axis(rms, order, 1), top_k)
        return top, top_rms, rms.min(axis=1), p

    # ---------------------------------------------------------------- single query
    def identify(self, contour: np.ndarray, method: str = "regressor", rerank: str = "hybrid",
                 top_k: int = 5) -> Result:
        """Identify one ordered contour (any scale, angle, point count)."""
        q = canonicalize(np.asarray(contour, dtype=float))[None]
        top, top_rms, best, p = self.rank(q, method, rerank, top_k)
        matches = [Match(str(self.cat.names[i]), float(r), float(self.confidence(r)),
                         self.cat.params[i]) for i, r in zip(top[0], top_rms[0])]
        return Result(method, matches, bool(best[0] <= self.threshold),
                      None if p is None else p[0], q[0])

    # ---------------------------------------------------------------- persistence
    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        meta = dict(param_mean=self.param_mean.tolist(), param_std=self.param_std.tolist(),
                    threshold=self.threshold, n_candidates=self.n_candidates,
                    n_classes=len(self.cat))
        if self.regressor is not None:
            torch.save(self.regressor.state_dict(), folder / "regressor.pt")
        if self.classifier is not None:
            torch.save(self.classifier.state_dict(), folder / "classifier.pt")
        (folder / "identifier.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, folder: str | Path, cat: Catalogue | None = None, device: str = "cpu"):
        folder = Path(folder)
        cat = cat or Catalogue.build()
        meta = json.loads((folder / "identifier.json").read_text())
        reg = clf = None
        if (folder / "regressor.pt").exists():
            reg = AirfoilCNN(3)
            reg.load_state_dict(torch.load(folder / "regressor.pt", map_location=device, weights_only=True))
        if (folder / "classifier.pt").exists():
            clf = AirfoilCNN(meta["n_classes"])
            clf.load_state_dict(torch.load(folder / "classifier.pt", map_location=device, weights_only=True))
        return cls(cat, reg, clf, meta["param_mean"], meta["param_std"], meta["threshold"],
                   meta["n_candidates"], device)
