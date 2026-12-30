"""Load extracted profiles and normalise them to the canonical 2 x 128 form.

Canonical form: leading edge at (0, 0), trailing edge at (1, 0), upper surface first,
each surface sampled at the same 128 cosine-spaced x stations.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import N_SURFACE
from .naca import cosine_stations

STATIONS = cosine_stations(N_SURFACE)


# ----------------------------------------------------------------------------- loading
def load_profile(path: str | Path) -> np.ndarray:
    """Read a .dat (Selig or Lednicer) or .csv/.txt file of x, y points -> (N, 2) contour.

    Header lines and anything non-numeric are skipped. Lednicer files (upper surface
    LE->TE, then lower surface LE->TE, preceded by a point-count line) are converted to
    Selig order (TE -> upper -> LE -> lower -> TE).
    """
    rows = []
    for line in Path(path).read_text(errors="ignore").splitlines():
        parts = line.replace(",", " ").replace(";", " ").split()
        if len(parts) < 2:
            continue
        try:
            rows.append((float(parts[0]), float(parts[1])))
        except ValueError:
            continue
    pts = np.asarray(rows, dtype=float)
    if len(pts) < 10:
        raise ValueError(f"{path}: found only {len(pts)} coordinate rows")
    # Lednicer: first row holds the two surface point counts, which must be whole numbers
    # adding up to the remaining rows (a large first coordinate alone is not enough:
    # extracted drawings are in arbitrary units)
    n_up, n_lo = pts[0]
    if (n_up == int(n_up) and n_lo == int(n_lo) and n_up > 2 and n_lo > 2
            and int(n_up) + int(n_lo) == len(pts) - 1):
        n_up, n_lo = int(n_up), int(n_lo)
        up, lo = pts[1:1 + n_up], pts[1 + n_up:1 + n_up + n_lo]
        pts = np.vstack([up[::-1], lo[1:]])
    return pts


# ----------------------------------------------------------------------------- alignment
def _split_contour(pts: np.ndarray):
    """Return (te, le_index) for an ordered contour.

    Trailing edge = midpoint of the two contour end points (works for sharp, blunt and
    open trailing edges). Leading edge = contour point farthest from that trailing edge.
    """
    te = 0.5 * (pts[0] + pts[-1])
    le_idx = int(np.argmax(np.linalg.norm(pts - te, axis=1)))
    return te, le_idx


def _refine_le(pts: np.ndarray, te: np.ndarray, i: int) -> np.ndarray:
    """Sub-sample leading edge: vertex of a parabola fitted to distance-from-TE
    against arc length over the points around the farthest sample. Without this the
    chord tilts by however far the nearest sample sits from the true LE."""
    lo, hi = max(i - 3, 0), min(i + 4, len(pts))
    if hi - lo < 3:
        return pts[i]
    seg = pts[lo:hi]
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))]
    d = np.linalg.norm(seg - te, axis=1)
    a, b, _ = np.polyfit(s, d, 2)
    if a >= 0:                                   # not a maximum: keep the sample
        return pts[i]
    s_star = np.clip(-b / (2 * a), s[0], s[-1])
    return np.array([np.interp(s_star, s, seg[:, 0]), np.interp(s_star, s, seg[:, 1])])


def _frame(pts, le, te):
    chord_vec = te - le
    chord = float(np.linalg.norm(chord_vec))
    if chord <= 0:
        raise ValueError("Degenerate profile: zero chord")
    ang = np.arctan2(chord_vec[1], chord_vec[0])
    c, s = np.cos(-ang), np.sin(-ang)
    R = np.array([[c, -s], [s, c]])
    return R, chord


def estimate_noise(aligned: np.ndarray, le_idx: int) -> float:
    """Rough jitter estimate (chord units) from mid-chord surface roughness.

    Between 20 % and 80 % chord a NACA surface is smooth, so the scatter of y about a
    local quadratic fit is measurement noise. Median absolute deviation keeps it robust.
    """
    res = []
    for br in (aligned[: le_idx + 1], aligned[le_idx:]):
        mid = br[(br[:, 0] > 0.2) & (br[:, 0] < 0.8)]
        if len(mid) < 8:
            continue
        mid = mid[np.argsort(mid[:, 0])]
        for chunk in np.array_split(mid, max(len(mid) // 8, 1)):
            if len(chunk) >= 5:
                c = np.polyfit(chunk[:, 0], chunk[:, 1], 2)
                res.append(chunk[:, 1] - np.polyval(c, chunk[:, 0]))
    if not res:
        return 0.0
    r = np.concatenate(res)
    return float(1.4826 * np.median(np.abs(r - np.median(r))) * 1.2)  # 1.2: fit absorbs some noise


def _close_trailing_edge(aligned: np.ndarray, le_idx: int, span: float = 0.15,
                         min_gap: float = 0.004, min_extension: float = 0.01):
    """Estimate where an open (truncated) trailing edge would close.

    A profile cut short at the trailing edge would otherwise be stretched to unit chord,
    distorting every station. Fit a straight line to the last `span` of chord on each
    surface (NACA surfaces are nearly straight there) and return their intersection, in
    aligned coordinates, or None if the trailing edge is already closed.
    """
    gap = np.linalg.norm(aligned[0] - aligned[-1])
    # The gap must stand out from the measurement noise: jitter alone opens a closed TE
    # by about 2 sigma, so require more than 4 sigma (and at least min_gap).
    if gap < max(min_gap, 4.0 * estimate_noise(aligned, le_idx)):
        return None
    lines = []
    for br in (aligned[: le_idx + 1], aligned[le_idx:]):
        xmax = br[:, 0].max()
        tail = br[br[:, 0] >= xmax - span]
        if len(tail) < 4:
            return None
        lines.append(np.polyfit(tail[:, 0], tail[:, 1], 1))
    (a1, b1), (a2, b2) = lines
    if abs(a1 - a2) < 1e-9:
        return None
    x = (b2 - b1) / (a1 - a2)
    xend = aligned[:, 0].max()
    # Jitter on a closed trailing edge puts the intersection right at the last point;
    # only a closure at least `min_extension` beyond it is treated as a real truncation.
    if not (xend + min_extension < x < xend + 0.15):
        return None
    return np.array([x, a1 * x + b1])


def align(pts: np.ndarray, close_te: bool = True) -> tuple[np.ndarray, int]:
    """Translate, rotate and scale so LE = (0, 0) and TE = (1, 0).

    With close_te, a truncated trailing edge is extrapolated to its closure point first,
    and the chord is measured to that point instead of the cut edge.
    """
    pts = np.asarray(pts, dtype=float)
    te, le_idx = _split_contour(pts)
    le = _refine_le(pts, te, le_idx)
    R, chord = _frame(pts, le, te)
    out = (pts - le) @ R.T / chord
    if close_te:
        te_new = _close_trailing_edge(out, le_idx)
        if te_new is not None:
            te = le + (te_new * chord) @ R           # back to the original frame
            R, chord = _frame(pts, le, te)
            out = (pts - le) @ R.T / chord
    return out, le_idx


def _resample_surface(branch: np.ndarray) -> np.ndarray:
    """Interpolate y(x) of one surface at the fixed cosine stations."""
    order = np.argsort(branch[:, 0], kind="stable")
    x, y = branch[order, 0], branch[order, 1]
    x, idx = np.unique(x, return_index=True)  # np.interp needs strictly increasing x
    y = y[idx]
    if x[0] > 0.0:                              # make sure the LE point anchors x = 0
        x, y = np.r_[0.0, x], np.r_[0.0, y]
    return np.interp(STATIONS, x, y)            # constant extrapolation past an open TE


def canonicalize(pts: np.ndarray) -> np.ndarray:
    """Any ordered contour -> canonical (2, 128) array [upper_y, lower_y]."""
    aligned, le_idx = align(pts)
    b1, b2 = aligned[: le_idx + 1], aligned[le_idx:]
    if len(b1) < 3 or len(b2) < 3:
        raise ValueError("Contour must run TE -> LE -> TE with points on both surfaces")
    y1, y2 = _resample_surface(b1), _resample_surface(b2)
    # whichever branch sits higher on average is the upper surface
    upper, lower = (y1, y2) if y1.mean() >= y2.mean() else (y2, y1)
    return np.stack([upper, lower]).astype(np.float32)


def to_contour(vec: np.ndarray) -> np.ndarray:
    """Canonical (2, 128) vector back to a plottable Selig-order contour."""
    up = np.column_stack([STATIONS, vec[0]])
    lo = np.column_stack([STATIONS, vec[1]])
    return np.vstack([up[::-1], lo[1:]])


def rms_residual(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """RMS y-deviation (chord units) between canonical vectors; broadcasts over a batch."""
    return np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2, axis=(-2, -1)))
