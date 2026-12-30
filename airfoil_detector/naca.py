"""Analytic NACA 4- and 5-digit airfoil generator.

Equations follow NACA Report 460 (4-digit), NACA Report 537 (5-digit) and
Abbott & von Doenhoff, *Theory of Wing Sections*, Ch. 6 and Appendix II.

All coordinates are in chord units (chord = 1, leading edge at the origin).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# --- 5-digit mean-line constants (Abbott & von Doenhoff, Appendix II) -------------
# Tabulated for design lift coefficient Cl = 0.3 (first digit L = 2).
# k1 scales linearly with the design lift coefficient.
# key = (P, Q): P = position digit, Q = 0 standard / 1 reflexed
_FIVE_DIGIT_STANDARD = {
    1: (0.0580, 361.400),   # 210: max camber at 5 % chord
    2: (0.1260, 51.640),    # 220: 10 %
    3: (0.2025, 15.957),    # 230: 15 %
    4: (0.2900, 6.643),     # 240: 20 %
    5: (0.3910, 3.230),     # 250: 25 %
}
_FIVE_DIGIT_REFLEXED = {    # (r, k1, k2/k1)
    2: (0.1300, 51.990, 0.000764),   # 221
    3: (0.2170, 15.793, 0.00677),    # 231
    4: (0.3180, 6.520, 0.0303),      # 241
    5: (0.4410, 3.191, 0.1355),      # 251
}


def cosine_stations(n: int) -> np.ndarray:
    """x stations clustered at leading and trailing edge: x = 0.5 (1 - cos beta)."""
    beta = np.linspace(0.0, np.pi, n)
    return 0.5 * (1.0 - np.cos(beta))


def thickness(x: np.ndarray, t: float, closed_te: bool = True) -> np.ndarray:
    """NACA 4-digit half-thickness distribution (shared by the 5-digit series)."""
    a4 = -0.1036 if closed_te else -0.1015
    return 5.0 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2
                      + 0.2843 * x**3 + a4 * x**4)


def camber_4digit(x: np.ndarray, m: float, p: float) -> tuple[np.ndarray, np.ndarray]:
    """Parabolic 4-digit mean line and its slope."""
    if m == 0.0 or p == 0.0:
        return np.zeros_like(x), np.zeros_like(x)
    fwd = x < p
    yc = np.where(fwd, m / p**2 * (2 * p * x - x**2),
                  m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x**2))
    dyc = np.where(fwd, 2 * m / p**2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    return yc, dyc


def camber_5digit(x: np.ndarray, L: int, P: int, Q: int) -> tuple[np.ndarray, np.ndarray]:
    """5-digit mean line (standard Q=0 or reflexed Q=1) and its slope."""
    scale = L / 2.0  # constants are tabulated for L = 2 (Cl = 0.3)
    if Q == 0:
        r, k1 = _FIVE_DIGIT_STANDARD[P]
        k1 *= scale
        fwd = x < r
        yc = np.where(fwd, k1 / 6 * (x**3 - 3 * r * x**2 + r**2 * (3 - r) * x),
                      k1 * r**3 / 6 * (1 - x))
        dyc = np.where(fwd, k1 / 6 * (3 * x**2 - 6 * r * x + r**2 * (3 - r)),
                       -k1 * r**3 / 6 * np.ones_like(x))
        return yc, dyc
    r, k1, k21 = _FIVE_DIGIT_REFLEXED[P]
    k1 *= scale
    fwd = x < r
    yc = np.where(fwd,
                  k1 / 6 * ((x - r) ** 3 - k21 * (1 - r) ** 3 * x - r**3 * x + r**3),
                  k1 / 6 * (k21 * (x - r) ** 3 - k21 * (1 - r) ** 3 * x - r**3 * x + r**3))
    dyc = np.where(fwd,
                   k1 / 6 * (3 * (x - r) ** 2 - k21 * (1 - r) ** 3 - r**3),
                   k1 / 6 * (3 * k21 * (x - r) ** 2 - k21 * (1 - r) ** 3 - r**3))
    return yc, dyc


def surfaces(x: np.ndarray, yc: np.ndarray, dyc: np.ndarray, yt: np.ndarray):
    """Apply thickness normal to the mean line -> upper and lower surface points."""
    th = np.arctan(dyc)
    xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)
    return np.column_stack([xu, yu]), np.column_stack([xl, yl])


@dataclass(frozen=True)
class Airfoil:
    """One catalogue entry."""
    name: str           # e.g. "2412" or "23012"
    family: str         # "4" or "5"
    digits: tuple       # raw designation digits
    t: float            # max thickness / chord

    def contour(self, n: int = 160) -> np.ndarray:
        """Closed contour in Selig order: TE -> upper -> LE -> lower -> TE, shape (2n-1, 2)."""
        x = cosine_stations(n)
        yt = thickness(x, self.t)
        if self.family == "4":
            M, P = self.digits[0], self.digits[1]
            yc, dyc = camber_4digit(x, M / 100.0, P / 10.0)
        else:
            L, P, Q = self.digits[0], self.digits[1], self.digits[2]
            yc, dyc = camber_5digit(x, L, P, Q)
        up, lo = surfaces(x, yc, dyc, yt)
        return np.vstack([up[::-1], lo[1:]])

    def camber_line(self, n: int = 400) -> tuple[np.ndarray, np.ndarray]:
        x = cosine_stations(n)
        if self.family == "4":
            yc, _ = camber_4digit(x, self.digits[0] / 100.0, self.digits[1] / 10.0)
        else:
            yc, _ = camber_5digit(x, *self.digits[:3])
        return x, yc

    def params(self) -> np.ndarray:
        """Geometric targets shared by both families: (max camber m, its position p, thickness t).

        For the 4-digit series these equal M/100, P/10, XX/100 exactly. For the 5-digit
        series they are measured from the generated mean line, so one regressor covers both.
        """
        if self.family == "4":
            M, P = self.digits[0], self.digits[1]
            return np.array([M / 100.0, (P / 10.0) if M else 0.0, self.t])
        x, yc = self.camber_line()
        i = int(np.argmax(yc))
        return np.array([float(yc[i]), float(x[i]), self.t])


def parse(name: str) -> Airfoil:
    """Parse '2412', 'NACA 23012', 'naca0012' into an Airfoil."""
    s = name.upper().replace("NACA", "").replace(" ", "").replace("-", "")
    if len(s) == 4 and s.isdigit():
        M, P, XX = int(s[0]), int(s[1]), int(s[2:])
        if M and not P:
            raise ValueError(f"NACA {s}: cambered 4-digit section needs P > 0")
        return Airfoil(s, "4", (M, P), XX / 100.0)
    if len(s) == 5 and s.isdigit():
        L, P, Q, XX = int(s[0]), int(s[1]), int(s[2]), int(s[3:])
        table = _FIVE_DIGIT_STANDARD if Q == 0 else _FIVE_DIGIT_REFLEXED
        if Q not in (0, 1) or P not in table or L < 1:
            raise ValueError(f"NACA {s}: unsupported 5-digit mean line {L}{P}{Q}")
        return Airfoil(s, "5", (L, P, Q), XX / 100.0)
    raise ValueError(f"Not a NACA 4- or 5-digit designation: {name!r}")


def catalogue(thickness_range=range(6, 25), five_digit_L=range(1, 5)) -> list[Airfoil]:
    """Every NACA section in the proposal's range.

    4-digit: M 0-9, P 1-9 (P irrelevant for symmetric 00XX), XX 06-24  -> 1,558 sections
    5-digit: L 1-4, standard P 1-5 / reflexed P 2-5, XX 06-24          ->   684 sections
    """
    out: list[Airfoil] = []
    for XX in thickness_range:
        out.append(parse(f"00{XX:02d}"))
        for M in range(1, 10):
            for P in range(1, 10):
                out.append(parse(f"{M}{P}{XX:02d}"))
        for L in five_digit_L:
            for P in _FIVE_DIGIT_STANDARD:
                out.append(parse(f"{L}{P}0{XX:02d}"))
            for P in _FIVE_DIGIT_REFLEXED:
                out.append(parse(f"{L}{P}1{XX:02d}"))
    return out


def write_dat(airfoil: Airfoil, path, n: int = 100) -> None:
    """Write a Selig-format .dat file (same convention as Airfoil Tools)."""
    pts = airfoil.contour(n)
    with open(path, "w") as f:
        f.write(f"NACA {airfoil.name}\n")
        for x, y in pts:
            f.write(f"{x: .6f} {y: .6f}\n")
