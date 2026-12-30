import numpy as np
import pytest

from airfoil_detector import naca
from airfoil_detector.augment import NoiseConfig, corrupt
from airfoil_detector.geometry import canonicalize, load_profile, rms_residual


def test_four_digit_textbook_values():
    """Max thickness and camber of NACA 2412 match its designation."""
    af = naca.parse("2412")
    pts = af.contour(400)
    vec = canonicalize(pts)
    assert np.isclose((vec[0] - vec[1]).max(), 0.12, atol=2e-3)       # 12 % thick
    x, yc = af.camber_line()
    assert np.isclose(yc.max(), 0.02, atol=1e-4)                        # 2 % camber
    assert np.isclose(x[np.argmax(yc)], 0.40, atol=0.01)                # at 40 % chord


def test_symmetric_section_is_symmetric():
    vec = canonicalize(naca.parse("0012").contour())
    assert np.allclose(vec[0], -vec[1], atol=1e-6)


def test_five_digit_23012_camber_position():
    """NACA 23012: max camber at 15 % chord (Abbott & von Doenhoff)."""
    m, p, t = naca.parse("23012").params()
    assert abs(p - 0.15) < 0.01 and abs(t - 0.12) < 1e-9 and 0.015 < m < 0.02


def test_reflexed_mean_line_ends_at_zero():
    x, yc = naca.parse("23112").camber_line()
    assert abs(yc[0]) < 1e-9 and abs(yc[-1]) < 1e-6


def test_catalogue_size_and_unique():
    cat = naca.catalogue()
    names = [a.name for a in cat]
    assert len(names) == len(set(names)) == 1558 + 684


def test_canonicalize_is_frame_invariant():
    """Rotation, scale and translation of the drawing do not change the canonical form."""
    pts = naca.parse("4415").contour()
    ang = np.deg2rad(17)
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    moved = pts @ R.T * 3.7 + np.array([12.0, -4.0])
    assert rms_residual(canonicalize(pts), canonicalize(moved)) < 1e-6


def test_noisy_profile_stays_close():
    rng = np.random.default_rng(0)
    clean = naca.parse("2412").contour()
    noisy = corrupt(clean, NoiseConfig.fixed(jitter=0.002, dropout=0.3), rng)
    assert rms_residual(canonicalize(clean), canonicalize(noisy)) < 0.01


def test_dat_roundtrip(tmp_path):
    af = naca.parse("2412")
    p = tmp_path / "naca2412.dat"
    naca.write_dat(af, p)
    assert rms_residual(canonicalize(load_profile(p)), canonicalize(af.contour())) < 2e-4


def test_large_coordinates_are_not_mistaken_for_lednicer(tmp_path):
    pts = naca.parse("2412").contour() * 50 + 3.0          # drawing units, first row > 1.5
    p = tmp_path / "drawing.csv"
    np.savetxt(p, pts, delimiter=",", header="x,y", comments="")
    assert len(load_profile(p)) == len(pts)


def test_lednicer_format(tmp_path):
    c = naca.parse("2412").contour(60)
    up, lo = c[:60][::-1], c[59:]                           # both LE -> TE
    p = tmp_path / "led.dat"
    with open(p, "w") as f:
        f.write("NACA 2412\n60. 60.\n\n")
        for x, y in up:
            f.write(f"{x} {y}\n")
        f.write("\n")
        for x, y in np.vstack([[0.0, 0.0], lo[1:]]):
            f.write(f"{x} {y}\n")
    assert rms_residual(canonicalize(load_profile(p)), canonicalize(c)) < 1e-3


def test_bad_designation():
    with pytest.raises(ValueError):
        naca.parse("2O12")
