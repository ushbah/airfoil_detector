import numpy as np

from airfoil_detector import naca
from airfoil_detector.augment import NoiseConfig, corrupt
from airfoil_detector.dataset import Catalogue, off_catalogue_shapes
from airfoil_detector.evaluate import within_one_digit
from airfoil_detector.matcher import Identifier

CAT = Catalogue.build()


def test_knn_identifies_clean_rediscretised_profile():
    ident = Identifier(CAT, threshold=0.002)
    for name in ("2412", "0012", "23012", "6409"):
        r = ident.identify(naca.parse(name).contour(97), "knn")   # different point count
        assert r.best.name == name and r.is_match


def test_knn_handles_drawing_frame_and_noise():
    ident = Identifier(CAT, threshold=0.01)
    rng = np.random.default_rng(1)
    pts = corrupt(naca.parse("4415").contour(160), NoiseConfig.fixed(0.001, 0.2), rng)
    r = ident.identify(pts, "knn")
    assert within_one_digit(r.best.name, "4415")


def test_off_catalogue_thick_section_is_flagged():
    ident = Identifier(CAT, threshold=0.004)
    contours, labels = off_catalogue_shapes(CAT, n=1, seed=0)   # first kind: t = 28-35 %
    assert labels[0].startswith("thick")
    assert not ident.identify(contours[0], "knn").is_match


def test_within_one_digit():
    assert within_one_digit("2412", "2513")
    assert within_one_digit("0012", "1912")          # P meaningless for symmetric 0012
    assert not within_one_digit("2412", "2415")
    assert not within_one_digit("23012", "23112")    # standard vs reflexed
    assert not within_one_digit("2412", "23012")
