import numpy as np
import pytest

from hand_portal.geometry import (PointSmoother, convex_hull, jitter,
                                  polygon_area, polygon_centroid)


def test_hull_of_square_with_interior_point():
    pts = np.array([[0, 0], [10, 0], [10, 10], [0, 10], [5, 5]], float)
    hull = convex_hull(pts)
    assert len(hull) == 4
    assert polygon_area(hull) == pytest.approx(100.0)


def test_hull_degenerate_inputs():
    assert len(convex_hull(np.array([[1, 1], [2, 2]], float))) == 2
    collinear = np.array([[0, 0], [1, 1], [2, 2]], float)
    assert polygon_area(convex_hull(collinear)) == 0.0


def test_area_and_centroid():
    tri = np.array([[0, 0], [4, 0], [0, 3]], float)
    assert polygon_area(tri) == pytest.approx(6.0)
    assert polygon_centroid(tri) == pytest.approx([4 / 3, 1.0])


def test_smoother_reduces_jitter():
    rng = np.random.default_rng(3)
    base = np.array([[100, 100], [300, 100], [300, 300], [100, 300]], float)
    raw = base + rng.normal(0, 6, size=(60, 4, 2))
    smoother = PointSmoother(alpha=0.45)
    smooth = np.array([smoother.update(frame) for frame in raw])
    assert jitter(smooth) < jitter(raw) * 0.6


def test_smoother_follows_fast_motion():
    smoother = PointSmoother(alpha=0.3, fast_alpha=0.9, fast_distance=50)
    smoother.update(np.array([[0, 0]], float))
    moved = smoother.update(np.array([[200, 0]], float))
    assert moved[0, 0] > 150  # velocity boost, no heavy lag


def test_smoother_rejects_bad_alpha():
    with pytest.raises(ValueError):
        PointSmoother(alpha=0)
