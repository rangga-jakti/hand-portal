"""Polygon geometry and fingertip smoothing. Pure NumPy, no OpenCV needed."""
from __future__ import annotations

import numpy as np


def convex_hull(points: np.ndarray) -> np.ndarray:
    """Monotone-chain convex hull. Returns hull points counter-clockwise.

    Degenerate inputs (fewer than 3 unique points, or all collinear) return
    the unique points unchanged so callers can check the length.
    """
    pts = np.unique(np.asarray(points, dtype=np.float64).reshape(-1, 2), axis=0)
    if len(pts) < 3:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[np.ndarray] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[np.ndarray] = []
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = np.array(lower[:-1] + upper[:-1])
    return hull if len(hull) >= 3 else pts


def polygon_area(points: np.ndarray) -> float:
    """Absolute shoelace area of a simple polygon."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3:
        return 0.0
    x, y = pts[:, 0], pts[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def polygon_centroid(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return pts.mean(axis=0)


class PointSmoother:
    """Exponential smoothing for a fixed set of tracked points.

    alpha near 1 follows the raw point (responsive, jittery); alpha near 0
    is very stable but laggy. A velocity-aware boost raises alpha when the
    hand moves fast so fast motion does not trail behind.
    """

    def __init__(self, alpha: float = 0.45, fast_alpha: float = 0.85,
                 fast_distance: float = 60.0) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.fast_alpha = fast_alpha
        self.fast_distance = fast_distance
        self._state: np.ndarray | None = None

    def reset(self) -> None:
        self._state = None

    def update(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if self._state is None or self._state.shape != pts.shape:
            self._state = pts.copy()
            return self._state.copy()
        dist = np.linalg.norm(pts - self._state, axis=1, keepdims=True)
        boost = np.clip(dist / max(self.fast_distance, 1e-6), 0.0, 1.0)
        a = self.alpha + (self.fast_alpha - self.alpha) * boost
        self._state = self._state + a * (pts - self._state)
        return self._state.copy()


def jitter(points_series: np.ndarray) -> float:
    """Mean frame-to-frame movement of tracked points, in pixels.

    Used to measure how much smoothing actually stabilises the portal.
    """
    series = np.asarray(points_series, dtype=np.float64)
    if len(series) < 2:
        return 0.0
    steps = np.linalg.norm(np.diff(series, axis=0), axis=2)
    return float(steps.mean())
