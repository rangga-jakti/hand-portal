"""Portal compositing: feathered mask, glowing edge, background reveal."""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import convex_hull, polygon_area


def portal_mask(shape: tuple[int, int], points: np.ndarray,
                feather: int = 9) -> np.ndarray:
    """Soft alpha mask (float32, 0..1) of the convex hull of the points.

    Feathering the edge hides the hard cut-out look of a binary mask.
    """
    height, width = shape
    mask = np.zeros((height, width), dtype=np.uint8)
    hull = convex_hull(points)
    if len(hull) < 3 or polygon_area(hull) < 200.0:
        return mask.astype(np.float32)
    cv2.fillPoly(mask, [hull.astype(np.int32)], 255, cv2.LINE_AA)
    if feather > 0:
        k = feather if feather % 2 == 1 else feather + 1
        mask = cv2.GaussianBlur(mask, (k, k), 0)
    return mask.astype(np.float32) / 255.0


def composite(frame: np.ndarray, background: np.ndarray,
              points: np.ndarray, feather: int = 9,
              glow_color=(255, 220, 90), glow_width: int = 3,
              glow_strength: float = 0.85) -> np.ndarray:
    """Reveal `background` inside the fingertip polygon, glow on the edge."""
    height, width = frame.shape[:2]
    if background.shape[:2] != (height, width):
        background = cv2.resize(background, (width, height))
    alpha = portal_mask((height, width), points, feather)[..., None]
    out = (frame.astype(np.float32) * (1.0 - alpha)
           + background.astype(np.float32) * alpha)

    hull = convex_hull(points)
    if len(hull) >= 3 and polygon_area(hull) >= 200.0 and glow_strength > 0:
        glow = np.zeros_like(frame)
        cv2.polylines(glow, [hull.astype(np.int32)], True, glow_color,
                      glow_width, cv2.LINE_AA)
        small = cv2.resize(glow, (width // 2, height // 2))
        small = cv2.GaussianBlur(small, (0, 0), sigmaX=3)
        glow = cv2.resize(small, (width, height))
        sharp = np.zeros_like(frame)
        cv2.polylines(sharp, [hull.astype(np.int32)], True, glow_color,
                      max(1, glow_width - 1), cv2.LINE_AA)
        out = out + glow.astype(np.float32) * glow_strength \
            + sharp.astype(np.float32) * 0.55
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_fingertips(frame: np.ndarray, points: np.ndarray,
                    color=(255, 220, 90)) -> np.ndarray:
    out = frame.copy()
    for x, y in np.asarray(points).reshape(-1, 2):
        cv2.circle(out, (int(x), int(y)), 7, color, -1, cv2.LINE_AA)
        cv2.circle(out, (int(x), int(y)), 7, (30, 30, 30), 2, cv2.LINE_AA)
    return out
