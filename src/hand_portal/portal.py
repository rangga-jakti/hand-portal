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


BORDER_EFFECTS = ("glow", "neon", "lightning", "fire", "rainbow")


def shape_mask(shape: tuple[int, int], points: np.ndarray,
               feather: int = 9) -> np.ndarray:
    """Soft alpha mask of an ordered polygon, concave shapes included.

    Unlike portal_mask this does not take the convex hull, so heart and
    triangle portals keep their real outline.
    """
    height, width = shape
    mask = np.zeros((height, width), dtype=np.uint8)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3 or polygon_area(pts) < 200.0:
        return mask.astype(np.float32)
    cv2.fillPoly(mask, [pts.astype(np.int32)], 255, cv2.LINE_AA)
    if feather > 0:
        k = feather if feather % 2 == 1 else feather + 1
        mask = cv2.GaussianBlur(mask, (k, k), 0)
    return mask.astype(np.float32) / 255.0


def circle_points(center, radius: float, n: int = 48) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c = np.asarray(center, dtype=np.float64)
    return c + radius * np.stack([np.cos(t), np.sin(t)], axis=1)


def heart_points(center, size: float, n: int = 72) -> np.ndarray:
    """Classic parametric heart curve, point at the bottom."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = 16 * np.sin(t) ** 3
    y = (13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t)
         - np.cos(4 * t))
    pts = np.stack([x, -y], axis=1) * (size / 34.0)
    return np.asarray(center, dtype=np.float64) + pts


def triangle_points(apex, base_left, base_right) -> np.ndarray:
    return np.array([apex, base_right, base_left], dtype=np.float64)


def full_frame_points(width: int, height: int, inset: int = 6) -> np.ndarray:
    return np.array([[inset, inset], [width - inset, inset],
                     [width - inset, height - inset],
                     [inset, height - inset]], dtype=np.float64)


def _border_layer(shape, points, effect: str, frame_index: int,
                  glow_color, glow_width: int) -> np.ndarray:
    height, width = shape
    layer = np.zeros((height, width, 3), dtype=np.uint8)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    closed = np.vstack([pts, pts[:1]])
    if effect == "neon":
        centroid = pts.mean(axis=0)
        for scale, color in ((1.03, (255, 60, 220)), (0.97, (255, 230, 60))):
            ring = centroid + (pts - centroid) * scale
            cv2.polylines(layer, [ring.astype(np.int32)], True, color,
                          max(2, glow_width), cv2.LINE_AA)
    elif effect == "lightning":
        rng = np.random.default_rng(frame_index * 7919 + 13)
        jittered = []
        for a, b in zip(closed[:-1], closed[1:]):
            steps = max(2, int(np.linalg.norm(b - a) // 46))
            for s in range(steps):
                p = a + (b - a) * (s / steps)
                if s:
                    p = p + rng.normal(0, 7, 2)
                jittered.append(p)
        cv2.polylines(layer, [np.array(jittered).astype(np.int32)], True,
                      (255, 240, 180), max(2, glow_width - 1), cv2.LINE_AA)
        cv2.polylines(layer, [pts.astype(np.int32)], True,
                      (200, 160, 60), 1, cv2.LINE_AA)
    elif effect == "fire":
        rng = np.random.default_rng(frame_index * 104729 + 7)
        cv2.polylines(layer, [pts.astype(np.int32)], True, (30, 90, 255),
                      glow_width + 5, cv2.LINE_AA)
        cv2.polylines(layer, [pts.astype(np.int32)], True, (60, 190, 255),
                      max(2, glow_width), cv2.LINE_AA)
        for p in pts[:: max(1, len(pts) // 26)]:
            flicker = rng.uniform(14, 38)
            tip = p + np.array([rng.uniform(-8, 8), -flicker])
            cv2.line(layer, tuple(p.astype(int)), tuple(tip.astype(int)),
                     (40, 140, 255), 3, cv2.LINE_AA)
    elif effect == "rainbow":
        n = len(closed) - 1
        for i in range(n):
            hue = int((i / max(1, n) * 179 + frame_index * 2) % 180)
            color = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]),
                                 cv2.COLOR_HSV2BGR)[0, 0]
            cv2.line(layer, tuple(closed[i].astype(int)),
                     tuple(closed[i + 1].astype(int)),
                     tuple(int(c) for c in color), glow_width + 1,
                     cv2.LINE_AA)
    else:  # glow
        cv2.polylines(layer, [pts.astype(np.int32)], True, glow_color,
                      glow_width, cv2.LINE_AA)
    return layer


def composite_polygon(frame: np.ndarray, background: np.ndarray,
                      points: np.ndarray, feather: int = 9,
                      border: str = "glow", frame_index: int = 0,
                      glow_color=(255, 220, 90), glow_width: int = 3,
                      glow_strength: float = 0.85) -> np.ndarray:
    """Reveal background inside an ordered polygon with a border effect."""
    height, width = frame.shape[:2]
    if background.shape[:2] != (height, width):
        background = cv2.resize(background, (width, height))
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    alpha = shape_mask((height, width), pts, feather)[..., None]
    out = (frame.astype(np.float32) * (1.0 - alpha)
           + background.astype(np.float32) * alpha)
    if len(pts) >= 3 and polygon_area(pts) >= 200.0 and glow_strength > 0:
        layer = _border_layer((height, width), pts, border, frame_index,
                              glow_color, glow_width)
        small = cv2.resize(layer, (width // 2, height // 2))
        small = cv2.GaussianBlur(small, (0, 0), sigmaX=3)
        blurred = cv2.resize(small, (width, height))
        out = out + blurred.astype(np.float32) * glow_strength \
            + layer.astype(np.float32) * 0.55
    return np.clip(out, 0, 255).astype(np.uint8)


def ripple_background(background: np.ndarray, frame_index: int,
                      strength: float = 10.0) -> np.ndarray:
    """Sine ripple distortion, used while the wave gesture rings out."""
    height, width = background.shape[:2]
    xs, ys = np.meshgrid(np.arange(width, dtype=np.float32),
                         np.arange(height, dtype=np.float32))
    phase = frame_index * 0.55
    map_x = xs + strength * np.sin(ys / 34.0 + phase)
    map_y = ys + strength * 0.6 * np.cos(xs / 40.0 + phase)
    return cv2.remap(background, map_x, map_y, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT)


class Particles:
    """Fingertip particle bursts for the finger-gun gesture."""

    def __init__(self, max_particles: int = 240):
        self.max_particles = max_particles
        self._pos = np.zeros((0, 2))
        self._vel = np.zeros((0, 2))
        self._life = np.zeros(0)

    def burst(self, origin, count: int = 72, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        angles = rng.uniform(0, 2 * np.pi, count)
        speeds = rng.uniform(2.5, 12.0, count)
        pos = np.tile(np.asarray(origin, dtype=np.float64), (count, 1))
        vel = np.stack([np.cos(angles) * speeds,
                        np.sin(angles) * speeds - 1.5], axis=1)
        self._pos = np.vstack([self._pos, pos])[-self.max_particles:]
        self._vel = np.vstack([self._vel, vel])[-self.max_particles:]
        self._life = np.concatenate(
            [self._life, rng.uniform(0.6, 1.0, count)])[-self.max_particles:]

    def step(self, frame: np.ndarray) -> np.ndarray:
        if len(self._life) == 0:
            return frame
        self._pos = self._pos + self._vel
        self._vel = self._vel * 0.94 + np.array([0.0, 0.22])
        self._life = self._life - 0.03
        alive = self._life > 0
        self._pos, self._vel, self._life = (self._pos[alive],
                                            self._vel[alive],
                                            self._life[alive])
        out = frame.copy()
        for (x, y), life in zip(self._pos, self._life):
            color = (int(140 + 115 * life), int(200 + 55 * life), 255)
            cv2.circle(out, (int(x), int(y)), max(1, int(6 * life)),
                       color, -1, cv2.LINE_AA)
        return out

    def __len__(self) -> int:
        return len(self._life)


def draw_trails(frame: np.ndarray, histories, color=(255, 220, 90)
                ) -> np.ndarray:
    """Fading fingertip trails; histories is a list of point deques."""
    out = frame.copy()
    for history in histories:
        pts = list(history)
        for i in range(1, len(pts)):
            fade = i / max(1, len(pts))
            c = tuple(int(v * fade * 0.8) for v in color)
            cv2.line(out, tuple(np.asarray(pts[i - 1]).astype(int)),
                     tuple(np.asarray(pts[i]).astype(int)), c,
                     max(1, int(3 * fade)), cv2.LINE_AA)
    return out
