"""Procedural portal backgrounds plus image-folder backgrounds.

Procedural scenes need no downloads, so the portal works offline out of
the box. Drop .jpg or .png files into backgrounds/ to add your own.
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np


def _gradient(width: int, height: int, top, bottom) -> np.ndarray:
    t = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    top = np.array(top, dtype=np.float32)[None, None, :]
    bottom = np.array(bottom, dtype=np.float32)[None, None, :]
    img = top * (1.0 - t) + bottom * t
    return np.repeat(img, width, axis=1).astype(np.uint8)


def sunset(width: int, height: int, frame: int = 0) -> np.ndarray:
    img = _gradient(width, height, (90, 40, 140), (30, 120, 240))  # BGR
    cx, cy = width // 2, int(height * 0.62)
    r = int(min(width, height) * 0.16)
    cv2.circle(img, (cx, cy), r, (60, 200, 255), -1, cv2.LINE_AA)
    for i in range(5):  # retro scan lines across the sun
        y = cy + int(r * (0.1 + 0.18 * i))
        cv2.line(img, (cx - r, y), (cx + r, y), (30, 120, 240), max(2, r // 18))
    horizon = int(height * 0.78)
    cv2.rectangle(img, (0, horizon), (width, height), (40, 25, 60), -1)
    for i in range(9):  # perspective grid on the ground
        x = int(width * (i - 4) / 4 * 1.6 + width / 2)
        cv2.line(img, (width // 2, horizon), (x, height), (200, 80, 255), 2, cv2.LINE_AA)
    return img


def starfield(width: int, height: int, frame: int = 0) -> np.ndarray:
    img = _gradient(width, height, (25, 10, 5), (60, 30, 15))
    rng = np.random.default_rng(7)
    n = 420
    xs = rng.integers(0, width, n)
    ys = rng.integers(0, height, n)
    sizes = rng.integers(1, 3, n)
    twinkle = 0.65 + 0.35 * np.sin(frame / 9.0 + np.arange(n))
    for x, y, s, tw in zip(xs, ys, sizes, twinkle):
        v = int(255 * float(tw))
        cv2.circle(img, (int(x), int(y)), int(s), (v, v, v), -1, cv2.LINE_AA)
    cv2.circle(img, (int(width * 0.78), int(height * 0.24)),
               int(min(width, height) * 0.07), (230, 235, 240), -1, cv2.LINE_AA)
    return img


def ocean(width: int, height: int, frame: int = 0) -> np.ndarray:
    img = _gradient(width, height, (180, 160, 90), (220, 200, 140))
    sea_top = int(height * 0.42)
    sea = _gradient(width, height - sea_top, (200, 150, 40), (160, 90, 20))
    img[sea_top:] = sea
    for row in range(7):  # moving wave highlights
        y = sea_top + int((height - sea_top) * (row + 1) / 8)
        phase = frame / 14.0 + row * 1.3
        pts = np.array([[x, y + int(3 * math.sin(x / 55.0 + phase))]
                        for x in range(0, width, 16)], dtype=np.int32)
        cv2.polylines(img, [pts], False, (240, 230, 200), 2, cv2.LINE_AA)
    cv2.circle(img, (int(width * 0.2), int(height * 0.18)),
               int(min(width, height) * 0.06), (120, 230, 255), -1, cv2.LINE_AA)
    return img


def neon_grid(width: int, height: int, frame: int = 0) -> np.ndarray:
    img = np.full((height, width, 3), (18, 8, 24), dtype=np.uint8)
    step = max(24, width // 28)
    offset = int(frame * 1.5) % step
    for x in range(-step + offset, width, step):
        cv2.line(img, (x, 0), (x, height), (255, 200, 60), 1, cv2.LINE_AA)
    for y in range(0, height, step):
        cv2.line(img, (0, y), (width, y), (200, 60, 255), 1, cv2.LINE_AA)
    return img


PROCEDURAL = [("sunset", sunset), ("starfield", starfield),
              ("ocean", ocean), ("neon grid", neon_grid)]


class BackgroundBank:
    """Cycles through procedural scenes and any images in a folder."""

    def __init__(self, folder: str | Path | None = None) -> None:
        self.names = [name for name, _ in PROCEDURAL]
        self._funcs = [fn for _, fn in PROCEDURAL]
        self._images: list[np.ndarray] = []
        if folder:
            for path in sorted(Path(folder).glob("*")):
                if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                    img = cv2.imread(str(path))
                    if img is not None:
                        self.names.append(path.stem)
                        self._images.append(img)
        self.index = 0
        self._cache: dict[tuple, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.names)

    @property
    def current_name(self) -> str:
        return self.names[self.index]

    def next(self) -> str:
        self.index = (self.index + 1) % len(self)
        return self.current_name

    def prev(self) -> str:
        self.index = (self.index - 1) % len(self)
        return self.current_name

    def select(self, index: int) -> str:
        """Jump straight to a background; wraps around the bank."""
        self.index = index % len(self)
        return self.current_name

    def render(self, width: int, height: int, frame: int = 0) -> np.ndarray:
        if self.index < len(self._funcs):
            # Procedural scenes animate slowly; refreshing every third
            # frame keeps the effect and roughly triples throughput.
            key = (self.index, width, height, frame // 3)
            if key not in self._cache:
                self._cache = {key: self._funcs[self.index](width, height, frame)}
            return self._cache[key]
        img = self._images[self.index - len(self._funcs)]
        key = (self.index, width, height)
        if key not in self._cache:
            self._cache[key] = cv2.resize(img, (width, height),
                                          interpolation=cv2.INTER_AREA)
        return self._cache[key]
