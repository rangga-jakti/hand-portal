"""Synthetic hand landmarks for tests and the labelled demo.

Builds a plausible 21-point hand in pixel coordinates from a pose
description, so gesture classification can be tested without a webcam
and the demo can drive the real pipeline with simulated hands.
"""
from __future__ import annotations

import numpy as np

# Finger base x offsets relative to the wrist, and lengths.
_BASE_X = {"index": -34, "middle": -12, "ring": 10, "pinky": 30}
_BASE_Y = {"index": -92, "middle": -100, "ring": -94, "pinky": -80}
_LENGTH = {"index": 78, "middle": 88, "ring": 80, "pinky": 58}
_ORDER = ("index", "middle", "ring", "pinky")
_MCP_INDEX = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}


def make_hand(center=(320.0, 360.0), extended=("index", "middle", "ring",
                                               "pinky"),
              thumb: str = "out", spread: float = 0.0,
              scale: float = 1.0, mirror: bool = False) -> np.ndarray:
    """One synthetic hand, fingers pointing up.

    extended: which of index/middle/ring/pinky are straight.
    thumb: "out" (stuck out sideways), "in" (folded across the palm),
    "up" (pointing up, thumbs-up), "pinch" (tip touching index tip).
    spread: extra sideways tilt per finger, degrees-ish; wide spread on
    index and middle makes a peace sign.
    """
    cx, cy = center
    hand = np.zeros((21, 2), dtype=np.float64)
    hand[0] = (cx, cy + 72 * scale)  # wrist below the palm centre
    sign = -1.0 if mirror else 1.0

    def place(x: float, y: float) -> np.ndarray:
        return np.array([cx + sign * x * scale, cy + y * scale])

    for name in _ORDER:
        mcp = _MCP_INDEX[name]
        bx, by = _BASE_X[name], _BASE_Y[name]
        tilt = spread * {"index": -1.0, "middle": 0.65, "ring": 0.8, "pinky": 1.0}[name]
        hand[mcp] = place(bx, by)
        if name in extended:
            length = _LENGTH[name]
            hand[mcp + 1] = place(bx + tilt * 0.4, by - length * 0.45)
            hand[mcp + 2] = place(bx + tilt * 0.75, by - length * 0.75)
            hand[mcp + 3] = place(bx + tilt, by - length)
        else:
            # Folded: joints rise a little, tip curls back down.
            hand[mcp + 1] = place(bx, by - 34)
            hand[mcp + 2] = place(bx + 4, by - 30)
            hand[mcp + 3] = place(bx + 8, by - 8)

    # Thumb chain: 1 CMC, 2 MCP, 3 IP, 4 tip.
    hand[1] = place(-38, 28)
    if thumb == "out":
        hand[2] = place(-62, -6)
        hand[3] = place(-82, -38)
        hand[4] = place(-98, -66)
    elif thumb == "up":
        hand[2] = place(-66, -30)
        hand[3] = place(-74, -80)
        hand[4] = place(-78, -126)
    elif thumb == "pinch":
        hand[2] = place(-58, -28)
        hand[3] = place(-52, -70)
        hand[4] = hand[8] + np.array([sign * 6 * scale, 10 * scale])
    else:  # folded across the palm
        hand[2] = place(-44, -18)
        hand[3] = place(-16, -30)
        hand[4] = place(16, -22)
    return hand


def make_heart(center=(640.0, 330.0), scale: float = 1.0):
    """Two hands, thumb tips and index tips touching, index curled."""
    cx, cy = center
    left = make_hand((cx - 150 * scale, cy + 60 * scale),
                     extended=("middle", "ring", "pinky"), thumb="out",
                     scale=scale)
    right = make_hand((cx + 150 * scale, cy + 60 * scale),
                      extended=("middle", "ring", "pinky"), thumb="out",
                      scale=scale, mirror=True)
    # Index tips meet at the top centre, curled down toward the thumbs.
    left[5] = (cx - 95 * scale, cy - 70 * scale)
    left[6] = (cx - 55 * scale, cy - 118 * scale)
    left[7] = (cx - 24 * scale, cy - 122 * scale)
    left[8] = (cx - 4 * scale, cy - 104 * scale)
    right[5] = (cx + 95 * scale, cy - 70 * scale)
    right[6] = (cx + 55 * scale, cy - 118 * scale)
    right[7] = (cx + 24 * scale, cy - 122 * scale)
    right[8] = (cx + 4 * scale, cy - 104 * scale)
    # Thumb tips meet below.
    left[4] = (cx - 4 * scale, cy + 28 * scale)
    left[3] = (cx - 52 * scale, cy + 44 * scale)
    right[4] = (cx + 4 * scale, cy + 28 * scale)
    right[3] = (cx + 52 * scale, cy + 44 * scale)
    return left, right


def make_triangle(center=(640.0, 330.0), scale: float = 1.0):
    """Two hands, straight index fingers to one apex, thumbs as base."""
    cx, cy = center
    left = make_hand((cx - 170 * scale, cy + 90 * scale),
                     extended=("index",), thumb="out", scale=scale)
    right = make_hand((cx + 170 * scale, cy + 90 * scale),
                      extended=("index",), thumb="out", scale=scale,
                      mirror=True)
    left[5] = (cx - 120 * scale, cy - 10 * scale)
    left[6] = (cx - 80 * scale, cy - 70 * scale)
    left[7] = (cx - 40 * scale, cy - 120 * scale)
    left[8] = (cx - 4 * scale, cy - 158 * scale)
    right[5] = (cx + 120 * scale, cy - 10 * scale)
    right[6] = (cx + 80 * scale, cy - 70 * scale)
    right[7] = (cx + 40 * scale, cy - 120 * scale)
    right[8] = (cx + 4 * scale, cy - 158 * scale)
    left[4] = (cx - 4 * scale, cy + 60 * scale)
    left[3] = (cx - 70 * scale, cy + 62 * scale)
    right[4] = (cx + 4 * scale, cy + 60 * scale)
    right[3] = (cx + 70 * scale, cy + 62 * scale)
    return left, right


def make_frame(center=(640.0, 360.0), half_w: float = 290.0,
               half_h: float = 180.0, scale: float = 1.0):
    """Two hands framing a rectangle with thumb and index fingertips."""
    cx, cy = center
    left = make_hand((cx - half_w - 60 * scale, cy + 40 * scale),
                     extended=("index",), thumb="out", scale=scale)
    right = make_hand((cx + half_w + 60 * scale, cy + 40 * scale),
                      extended=("index",), thumb="out", scale=scale,
                      mirror=True)
    left[8] = (cx - half_w, cy - half_h)
    left[4] = (cx - half_w, cy + half_h)
    right[8] = (cx + half_w, cy - half_h)
    right[4] = (cx + half_w, cy + half_h)
    return left, right
