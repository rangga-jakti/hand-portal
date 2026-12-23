"""Hand gesture classification from MediaPipe landmarks.

Pure NumPy, no MediaPipe import, so every gesture is unit-testable with
synthetic landmark sets. A hand is a 21x2 array of pixel coordinates in
MediaPipe order: 0 wrist, 4 thumb tip, 8 index tip, 12 middle tip,
16 ring tip, 20 pinky tip.

Classification is scale invariant: distances are normalised by the hand
size (wrist to middle-finger base), so gestures work near or far from
the camera. Static shapes return a name; motion gestures (swipe, wave)
are small state machines fed one frame at a time. GestureGate adds the
hold-time and cooldown every action needs so nothing flickers.
"""
from __future__ import annotations

from collections import deque

import numpy as np

WRIST = 0
THUMB_TIP, THUMB_IP, THUMB_MCP = 4, 3, 2
FINGERS = {  # name: (mcp, pip, dip, tip)
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
FINGERTIPS = (4, 8, 12, 16, 20)


def hand_size(hand: np.ndarray) -> float:
    """Wrist to middle-finger base distance; the scale unit."""
    h = np.asarray(hand, dtype=np.float64)
    return float(np.linalg.norm(h[9] - h[WRIST])) or 1.0


def _dist(hand: np.ndarray, a: int, b: int) -> float:
    return float(np.linalg.norm(hand[a] - hand[b]))


def finger_extended(hand: np.ndarray, name: str) -> bool:
    """True when the fingertip reaches well past its middle joint."""
    h = np.asarray(hand, dtype=np.float64)
    mcp, pip, _dip, tip = FINGERS[name]
    reach = np.linalg.norm(h[tip] - h[WRIST])
    joint = np.linalg.norm(h[pip] - h[WRIST])
    base = np.linalg.norm(h[mcp] - h[WRIST])
    return bool(reach > joint * 1.12 and reach > base * 1.25)


def thumb_extended(hand: np.ndarray) -> bool:
    """True when the thumb sticks out away from the palm."""
    h = np.asarray(hand, dtype=np.float64)
    size = hand_size(h)
    # Lateral offset of the thumb tip beyond the index base, signed so
    # it works for either hand: folded across the palm is negative.
    side = 1.0 if h[17][0] >= h[5][0] else -1.0
    lateral = side * (h[5][0] - h[THUMB_TIP][0]) / size
    return lateral > 0.18 and _dist(h, THUMB_TIP, 17) > 0.55 * size


def extended_fingers(hand: np.ndarray) -> tuple[str, ...]:
    return tuple(name for name in FINGERS if finger_extended(hand, name))


def finger_count(hand: np.ndarray) -> int:
    """Extended fingers among index..pinky (thumb excluded)."""
    return len(extended_fingers(hand))


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    cos = float(np.clip(np.dot(a, b) / denom, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos)))


def classify_hand(hand: np.ndarray) -> str | None:
    """Name the static shape of one hand, or None if it matches nothing.

    Names: peace, ok, pinch, open_palm, fist, thumbs_up, finger_gun,
    count_1..count_4. Distinctness is deliberate:
    - peace spreads index and middle wide; count_2 keeps them together.
    - open_palm sticks the thumb out; count_4 folds the thumb in.
    - ok pinches thumb to index with three fingers up; pinch folds them.
    - finger_gun extends thumb and index; count_1 folds the thumb.
    - thumbs_up points the thumb up; fist lays it across the fingers.
    """
    h = np.asarray(hand, dtype=np.float64)
    if h.shape != (21, 2):
        return None
    size = hand_size(h)
    ext = set(extended_fingers(h))
    thumb_out = thumb_extended(h)
    pinch_gap = _dist(h, THUMB_TIP, 8) / size

    if pinch_gap < 0.30:
        if {"middle", "ring", "pinky"} <= ext:
            return "ok"
        if len(ext) <= 1:
            return "pinch"
        return None
    if not ext:
        # Thumb up and clear of the fingers, or laid across them.
        thumb_high = h[THUMB_TIP][1] < h[5][1] - 0.12 * size
        if thumb_out and thumb_high:
            return "thumbs_up"
        return "fist"
    if ext == {"index", "middle"}:
        spread = _angle_deg(h[8] - h[5], h[12] - h[9])
        return "peace" if spread > 24.0 else "count_2"
    if ext == {"index"}:
        return "finger_gun" if thumb_out else "count_1"
    if len(ext) == 4:
        return "open_palm" if thumb_out else "count_4"
    if len(ext) == 3 and "pinky" not in ext:
        return "count_3"
    return None


def classify_two_hands(left: np.ndarray, right: np.ndarray) -> str | None:
    """Name a two-hand shape: heart, triangle, or frame.

    Heart and triangle both touch thumb tips and index tips together.
    They split on the index fingers: a heart curls them down toward the
    thumbs, a triangle keeps them straight up to the apex.
    """
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    size = (hand_size(a) + hand_size(b)) / 2.0
    wrist_gap = float(np.linalg.norm(a[WRIST] - b[WRIST])) / size
    if wrist_gap < 1.1:
        return None  # hands overlapping, not a deliberate shape
    thumb_gap = float(np.linalg.norm(a[THUMB_TIP] - b[THUMB_TIP])) / size
    index_gap = float(np.linalg.norm(a[8] - b[8])) / size
    if thumb_gap < 0.55 and index_gap < 0.55:
        # Index tips above thumb tips in both shapes; curl decides.
        curled = (a[8][1] > a[6][1] - 0.1 * size
                  and b[8][1] > b[6][1] - 0.1 * size)
        straight = (finger_extended(a, "index")
                    and finger_extended(b, "index"))
        if straight and not curled:
            return "triangle"
        return "heart"
    # Frame: each hand spreads thumb away from index, hands apart.
    spread_a = _dist(a, THUMB_TIP, 8) / size
    spread_b = _dist(b, THUMB_TIP, 8) / size
    if spread_a > 0.8 and spread_b > 0.8:
        return "frame"
    return None


def frame_corners(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Portal corners in loop order: left thumb, left index, right
    index, right thumb. Hands are ordered by wrist x by the caller."""
    return np.array([left[THUMB_TIP], left[8], right[8], right[THUMB_TIP]],
                    dtype=np.float64)


def hand_distance(left: np.ndarray, right: np.ndarray) -> float:
    """Wrist distance normalised by hand size; drives portal zoom."""
    size = (hand_size(left) + hand_size(right)) / 2.0
    return float(np.linalg.norm(np.asarray(left)[WRIST]
                                 - np.asarray(right)[WRIST])) / size


class GestureGate:
    """Hold-time plus cooldown for one named gesture.

    update(True) while the shape is present; fires once after hold
    frames, then stays quiet for cooldown frames even if held.
    """

    def __init__(self, hold_frames: int = 8, cooldown_frames: int = 45):
        self.hold_frames = hold_frames
        self.cooldown_frames = cooldown_frames
        self._held = 0
        self._cooldown = 0

    def update(self, present: bool) -> bool:
        if self._cooldown > 0:
            self._cooldown -= 1
            self._held = 0
            return False
        if not present:
            self._held = 0
            return False
        self._held += 1
        if self._held >= self.hold_frames:
            self._held = 0
            self._cooldown = self.cooldown_frames
            return True
        return False

    @property
    def progress(self) -> float:
        return min(1.0, self._held / max(1, self.hold_frames))


class SwipeDetector:
    """Fast horizontal open-hand movement: swipe_left / swipe_right.

    Fed the hand centroid x (pixels) each frame, or None. Fires when
    the hand covers min_travel pixels inside the window mostly in one
    direction, then cools down so one swipe cannot fire twice.
    """

    def __init__(self, window: int = 12, min_travel: float = 170.0,
                 cooldown_frames: int = 40):
        self.window = window
        self.min_travel = min_travel
        self.cooldown_frames = cooldown_frames
        self._xs: deque[float] = deque(maxlen=window)
        self._cooldown = 0

    def update(self, x: float | None) -> str | None:
        if self._cooldown > 0:
            self._cooldown -= 1
            self._xs.clear()
            return None
        if x is None:
            self._xs.clear()
            return None
        self._xs.append(float(x))
        if len(self._xs) < self.window:
            return None
        travel = self._xs[-1] - self._xs[0]
        steps = np.diff(np.array(self._xs))
        same = float(np.mean(np.sign(steps) == np.sign(travel))) \
            if travel else 0.0
        if abs(travel) >= self.min_travel and same >= 0.75:
            self._xs.clear()
            self._cooldown = self.cooldown_frames
            return "swipe_right" if travel > 0 else "swipe_left"
        return None


class WaveDetector:
    """Open hand oscillating side to side: fires once per wave bout.

    Counts direction changes with enough amplitude inside a window;
    three reversals means a wave, not a swipe or jitter.
    """

    def __init__(self, window: int = 45, min_amplitude: float = 55.0,
                 cooldown_frames: int = 60):
        self.window = window
        self.min_amplitude = min_amplitude
        self.cooldown_frames = cooldown_frames
        self._xs: deque[float] = deque(maxlen=window)
        self._cooldown = 0

    def update(self, x: float | None) -> bool:
        if self._cooldown > 0:
            self._cooldown -= 1
            self._xs.clear()
            return False
        if x is None:
            self._xs.clear()
            return False
        self._xs.append(float(x))
        if len(self._xs) < self.window:
            return False
        xs = np.array(self._xs)
        if xs.max() - xs.min() < 2 * self.min_amplitude:
            return False
        # Smooth, then count sign changes of the velocity.
        kernel = np.ones(5) / 5.0
        smooth = np.convolve(xs, kernel, mode="same")[2:-2]
        vel = np.diff(smooth)
        signs = np.sign(vel[np.abs(vel) > 1.5])
        if len(signs) < 4:
            return False
        reversals = int(np.sum(np.diff(signs) != 0))
        if reversals >= 3:
            self._xs.clear()
            self._cooldown = self.cooldown_frames
            return True
        return False
