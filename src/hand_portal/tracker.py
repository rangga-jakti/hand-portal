"""MediaPipe hand tracking: thumb and index fingertips of both hands."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

THUMB_TIP = 4
INDEX_TIP = 8
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
             "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")


def ensure_model(path: str | Path) -> Path:
    """Download the hand landmarker model once if it is missing."""
    path = Path(path)
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    import urllib.request
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(MODEL_URL, path)
    return path


class HandTracker:
    """Wraps MediaPipe HandLandmarker in video mode.

    process() returns the four portal corners in a stable order
    (left thumb, left index, right index, right thumb) or None when
    fewer than two hands are visible.
    """

    def __init__(self, model_path: str | Path = "models/hand_landmarker.task",
                 min_confidence: float = 0.5) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=str(ensure_model(model_path))),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._start = time.monotonic()
        self._last_ts = -1

    def process(self, frame_bgr: np.ndarray):
        """Return (corners Nx2 float array or None, hands_found int)."""
        import cv2

        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts = int((time.monotonic() - self._start) * 1000)
        ts = max(ts, self._last_ts + 1)
        self._last_ts = ts
        result = self._landmarker.detect_for_video(image, ts)
        hands = result.hand_landmarks or []
        if len(hands) < 2:
            return None, len(hands)
        # Order hands by wrist x so left/right stay stable frame to frame.
        hands = sorted(hands, key=lambda h: h[0].x)
        corners = []
        for hand in hands[:2]:
            for idx in (THUMB_TIP, INDEX_TIP):
                lm = hand[idx]
                corners.append([lm.x * width, lm.y * height])
        # left thumb, left index, right thumb, right index -> reorder to
        # a loop: left thumb, left index, right index, right thumb.
        corners = [corners[0], corners[1], corners[3], corners[2]]
        return np.array(corners, dtype=np.float64), len(hands)

    def close(self) -> None:
        self._landmarker.close()


def pinch_distance(corners: np.ndarray) -> float:
    """Smallest thumb-to-index distance across both hands, in pixels."""
    c = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    left = np.linalg.norm(c[0] - c[1])
    right = np.linalg.norm(c[2] - c[3])
    return float(min(left, right))


class PinchGesture:
    """Fires once when a pinch is held briefly, then cools down.

    Pinching thumb to index on either hand cycles the background, so the
    portal can be controlled without touching the keyboard.
    """

    def __init__(self, threshold_px: float = 42.0, hold_frames: int = 6,
                 cooldown_frames: int = 45) -> None:
        self.threshold_px = threshold_px
        self.hold_frames = hold_frames
        self.cooldown_frames = cooldown_frames
        self._held = 0
        self._cooldown = 0

    def update(self, corners: np.ndarray | None) -> bool:
        if self._cooldown > 0:
            self._cooldown -= 1
            self._held = 0
            return False
        if corners is None or pinch_distance(corners) > self.threshold_px:
            self._held = 0
            return False
        self._held += 1
        if self._held >= self.hold_frames:
            self._held = 0
            self._cooldown = self.cooldown_frames
            return True
        return False
