"""MediaPipe hand tracking: full landmarks for both hands."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

THUMB_TIP = 4
INDEX_TIP = 8
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
             "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")


def enhance_for_detection(frame_bgr: np.ndarray) -> np.ndarray:
    """Brighten a dark frame for the detector only, never for display.

    Dim rooms are the common reason hands read as zero. When the mean
    brightness is low, lift contrast and brightness on a copy so
    MediaPipe gets a fighting chance; bright frames pass through.
    """
    import cv2

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    if float(gray.mean()) >= 80.0:
        return frame_bgr
    return cv2.convertScaleAbs(frame_bgr, alpha=1.45, beta=28)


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
            # Presence and tracking run a little looser than detection
            # so a found hand is not dropped on one weak frame.
            min_hand_presence_confidence=max(0.25, min_confidence - 0.1),
            min_tracking_confidence=max(0.25, min_confidence - 0.1),
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._start = time.monotonic()
        self._last_ts = -1

    def process_hands(self, frame_bgr: np.ndarray) -> list[np.ndarray]:
        """All hands as 21x2 pixel landmark arrays, ordered by wrist x
        so left and right stay stable frame to frame."""
        import cv2

        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(enhance_for_detection(frame_bgr),
                           cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts = int((time.monotonic() - self._start) * 1000)
        ts = max(ts, self._last_ts + 1)
        self._last_ts = ts
        result = self._landmarker.detect_for_video(image, ts)
        hands = sorted(result.hand_landmarks or [], key=lambda h: h[0].x)
        return [np.array([[lm.x * width, lm.y * height] for lm in hand],
                         dtype=np.float64) for hand in hands[:2]]

    def process(self, frame_bgr: np.ndarray):
        """Return (corners Nx2 float array or None, hands_found int)."""
        hands = self.process_hands(frame_bgr)
        if len(hands) < 2:
            return None, len(hands)
        corners = [hands[0][THUMB_TIP], hands[0][INDEX_TIP],
                   hands[1][INDEX_TIP], hands[1][THUMB_TIP]]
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
