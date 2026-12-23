"""Build the labelled simulated showcase demo.

The build cloud has no webcam, so simulated landmark hands drive the
exact production pipeline: gesture classification, portal state,
compositing, borders, particles, and ripple. Every frame is labelled
SIMULATED DEMO. Output is H.264 so it plays in a browser.
"""
from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from hand_portal.app import PortalState, handle_gestures, portal_points
from hand_portal.backgrounds import BackgroundBank
from hand_portal.geometry import PointSmoother
from hand_portal.gestures import SwipeDetector, WaveDetector
from hand_portal.portal import (Particles, composite_polygon,
                                draw_fingertips, ripple_background)
from hand_portal.synthetic import make_frame, make_hand, make_heart, \
    make_triangle

W, H, FPS = 1280, 720, 30
CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7),
               (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13),
               (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
               (18, 19), (19, 20), (0, 17)]


def room_frame() -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    for y in range(H):
        img[y, :] = (70 + y // 14, 62 + y // 16, 58 + y // 18)
    cv2.rectangle(img, (0, int(H * 0.8)), (W, H), (52, 48, 46), -1)
    cv2.rectangle(img, (90, 90), (330, 330), (95, 110, 125), -1)
    cv2.rectangle(img, (90, 90), (330, 330), (40, 40, 44), 6)
    cv2.circle(img, (1120, 130), 46, (90, 200, 240), -1, cv2.LINE_AA)
    cv2.putText(img, "my room", (1040, 220), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (210, 210, 210), 2, cv2.LINE_AA)
    return img


def draw_skeleton(frame: np.ndarray, hand: np.ndarray) -> None:
    skin = (120, 170, 220)
    for a, b in CONNECTIONS:
        cv2.line(frame, tuple(hand[a].astype(int)),
                 tuple(hand[b].astype(int)), skin, 13, cv2.LINE_AA)
    cv2.ellipse(frame, tuple(hand[9].astype(int)), (52, 66), 0, 0, 360,
                skin, -1, cv2.LINE_AA)
    for a, b in CONNECTIONS:
        cv2.line(frame, tuple(hand[a].astype(int)),
                 tuple(hand[b].astype(int)), (90, 130, 180), 4, cv2.LINE_AA)


def caption(frame: np.ndarray, text: str) -> np.ndarray:
    out = frame.copy()
    cv2.rectangle(out, (0, H - 54), (W, H), (12, 12, 18), -1)
    cv2.putText(out, text, (18, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.72,
                (240, 240, 240), 2, cv2.LINE_AA)
    return out


def scene_hands(name: str, t: float) -> list[np.ndarray]:
    """Simulated hands for one demo scene at local time t seconds."""
    if name == "frame":
        half_w = 230 + 110 * math.sin(t * 1.4)
        return list(make_frame(half_w=half_w,
                               half_h=175 + 35 * math.cos(t * 1.1)))
    if name == "heart":
        return list(make_heart(scale=1.25 + 0.06 * math.sin(t * 3)))
    if name == "triangle":
        return list(make_triangle(scale=1.2))
    if name == "ok":
        cx = 640 + 300 * math.sin(t * 0.9)
        cy = 380 + 90 * math.cos(t * 1.3)
        return [make_hand(center=(cx, cy),
                          extended=("middle", "ring", "pinky"),
                          thumb="pinch", scale=1.15)]
    if name == "peace":
        return [make_hand(center=(1080, 430), extended=("index", "middle"),
                          thumb="in", spread=42)]
    if name == "count":
        n = 1 + int(t // 0.75) % 4
        extended = ("index", "middle", "ring", "pinky")[:n]
        return [make_hand(center=(1080, 430), extended=extended, thumb="in")]
    if name == "swipe":
        x = 260 + (t / 2.4) * 760
        return [make_hand(center=(x, 400))]
    if name == "wave":
        x = 640 + 190 * math.sin(t * 5.2)
        return [make_hand(center=(x, 400))]
    if name == "gun":
        return [make_hand(center=(430, 430), extended=("index",),
                          thumb="out", scale=1.2)]
    if name == "palm_fist":
        if t < 1.4:
            return [make_hand(center=(640, 400), scale=1.25)]
        return [make_hand(center=(640, 400), extended=(), thumb="in",
                          scale=1.25)]
    return []


SCENES = [
    ("frame", 3.0, "Two-hand frame, hands apart zoom the portal"),
    ("heart", 2.6, "Heart hands: heart portal"),
    ("triangle", 2.6, "Triangle hands: triangle portal"),
    ("ok", 3.0, "OK sign: round portal follows the hand"),
    ("peace", 4.0, "Peace sign cycles the border: glow, neon, lightning, fire, rainbow"),
    ("count", 3.0, "Finger count 1 to 4 picks the background"),
    ("swipe", 2.4, "Swipe the open hand: next background"),
    ("wave", 2.6, "Wave: ripple inside the portal"),
    ("gun", 2.4, "Finger gun: particle burst"),
    ("palm_fist", 2.8, "Open palm fills the frame, fist closes the portal"),
]


def build(out_path: Path, screenshot: Path) -> dict:
    bank = BackgroundBank()
    state = PortalState()
    state.guide = False
    swipe, wave = SwipeDetector(), WaveDetector()
    particles = Particles()
    smoother = PointSmoother(alpha=0.5)
    room = room_frame()
    total = int(sum(d for _n, d, _c in SCENES) * FPS)
    cmd = ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
           "-preset", "medium", "-movflags", "+faststart", str(out_path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    frame_no = 0
    shot = None
    start = time.monotonic()
    try:
        for name, seconds, label in SCENES:
            # Fresh gates per scene so hold-times replay honestly.
            state.gates.clear()
            if name in ("peace", "count", "swipe"):
                state.mode, state.closed = "frame", False
            if name == "wave":
                state.mode, state.closed = "full", False
            if name == "gun":
                state.mode, state.closed = "frame", False
            for i in range(int(seconds * FPS)):
                t = i / FPS
                hands = scene_hands(name, t)
                if name == "peace" and i > 0 and i % 24 == 0:
                    state.gates.clear()  # let peace fire again per border
                if name == "count" and i > 0 and i % 22 == 0:
                    state.gates.clear()
                if name == "gun" and i > 0 and i % 30 == 0:
                    state.gates.clear()
                handle_gestures(hands, bank, state, swipe, wave, particles,
                                frame_no)
                if name in ("peace", "count", "swipe", "gun"):
                    # Keep a framed portal behind the one-hand gesture.
                    frame_hands = list(make_frame(half_w=300, half_h=190))
                    points, glow = portal_points(frame_hands, state, W, H,
                                                 smoother)
                else:
                    points, glow = portal_points(hands, state, W, H,
                                                 smoother)
                frame = room.copy()
                if points is not None:
                    bg = bank.render(W, H, frame_no)
                    if frame_no <= state.ripple_until:
                        bg = ripple_background(bg, frame_no, strength=11.0)
                    frame = composite_polygon(
                        frame, bg, points, border=state.border,
                        frame_index=frame_no, glow_strength=0.85 * glow)
                for hand in hands:
                    draw_skeleton(frame, hand)
                tips = [hand[k] for hand in hands for k in (4, 8, 12, 16, 20)]
                if tips:
                    frame = draw_fingertips(frame, np.array(tips))
                frame = particles.step(frame)
                frame = caption(
                    frame, f"SIMULATED DEMO - {label} - {bank.current_name}")
                if name == "heart" and shot is None and t > 1.2:
                    shot = frame.copy()
                proc.stdin.write(frame.tobytes())
                frame_no += 1
    finally:
        proc.stdin.close()
        proc.wait()
    if shot is not None:
        screenshot.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(screenshot), shot,
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
    return {"mode": "simulated gestures", "frames": frame_no,
            "seconds": round(frame_no / FPS, 1),
            "render_fps": round(frame_no / (time.monotonic() - start), 1),
            "scenes": [name for name, _d, _c in SCENES]}


def main() -> None:
    out = Path("demo/hand-portal-showcase-h264.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    stats = build(out, Path("docs/screenshot.jpg"))
    Path("demo/demo-stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
