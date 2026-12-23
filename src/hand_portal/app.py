"""Live hand portal: webcam or video file in, portal effect out.

Thirteen hand gestures drive the portal (see README for the table):
two-hand frame, hands apart zoom, swipe, finger count, peace, OK,
heart, triangle, open palm, fist, thumbs up, finger gun, and wave.
Every gesture has a keyboard fallback, listed in GUIDE_LINES.
"""
from __future__ import annotations

import argparse
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .backgrounds import BackgroundBank
from .config import load_config
from .geometry import PointSmoother
from .gestures import (GestureGate, SwipeDetector, WaveDetector,
                       classify_hand, classify_two_hands, frame_corners,
                       hand_distance, hand_size)
from .portal import (BORDER_EFFECTS, Particles, circle_points,
                     composite_polygon, draw_fingertips, draw_trails,
                     full_frame_points, heart_points, ripple_background,
                     triangle_points)
from .tracker import HandTracker

GUIDE_LINES = [
    "frame 2 hands: portal      hands apart/together: zoom + glow",
    "swipe open hand: bg prev/next   fingers 1-4: pick background",
    "peace: border effect        OK sign: round portal follows hand",
    "heart hands: heart portal   triangle hands: triangle portal",
    "open palm: full frame       fist held: close portal",
    "thumbs up: snapshot         finger gun: particle burst",
    "wave: ripple                pinch: next background",
    "keys: space/b bg, 1-4 pick, e border, c circle, h heart,",
    "      t triangle, f full, x close, p burst, w ripple,",
    "      g guide, r record, s snapshot, q quit",
]


class FpsMeter:
    def __init__(self, window: int = 30) -> None:
        self._times: deque[float] = deque(maxlen=window)

    def tick(self) -> float:
        now = time.monotonic()
        self._times.append(now)
        if len(self._times) < 2:
            return 0.0
        span = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / span if span > 0 else 0.0


@dataclass
class PortalState:
    mode: str = "frame"          # frame, circle, heart, triangle, full
    border_index: int = 0
    closed: bool = False
    guide: bool = False
    ripple_until: int = -1
    last_gesture: str = ""
    last_gesture_frame: int = -999
    circle_center: np.ndarray | None = None
    circle_radius: float = 220.0
    shape_center: np.ndarray | None = None
    shape_size: float = 460.0
    gates: dict = field(default_factory=dict)
    last_centroid: np.ndarray | None = None

    @property
    def border(self) -> str:
        return BORDER_EFFECTS[self.border_index % len(BORDER_EFFECTS)]

    def gate(self, name: str, hold: int = 8, cooldown: int = 45):
        if name not in self.gates:
            self.gates[name] = GestureGate(hold, cooldown)
        return self.gates[name]

    def note(self, gesture: str, frame_no: int) -> None:
        self.last_gesture = gesture
        self.last_gesture_frame = frame_no


def handle_gestures(hands: list[np.ndarray], bank: BackgroundBank,
                    state: PortalState, swipe: SwipeDetector,
                    wave: WaveDetector, particles: Particles,
                    frame_no: int) -> bool:
    """Run gesture logic for one frame. Returns True to take a snapshot."""
    snapshot = False
    two = classify_two_hands(hands[0], hands[1]) if len(hands) >= 2 else None
    shapes = [classify_hand(h) for h in hands]

    if two in ("heart", "triangle"):
        if state.gate(two, hold=10).update(True):
            state.mode = two
            state.closed = False
            state.note(two, frame_no)
        a, b = hands[0], hands[1]
        state.shape_center = (a[8] + b[8] + a[4] + b[4]) / 4.0
        state.shape_size = float(np.linalg.norm(a[0] - b[0])) * 1.35
    else:
        state.gate("heart").update(False)
        state.gate("triangle").update(False)
        if two == "frame":
            if state.mode in ("heart", "triangle"):
                state.mode = "frame"
            state.closed = False

    pinch = two is None and "pinch" in shapes
    if state.gate("pinch", hold=6).update(pinch):
        bank.next()
        state.note("pinch: next background", frame_no)

    if len(hands) == 1:
        hand, shape = hands[0], shapes[0]
        centroid_x = float(hand[:, 0].mean())
        open_palm = shape == "open_palm"
        moved = swipe.update(centroid_x if open_palm else None)
        if moved == "swipe_right":
            bank.next()
            state.note("swipe right: next background", frame_no)
        elif moved == "swipe_left":
            bank.prev()
            state.note("swipe left: previous background", frame_no)
        if wave.update(centroid_x if open_palm else None):
            state.ripple_until = frame_no + 50
            state.note("wave: ripple", frame_no)

        def fired(name: str, hold: int = 8) -> bool:
            return state.gate(name, hold=hold).update(shape == name)

        if fired("peace"):
            state.border_index += 1
            state.note(f"peace: border {state.border}", frame_no)
        if shape == "ok":
            state.circle_center = (hand[4] + hand[8]) / 2.0
            state.circle_radius = hand_size(hand) * 1.55
            if state.gate("ok", hold=8).update(True):
                state.mode = "circle"
                state.closed = False
                state.note("OK: round portal", frame_no)
        else:
            state.gate("ok").update(False)
        for n in (1, 2, 3, 4):
            if state.gate(f"count_{n}").update(shape == f"count_{n}"):
                bank.select(n - 1)
                state.note(f"{n} fingers: {bank.current_name}", frame_no)
        centroid = hand.mean(axis=0)
        still = state.last_centroid is None or float(
            np.linalg.norm(centroid - state.last_centroid)) < 7.0
        state.last_centroid = centroid
        if state.gate("open_palm", hold=25).update(
                shape == "open_palm" and still):
            state.mode = "full"
            state.closed = False
            state.note("open palm: full frame", frame_no)
        if fired("fist", hold=12):
            state.closed = True
            state.note("fist: portal closed", frame_no)
        if fired("thumbs_up", hold=10):
            snapshot = True
            state.note("thumbs up: snapshot", frame_no)
        if fired("finger_gun", hold=6):
            particles.burst(hand[8], seed=frame_no)
            state.note("finger gun: burst", frame_no)
    else:
        swipe.update(None)
        wave.update(None)
    return snapshot


def portal_points(hands: list[np.ndarray], state: PortalState,
                  width: int, height: int,
                  smoother: PointSmoother) -> tuple[np.ndarray | None, float]:
    """Polygon for the current mode plus glow strength, or (None, 0)."""
    if state.closed:
        smoother.reset()
        return None, 0.0
    if state.mode == "full":
        return full_frame_points(width, height), 0.9
    if state.mode == "circle" and state.circle_center is not None:
        if len(hands) == 1:
            state.circle_center = (hands[0][4] + hands[0][8]) / 2.0
        return circle_points(state.circle_center, state.circle_radius), 0.95
    if state.mode == "heart" and state.shape_center is not None:
        return heart_points(state.shape_center, state.shape_size), 0.95
    if state.mode == "triangle":
        if len(hands) >= 2:
            a, b = hands[0], hands[1]
            apex = (a[8] + b[8]) / 2.0
            return triangle_points(apex, a[0], b[0]), 0.95
        if state.shape_center is not None:
            c, s = state.shape_center, state.shape_size
            return triangle_points(c + [0, -s * 0.55], c + [-s * 0.5, s * 0.4],
                                   c + [s * 0.5, s * 0.4]), 0.95
        return None, 0.0
    if len(hands) < 2:
        smoother.reset()
        return None, 0.0
    corners = smoother.update(frame_corners(hands[0], hands[1]))
    spread = hand_distance(hands[0], hands[1])
    zoom = float(np.clip(0.90 + (spread - 1.4) * 0.07, 0.88, 1.10))
    centroid = corners.mean(axis=0)
    points = centroid + (corners - centroid) * zoom
    glow = float(np.clip(0.45 + (spread - 1.2) * 0.35, 0.4, 1.25))
    return points, glow


def _shadow_text(out: np.ndarray, text: str, pos: tuple[int, int],
                 scale: float, color: tuple[int, int, int]) -> None:
    """Small text with a dark outline, readable without a panel."""
    cv2.putText(out, text, (pos[0] + 1, pos[1] + 1),
                cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(out, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1,
                cv2.LINE_AA)


def overlay(frame: np.ndarray, fps: float, background: str, hands: int,
            recording: bool, state: PortalState, frame_no: int
            ) -> np.ndarray:
    """Clean by default: one tiny status line, no panels.

    The gesture guide only appears after pressing g, and then as a
    compact translucent sheet instead of a solid black block.
    """
    out = frame.copy()
    gesture = state.last_gesture if frame_no - state.last_gesture_frame < 90 \
        else ""
    status = f"{fps:.0f} fps  {background}  hands {hands}"
    if recording:
        status += "  REC"
    if gesture:
        status += f"  {gesture}"
    _shadow_text(out, status, (10, 20), 0.45, (235, 235, 235))
    if state.guide:
        scale, line_h, pad = 0.40, 18, 10
        width = max(cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale,
                                    2)[0][0] for line in GUIDE_LINES)
        box_w = min(frame.shape[1], width + 2 * pad + 60)
        box_h = line_h * len(GUIDE_LINES) + 2 * pad
        top = frame.shape[0] - box_h
        sheet = out[top:, :box_w]
        dark = np.full_like(sheet, (12, 12, 18))
        out[top:, :box_w] = cv2.addWeighted(sheet, 0.45, dark, 0.55, 0)
        for i, line in enumerate(GUIDE_LINES):
            cv2.putText(out, line, (pad, top + pad + 13 + i * line_h),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, (225, 232, 240), 1,
                        cv2.LINE_AA)
    return out


def run(source: str | int, config_path: str = "config.toml",
        output: str | None = None, max_frames: int | None = None,
        show: bool = True) -> dict:
    cfg = load_config(config_path)
    cap = cv2.VideoCapture(source)
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
    if not cap.isOpened():
        raise RuntimeError(f"could not open source: {source!r}")

    tracker = HandTracker(min_confidence=cfg.min_confidence)
    bank = BackgroundBank(cfg.backgrounds_folder)
    smoother = PointSmoother(alpha=cfg.smoothing_alpha)
    state = PortalState()
    swipe, wave = SwipeDetector(), WaveDetector()
    particles = Particles()
    trails: list[deque] = [deque(maxlen=14) for _ in range(10)]
    meter = FpsMeter()
    writer = None
    recording = False
    stats = {"frames": 0, "portal_frames": 0, "fps_samples": []}

    def save_snapshot(frame: np.ndarray) -> None:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        cv2.imwrite(f"portal-snapshot-{stamp}.png", frame)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if cfg.mirror and isinstance(source, int):
                frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            frame_no = stats["frames"]
            hands = tracker.process_hands(frame)
            if handle_gestures(hands, bank, state, swipe, wave, particles,
                               frame_no):
                save_snapshot(frame)
            points, glow = portal_points(hands, state, width, height,
                                         smoother)
            if points is not None:
                bg = bank.render(width, height, frame_no)
                if frame_no <= state.ripple_until:
                    bg = ripple_background(
                        bg, frame_no,
                        strength=11.0 * max(0.0, (state.ripple_until
                                                  - frame_no) / 50.0))
                frame = composite_polygon(
                    frame, bg, points, feather=cfg.feather_px,
                    border=state.border, frame_index=frame_no,
                    glow_strength=cfg.glow_strength * glow)
                stats["portal_frames"] += 1
            tips = [hand[i] for hand in hands for i in (4, 8, 12, 16, 20)]
            for trail, tip in zip(trails, tips):
                trail.append(tip)
            for trail in trails[len(tips):]:
                trail.clear()
            frame = draw_trails(frame, trails)
            if tips:
                frame = draw_fingertips(frame, np.array(tips))
            frame = particles.step(frame)
            fps = meter.tick()
            if frame_no > 5:
                stats["fps_samples"].append(fps)
            frame = overlay(frame, fps, bank.current_name, len(hands),
                            recording, state, frame_no)

            if output and writer is None:
                writer = cv2.VideoWriter(
                    output, cv2.VideoWriter_fourcc(*"mp4v"), 30,
                    (width, height))
            if writer is not None and (output or recording):
                writer.write(frame)
            stats["frames"] += 1
            if max_frames and stats["frames"] >= max_frames:
                break
            if show:
                cv2.imshow("hand-portal (g guide, space bg, q quit)", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord(" "):
                    bank.next()
                elif key == ord("b"):
                    bank.prev()
                elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
                    bank.select(key - ord("1"))
                elif key == ord("e"):
                    state.border_index += 1
                elif key == ord("c"):
                    state.mode, state.closed = "circle", False
                    state.circle_center = np.array([width / 2, height / 2])
                elif key == ord("h"):
                    state.mode, state.closed = "heart", False
                    state.shape_center = np.array([width / 2, height / 2])
                    state.shape_size = min(width, height) * 0.72
                elif key == ord("t"):
                    state.mode, state.closed = "triangle", False
                    state.shape_center = np.array([width / 2, height / 2])
                    state.shape_size = min(width, height) * 0.8
                elif key == ord("f"):
                    state.mode, state.closed = "full", False
                elif key == ord("x"):
                    state.closed = not state.closed
                    if not state.closed:
                        state.mode = "frame"
                elif key == ord("p"):
                    particles.burst((width / 2, height / 2), seed=frame_no)
                elif key == ord("w"):
                    state.ripple_until = frame_no + 50
                elif key == ord("g"):
                    state.guide = not state.guide
                elif key == ord("r"):
                    recording = not recording
                    if recording and writer is None:
                        folder = Path(cfg.record_folder)
                        folder.mkdir(exist_ok=True)
                        stamp = time.strftime("%Y%m%d-%H%M%S")
                        writer = cv2.VideoWriter(
                            str(folder / f"portal-{stamp}.mp4"),
                            cv2.VideoWriter_fourcc(*"mp4v"), 30,
                            (width, height))
                    elif not recording and writer is not None and not output:
                        writer.release()
                        writer = None
                elif key == ord("s"):
                    save_snapshot(frame)
    finally:
        cap.release()
        tracker.close()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
    samples = stats.pop("fps_samples")
    stats["mean_fps"] = float(np.mean(samples)) if samples else 0.0
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Hand portal live effect")
    parser.add_argument("--source", default="0",
                        help="camera index or video file path")
    parser.add_argument("--config", default="config.toml")
    parser.add_argument("--output", default=None,
                        help="write processed video to this file")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    source: str | int = int(args.source) if args.source.isdigit() else args.source
    stats = run(source, args.config, args.output, show=not args.no_show)
    print(f"frames={stats['frames']} portal_frames={stats['portal_frames']} "
          f"mean_fps={stats['mean_fps']:.1f}")


if __name__ == "__main__":
    main()
