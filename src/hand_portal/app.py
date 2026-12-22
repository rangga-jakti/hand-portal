"""Live hand portal: webcam or video file in, portal effect out.

Keys: space or pinch gesture = next background, r = record on/off,
s = save snapshot, q = quit.
"""
from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from .backgrounds import BackgroundBank
from .config import load_config
from .geometry import PointSmoother
from .portal import composite, draw_fingertips
from .tracker import HandTracker, PinchGesture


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


def overlay(frame: np.ndarray, fps: float, background: str,
            hands: int, recording: bool) -> np.ndarray:
    out = frame.copy()
    cv2.rectangle(out, (0, 0), (430, 86), (15, 15, 20), -1)
    lines = [f"hand-portal  {fps:5.1f} fps",
             f"background: {background}   hands: {hands}"
             + ("   REC" if recording else "")]
    for i, line in enumerate(lines):
        cv2.putText(out, line, (14, 32 + i * 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 240, 240), 2,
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
    pinch = PinchGesture(threshold_px=cfg.pinch_threshold_px)
    meter = FpsMeter()
    writer = None
    recording = False
    stats = {"frames": 0, "portal_frames": 0, "fps_samples": []}

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if cfg.mirror and isinstance(source, int):
                frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            corners, hands = tracker.process(frame)
            if pinch.update(corners):
                bank.next()
            if corners is not None:
                smooth = smoother.update(corners)
                bg = bank.render(width, height, stats["frames"])
                frame = composite(frame, bg, smooth, feather=cfg.feather_px,
                                  glow_strength=cfg.glow_strength)
                frame = draw_fingertips(frame, smooth)
                stats["portal_frames"] += 1
            else:
                smoother.reset()
            fps = meter.tick()
            if stats["frames"] > 5:
                stats["fps_samples"].append(fps)
            frame = overlay(frame, fps, bank.current_name, hands, recording)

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
                cv2.imshow("hand-portal (space bg, r record, s snapshot, q quit)",
                           frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord(" "):
                    bank.next()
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
                    stamp = time.strftime("%Y%m%d-%H%M%S")
                    cv2.imwrite(f"portal-snapshot-{stamp}.png", frame)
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
