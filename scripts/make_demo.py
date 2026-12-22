"""Build the showcase demo video.

Two modes:
  --clip hands.mp4   real stock clip, fingertips tracked with MediaPipe
  (no clip)          synthetic labelled render, same compositing pipeline,
                     used because the build cloud has no webcam

Either way the portal mask, feathering, glow and background cycling are
the exact production code paths from hand_portal.portal.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from hand_portal.backgrounds import BackgroundBank
from hand_portal.geometry import PointSmoother, jitter
from hand_portal.portal import composite, draw_fingertips

W, H, FPS = 1280, 720, 30


def caption(frame: np.ndarray, text: str) -> np.ndarray:
    out = frame.copy()
    cv2.rectangle(out, (0, H - 54), (W, H), (12, 12, 18), -1)
    cv2.putText(out, text, (18, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.72,
                (240, 240, 240), 2, cv2.LINE_AA)
    return out


def draw_hand(frame: np.ndarray, thumb: np.ndarray, index: np.ndarray,
              side: int) -> None:
    """Stylised hand: palm ellipse plus finger capsules to the two tips."""
    skin = (120, 170, 220)  # BGR
    wrist = (thumb + index) / 2 + np.array([side * 190, 150])
    palm_c = ((thumb + index) / 2 + wrist) / 2
    cv2.ellipse(frame, tuple(palm_c.astype(int)), (95, 120),
                side * 25, 0, 360, skin, -1, cv2.LINE_AA)
    cv2.line(frame, tuple(wrist.astype(int)),
             tuple((wrist + [side * 260, 220]).astype(int)), skin, 95,
             cv2.LINE_AA)
    for tip, spread in ((thumb, 0), (index, 1)):
        base = palm_c + np.array([side * (30 - spread * 55), -70])
        cv2.line(frame, tuple(base.astype(int)), tuple(tip.astype(int)),
                 skin, 34, cv2.LINE_AA)
    # two curled fingers for silhouette
    for k in range(2):
        base = palm_c + np.array([side * (-20 - k * 42), -75])
        tip = base + np.array([side * -18, -72 + k * 16])
        cv2.line(frame, tuple(base.astype(int)), tuple(tip.astype(int)),
                 skin, 30, cv2.LINE_AA)


def synthetic_corners(t: float) -> np.ndarray:
    """Four fingertips framing a portal that breathes and drifts."""
    cx = W / 2 + 130 * math.sin(t * 0.55)
    cy = H / 2 - 30 + 55 * math.sin(t * 0.8 + 1.0)
    hw = 265 + 85 * math.sin(t * 0.42)
    hh = 175 + 55 * math.cos(t * 0.5)
    return np.array([[cx - hw, cy + hh], [cx - hw, cy - hh],
                     [cx + hw, cy - hh], [cx + hw, cy + hh]], float)


def room_frame(t: float) -> np.ndarray:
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


def build_synthetic(out_path: Path, seconds: float = 20.0) -> dict:
    bank = BackgroundBank()
    smoother = PointSmoother(alpha=0.45)
    rng = np.random.default_rng(11)
    writer = cv2.VideoWriter(str(out_path),
                             cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    total = int(seconds * FPS)
    raw_series, smooth_series = [], []
    start = time.monotonic()
    for i in range(total):
        t = i / FPS
        if i > 0 and i % (5 * FPS) == 0:
            bank.next()
        corners = synthetic_corners(t)
        noisy = corners + rng.normal(0, 5.0, corners.shape)  # tracker noise
        smooth = smoother.update(noisy)
        raw_series.append(noisy)
        smooth_series.append(smooth)
        frame = room_frame(t)
        bg = bank.render(W, H, i)
        frame = composite(frame, bg, smooth)
        draw_hand(frame, smooth[0], smooth[1], side=-1)
        draw_hand(frame, smooth[3], smooth[2], side=1)
        frame = draw_fingertips(frame, smooth)
        frame = caption(frame, "SYNTHETIC DEMO - no webcam in the build "
                        f"cloud - background: {bank.current_name}")
        writer.write(frame)
    writer.release()
    elapsed = time.monotonic() - start
    return {"mode": "synthetic", "frames": total,
            "render_fps": round(total / elapsed, 1),
            "jitter_raw_px": round(jitter(np.array(raw_series)), 2),
            "jitter_smoothed_px": round(jitter(np.array(smooth_series)), 2)}


def build_from_clip(clip: Path, out_path: Path, seconds: float = 20.0) -> dict:
    from hand_portal.tracker import HandTracker, PinchGesture

    cap = cv2.VideoCapture(str(clip))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    tracker = HandTracker()
    bank = BackgroundBank()
    smoother = PointSmoother(alpha=0.45)
    pinch = PinchGesture()
    writer = cv2.VideoWriter(str(out_path),
                             cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    frames = portal_frames = 0
    raw_series, smooth_series = [], []
    start = time.monotonic()
    while frames < int(seconds * FPS):
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop the stock clip
            ok, frame = cap.read()
            if not ok:
                break
        frame = cv2.resize(frame, (W, H))
        corners, hands = tracker.process(frame)
        if pinch.update(corners):
            bank.next()
        if corners is not None:
            smooth = smoother.update(corners)
            raw_series.append(corners)
            smooth_series.append(smooth)
            bg = bank.render(W, H, frames)
            frame = composite(frame, bg, smooth)
            frame = draw_fingertips(frame, smooth)
            portal_frames += 1
        else:
            smoother.reset()
        frame = caption(frame, "Real stock clip, fingertips tracked with "
                        f"MediaPipe - background: {bank.current_name}")
        writer.write(frame)
        frames += 1
    cap.release()
    tracker.close()
    writer.release()
    elapsed = time.monotonic() - start
    stats = {"mode": "stock clip", "clip": str(clip), "frames": frames,
             "portal_frames": portal_frames,
             "portal_share": round(portal_frames / max(frames, 1), 3),
             "process_fps": round(frames / elapsed, 1)}
    if len(raw_series) > 2:
        stats["jitter_raw_px"] = round(jitter(np.array(raw_series)), 2)
        stats["jitter_smoothed_px"] = round(
            jitter(np.array(smooth_series)), 2)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clip", default=None)
    parser.add_argument("--out", default="demo/hand-portal-showcase.mp4")
    parser.add_argument("--seconds", type=float, default=20.0)
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.clip and args.seconds == 20.0:
        stats = build_showcase(Path(args.clip), out)
    elif args.clip:
        stats = build_from_clip(Path(args.clip), out, args.seconds)
    else:
        stats = build_synthetic(out, args.seconds)
    Path("demo/demo-stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))



def build_showcase(clip: Path, out_path: Path) -> dict:
    """Real tracked stock segment first, then labelled synthetic segment.

    The stock clip proves MediaPipe tracking on real hands. Nobody in
    stock footage frames a wide portal, so the synthetic segment shows
    the intended two-hand framing through the same compositing code.
    """
    from hand_portal.tracker import HandTracker

    bank = BackgroundBank()
    writer = cv2.VideoWriter(str(out_path),
                             cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    stats: dict = {"segments": []}

    # Segment 1: real stock clip, real tracking (8 seconds).
    cap = cv2.VideoCapture(str(clip))
    tracker = HandTracker()
    smoother = PointSmoother(alpha=0.45)
    frames = portal_frames = 0
    raw_series, smooth_series = [], []
    start = time.monotonic()
    while frames < 8 * FPS:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (W, H))
        corners, _ = tracker.process(frame)
        if corners is not None:
            smooth = smoother.update(corners)
            raw_series.append(corners)
            smooth_series.append(smooth)
            frame = composite(frame, bank.render(W, H, frames), smooth)
            frame = draw_fingertips(frame, smooth)
            portal_frames += 1
        else:
            smoother.reset()
        frame = caption(frame, "REAL STOCK CLIP - fingertips tracked with "
                        "MediaPipe - portal: sunset")
        writer.write(frame)
        frames += 1
    cap.release()
    tracker.close()
    seg = {"kind": "real stock clip", "frames": frames,
           "portal_frames": portal_frames,
           "portal_share": round(portal_frames / max(frames, 1), 3),
           "process_fps": round(frames / (time.monotonic() - start), 1)}
    if len(raw_series) > 2:
        seg["jitter_raw_px"] = round(jitter(np.array(raw_series)), 2)
        seg["jitter_smoothed_px"] = round(jitter(np.array(smooth_series)), 2)
    stats["segments"].append(seg)

    # Segment 2: synthetic wide framing, backgrounds cycle (12 seconds).
    bank.next()
    smoother = PointSmoother(alpha=0.45)
    rng = np.random.default_rng(11)
    total = 12 * FPS
    raw_series, smooth_series = [], []
    start = time.monotonic()
    for i in range(total):
        t = i / FPS
        if i > 0 and i % (4 * FPS) == 0:
            bank.next()
        noisy = synthetic_corners(t) + rng.normal(0, 5.0, (4, 2))
        smooth = smoother.update(noisy)
        raw_series.append(noisy)
        smooth_series.append(smooth)
        frame = composite(room_frame(t), bank.render(W, H, i), smooth)
        draw_hand(frame, smooth[0], smooth[1], side=-1)
        draw_hand(frame, smooth[3], smooth[2], side=1)
        frame = draw_fingertips(frame, smooth)
        frame = caption(frame, "SYNTHETIC SEGMENT - intended framing, "
                        f"no webcam in build cloud - {bank.current_name}")
        writer.write(frame)
    writer.release()
    stats["segments"].append({
        "kind": "synthetic", "frames": total,
        "render_fps": round(total / (time.monotonic() - start), 1),
        "jitter_raw_px": round(jitter(np.array(raw_series)), 2),
        "jitter_smoothed_px": round(jitter(np.array(smooth_series)), 2)})
    stats["total_seconds"] = round((frames + total) / FPS, 1)
    return stats


if __name__ == "__main__":
    main()
