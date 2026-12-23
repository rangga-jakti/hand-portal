"""Measure compositing throughput and smoothing gain, honestly."""
import json
import time

import numpy as np

from hand_portal.backgrounds import BackgroundBank
from hand_portal.geometry import PointSmoother, jitter
from hand_portal.portal import (BORDER_EFFECTS, composite,
                                composite_polygon, heart_points)


def main() -> None:
    rng = np.random.default_rng(5)
    frame = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    bank = BackgroundBank()
    corners = np.array([[350, 520], [350, 180], [930, 180], [930, 520]], float)

    n = 120
    start = time.monotonic()
    for i in range(n):
        bg = bank.render(1280, 720, i)
        composite(frame, bg, corners + rng.normal(0, 4, corners.shape))
    comp_fps = n / (time.monotonic() - start)

    border_fps = {}
    heart = heart_points((640, 360), 520)
    for border in BORDER_EFFECTS:
        start = time.monotonic()
        for i in range(n):
            bg = bank.render(1280, 720, i)
            composite_polygon(frame, bg, heart, border=border, frame_index=i)
        border_fps[border] = round(n / (time.monotonic() - start), 1)

    raw = corners + rng.normal(0, 6, size=(300, 4, 2))
    smoother = PointSmoother(alpha=0.45)
    smooth = np.array([smoother.update(f) for f in raw])
    result = {
        "composite_720p_fps": round(comp_fps, 1),
        "heart_border_720p_fps": border_fps,
        "jitter_raw_px": round(jitter(raw), 2),
        "jitter_smoothed_px": round(jitter(smooth), 2),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
