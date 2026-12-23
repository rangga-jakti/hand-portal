"""Clean default view: no black panels, guide hidden until toggled."""
import numpy as np

from hand_portal.app import PortalState, overlay
from hand_portal.tracker import enhance_for_detection


def bright_frame():
    rng = np.random.default_rng(7)
    return rng.integers(90, 220, (720, 1280, 3), dtype=np.uint8)


def test_guide_defaults_off():
    assert PortalState().guide is False


def test_default_overlay_has_no_panel():
    frame = bright_frame()
    out = overlay(frame, 30.0, "sunset", 0, False, PortalState(), 0)
    changed = np.any(out != frame, axis=2)
    # Only the tiny status line may differ, well under 1 percent.
    assert changed.mean() < 0.01
    # Bottom half, where the old guide block sat, is untouched.
    assert not changed[360:].any()
    # No solid black rectangle anywhere in the top strip.
    assert not np.all(out[:90] == (15, 15, 20), axis=2).any()


def test_guide_shows_only_when_toggled_and_stays_translucent():
    frame = bright_frame()
    state = PortalState()
    state.guide = True
    out = overlay(frame, 30.0, "sunset", 2, False, state, 0)
    changed = np.any(out != frame, axis=2)
    assert changed[360:].mean() > 0.05
    # Translucent sheet: guide pixels are blended, never the solid
    # panel colour, and the right side of the frame stays clean.
    assert not np.all(out == (12, 12, 18), axis=2).any()
    assert not changed[:, 900:].any()


def test_dark_frame_is_brightened_for_detection_only():
    dark = np.full((120, 160, 3), 30, dtype=np.uint8)
    lifted = enhance_for_detection(dark)
    assert lifted.mean() > dark.mean() + 20
    assert dark.mean() == 30  # original untouched


def test_bright_frame_passes_through_unchanged():
    bright = np.full((120, 160, 3), 160, dtype=np.uint8)
    assert enhance_for_detection(bright) is bright
