import numpy as np

from hand_portal.app import PortalState, handle_gestures, portal_points
from hand_portal.backgrounds import BackgroundBank
from hand_portal.geometry import PointSmoother
from hand_portal.gestures import SwipeDetector, WaveDetector
from hand_portal.portal import (BORDER_EFFECTS, Particles, circle_points,
                                composite_polygon, full_frame_points,
                                heart_points, ripple_background, shape_mask,
                                triangle_points)
from hand_portal.synthetic import make_frame, make_hand, make_heart

FRAME = np.zeros((720, 1280, 3), np.uint8)
BG = np.full((720, 1280, 3), 200, np.uint8)


def test_shape_masks():
    heart = shape_mask((720, 1280), heart_points((640, 360), 460), feather=1)
    assert heart[360, 640] > 0.9        # centre revealed
    assert heart[40, 640] < 0.1         # notch above the heart stays
    circle = shape_mask((720, 1280), circle_points((640, 360), 220),
                        feather=1)
    assert circle[360, 640] > 0.9
    assert circle[360, 200] < 0.1
    tri = shape_mask((720, 1280),
                     triangle_points((640, 140), (340, 560), (940, 560)),
                     feather=1)
    assert tri[420, 640] > 0.9
    assert tri[180, 380] < 0.1          # outside the slanted edge


def test_composite_polygon_all_borders():
    pts = heart_points((640, 360), 460)
    for border in BORDER_EFFECTS:
        out = composite_polygon(FRAME, BG, pts, border=border, frame_index=5)
        assert out.shape == FRAME.shape
        assert out[360, 640].mean() > 170   # background inside
        assert out[20, 20].mean() < 40      # room outside


def test_full_frame_reveals_everything():
    out = composite_polygon(FRAME, BG, full_frame_points(1280, 720),
                            feather=1, glow_strength=0)
    assert out.mean() > 190


def test_ripple_changes_background():
    bg = np.tile(np.arange(1280, dtype=np.uint8)[None, :, None], (720, 1, 3))
    out = ripple_background(bg, frame_index=4, strength=12)
    assert out.shape == bg.shape
    assert np.abs(out.astype(int) - bg.astype(int)).mean() > 1.0


def test_particles_burst_and_die():
    particles = Particles()
    particles.burst((640, 360), count=40, seed=1)
    assert len(particles) == 40
    frame = FRAME.copy()
    for _ in range(60):
        frame = particles.step(frame)
    assert len(particles) == 0


def test_background_prev_and_select():
    bank = BackgroundBank()
    assert bank.select(2) == bank.names[2]
    assert bank.prev() == bank.names[1]
    assert bank.select(0) == bank.names[0]
    assert bank.prev() == bank.names[-1]


def _drive(hands_seq, frames=16):
    bank, state = BackgroundBank(), PortalState()
    swipe, wave, particles = SwipeDetector(), WaveDetector(), Particles()
    snapshot = False
    for i in range(frames):
        hands = hands_seq(i) if callable(hands_seq) else hands_seq
        snapshot = handle_gestures(hands, bank, state, swipe, wave,
                                   particles, i) or snapshot
    return bank, state, particles, snapshot


def test_handle_peace_cycles_border_once():
    hand = [make_hand(extended=("index", "middle"), thumb="in", spread=42)]
    _bank, state, _p, _s = _drive(hand)
    assert state.border_index == 1


def test_handle_count_selects_background():
    hand = [make_hand(extended=("index", "middle", "ring"), thumb="in")]
    bank, _state, _p, _s = _drive(hand)
    assert bank.index == 2


def test_handle_ok_opens_circle_and_fist_closes():
    ok = [make_hand(extended=("middle", "ring", "pinky"), thumb="pinch")]
    _bank, state, _p, _s = _drive(ok)
    assert state.mode == "circle" and not state.closed
    fist = [make_hand(extended=(), thumb="in")]
    bank, state2, particles = BackgroundBank(), state, Particles()
    for i in range(16):
        handle_gestures(fist, bank, state2, SwipeDetector(), WaveDetector(),
                        particles, 100 + i)
    assert state2.closed


def test_handle_heart_two_hands():
    _bank, state, _p, _s = _drive(list(make_heart()))
    assert state.mode == "heart"


def test_handle_thumbs_up_snapshot_and_gun_burst():
    up = [make_hand(extended=(), thumb="up")]
    _b, _s, _p, snapshot = _drive(up)
    assert snapshot
    gun = [make_hand(extended=("index",), thumb="out")]
    _b, _s, particles, _snap = _drive(gun, frames=8)
    assert len(particles) > 0


def test_handle_swipe_changes_background():
    def moving(i):
        return [make_hand(center=(250 + i * 34, 360))]
    bank, _s, _p, _snap = _drive(moving, frames=14)
    assert bank.index == 1


def test_portal_points_frame_zoom_and_glow():
    smoother = PointSmoother()
    state = PortalState()
    near_pts, near_glow = portal_points(list(make_frame(half_w=150)),
                                        state, 1280, 720, smoother)
    far_pts, far_glow = portal_points(list(make_frame(half_w=330)),
                                      state, 1280, 720, PointSmoother())
    assert near_pts is not None and far_pts is not None
    assert far_glow > near_glow
    state.closed = True
    pts, _glow = portal_points(list(make_frame()), state, 1280, 720,
                               PointSmoother())
    assert pts is None
