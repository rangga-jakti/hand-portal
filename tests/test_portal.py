import numpy as np

from hand_portal.backgrounds import BackgroundBank
from hand_portal.portal import composite, portal_mask
from hand_portal.tracker import PinchGesture, pinch_distance

CORNERS = np.array([[100, 100], [300, 100], [300, 300], [100, 300]], float)


def test_mask_inside_outside():
    mask = portal_mask((400, 400), CORNERS, feather=1)
    assert mask[200, 200] > 0.95   # centre fully revealed
    assert mask[10, 10] < 0.05     # corner untouched


def test_mask_tiny_polygon_is_empty():
    tiny = np.array([[10, 10], [14, 10], [14, 14], [10, 14]], float)
    assert portal_mask((100, 100), tiny).max() == 0.0


def test_composite_reveals_background_only_inside():
    frame = np.zeros((400, 400, 3), np.uint8)
    bg = np.full((400, 400, 3), 200, np.uint8)
    out = composite(frame, bg, CORNERS, feather=1, glow_strength=0)
    assert out[200, 200].mean() > 190
    assert out[10, 10].mean() < 10


def test_background_bank_cycles():
    bank = BackgroundBank()
    first = bank.current_name
    assert bank.next() != first
    img = bank.render(320, 240, frame=3)
    assert img.shape == (240, 320, 3)
    for _ in range(len(bank)):
        bank.next()
    assert bank.current_name == bank.names[1]


def test_pinch_gesture_fires_once_then_cools_down():
    gesture = PinchGesture(threshold_px=40, hold_frames=3, cooldown_frames=10)
    pinched = np.array([[100, 100], [115, 100], [300, 100], [300, 200]], float)
    assert pinch_distance(pinched) < 40
    fired = [gesture.update(pinched) for _ in range(12)]
    assert fired.count(True) == 1
    open_hands = np.array([[100, 100], [200, 100], [400, 100], [400, 200]], float)
    assert gesture.update(open_hands) is False
    assert gesture.update(None) is False
