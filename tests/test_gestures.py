import numpy as np
import pytest

from hand_portal.gestures import (GestureGate, SwipeDetector, WaveDetector,
                                  classify_hand, classify_two_hands,
                                  finger_count, hand_distance)
from hand_portal.synthetic import make_frame, make_hand, make_heart, \
    make_triangle

POSES = {
    "open_palm": dict(),
    "count_4": dict(thumb="in"),
    "count_3": dict(extended=("index", "middle", "ring"), thumb="in"),
    "peace": dict(extended=("index", "middle"), thumb="in", spread=42),
    "count_2": dict(extended=("index", "middle"), thumb="in", spread=2),
    "count_1": dict(extended=("index",), thumb="in"),
    "finger_gun": dict(extended=("index",), thumb="out"),
    "fist": dict(extended=(), thumb="in"),
    "thumbs_up": dict(extended=(), thumb="up"),
    "ok": dict(extended=("middle", "ring", "pinky"), thumb="pinch"),
    "pinch": dict(extended=(), thumb="pinch"),
}


@pytest.mark.parametrize("name,kwargs", POSES.items())
def test_classify_hand_poses(name, kwargs):
    assert classify_hand(make_hand(**kwargs)) == name


@pytest.mark.parametrize("name,kwargs", POSES.items())
def test_classify_hand_mirrored_and_scaled(name, kwargs):
    assert classify_hand(make_hand(mirror=True, **kwargs)) == name
    assert classify_hand(make_hand(scale=0.55, **kwargs)) == name
    assert classify_hand(make_hand(scale=1.7, **kwargs)) == name


def test_distinctness_pairs():
    # Peace spreads wide, count_2 keeps fingers together.
    assert classify_hand(make_hand(extended=("index", "middle"),
                                   thumb="in", spread=42)) == "peace"
    assert classify_hand(make_hand(extended=("index", "middle"),
                                   thumb="in", spread=0)) == "count_2"
    # Open palm sticks the thumb out, count_4 folds it in.
    assert classify_hand(make_hand(thumb="out")) == "open_palm"
    assert classify_hand(make_hand(thumb="in")) == "count_4"
    # OK keeps three fingers up, pinch folds them.
    assert classify_hand(make_hand(extended=("middle", "ring", "pinky"),
                                   thumb="pinch")) == "ok"
    assert classify_hand(make_hand(extended=(), thumb="pinch")) == "pinch"
    # Finger gun extends the thumb, count_1 folds it.
    assert classify_hand(make_hand(extended=("index",),
                                   thumb="out")) == "finger_gun"
    assert classify_hand(make_hand(extended=("index",),
                                   thumb="in")) == "count_1"
    # Thumbs up versus fist.
    assert classify_hand(make_hand(extended=(), thumb="up")) == "thumbs_up"
    assert classify_hand(make_hand(extended=(), thumb="in")) == "fist"


def test_finger_count():
    assert finger_count(make_hand()) == 4
    assert finger_count(make_hand(extended=("index",), thumb="in")) == 1
    assert finger_count(make_hand(extended=(), thumb="in")) == 0


def test_classify_two_hands():
    assert classify_two_hands(*make_heart()) == "heart"
    assert classify_two_hands(*make_triangle()) == "triangle"
    assert classify_two_hands(*make_frame()) == "frame"
    assert classify_two_hands(*make_frame(half_w=150)) == "frame"


def test_heart_is_not_triangle_and_frame_is_neither():
    heart = classify_two_hands(*make_heart())
    triangle = classify_two_hands(*make_triangle())
    frame = classify_two_hands(*make_frame())
    assert len({heart, triangle, frame}) == 3


def test_hand_distance_grows_with_spread():
    near = hand_distance(*make_frame(half_w=150))
    far = hand_distance(*make_frame(half_w=330))
    assert far > near + 0.5


def test_gate_hold_and_cooldown():
    gate = GestureGate(hold_frames=4, cooldown_frames=10)
    fired = [gate.update(True) for _ in range(30)]
    assert fired.count(True) == 2  # fires, cools down, fires again
    gate2 = GestureGate(hold_frames=4, cooldown_frames=10)
    assert [gate2.update(True) for _ in range(3)] == [False] * 3
    assert gate2.update(False) is False  # release resets the hold
    assert [gate2.update(True) for _ in range(3)] == [False] * 3


def test_swipe_right_and_left():
    swipe = SwipeDetector(window=10, min_travel=150)
    results = [swipe.update(200 + i * 22) for i in range(14)]
    assert results.count("swipe_right") == 1
    swipe = SwipeDetector(window=10, min_travel=150)
    results = [swipe.update(900 - i * 22) for i in range(14)]
    assert results.count("swipe_left") == 1


def test_swipe_ignores_slow_drift_and_jitter():
    swipe = SwipeDetector(window=10, min_travel=150)
    assert all(swipe.update(500 + i * 4) is None for i in range(30))
    rng = np.random.default_rng(2)
    swipe = SwipeDetector(window=10, min_travel=150)
    assert all(swipe.update(500 + rng.normal(0, 6)) is None
               for _ in range(40))
    assert swipe.update(None) is None


def test_wave_detects_oscillation_not_swipe():
    wave = WaveDetector(window=45, min_amplitude=55)
    xs = 640 + 130 * np.sin(np.linspace(0, 4.5 * np.pi, 60))
    assert any(wave.update(float(x)) for x in xs)
    wave = WaveDetector(window=45, min_amplitude=55)
    assert not any(wave.update(200 + i * 18) for i in range(60))
    wave = WaveDetector(window=45, min_amplitude=55)
    assert not any(wave.update(640.0) for _ in range(60))
