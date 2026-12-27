"""Unit tests for FeatureExtractor finger-state, distance, and swipe logic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from core.features import FeatureExtractor


@dataclass
class DummyHand:
    normalized_landmarks: List[Tuple[float, float, float]]
    handedness: str = "Right"


def _base_landmarks() -> List[Tuple[float, float, float]]:
    """Build a neutral 21-landmark hand where all fingers are curled (fist)."""
    lm = [(0.5, 0.8, 0.0) for _ in range(21)]
    # Wrist
    lm[0] = (0.5, 0.8, 0.0)
    # Thumb tucked near index MCP
    lm[1] = (0.44, 0.72, 0.0)
    lm[2] = (0.45, 0.65, 0.0)
    lm[3] = (0.46, 0.60, 0.0)
    lm[4] = (0.47, 0.59, 0.0)
    # Index curled
    lm[5] = (0.45, 0.60, 0.0)
    lm[6] = (0.45, 0.52, 0.0)
    lm[7] = (0.45, 0.57, 0.0)
    lm[8] = (0.45, 0.61, 0.0)
    # Middle curled
    lm[9] = (0.50, 0.58, 0.0)
    lm[10] = (0.50, 0.50, 0.0)
    lm[11] = (0.50, 0.56, 0.0)
    lm[12] = (0.50, 0.60, 0.0)
    # Ring curled
    lm[13] = (0.55, 0.60, 0.0)
    lm[14] = (0.55, 0.52, 0.0)
    lm[15] = (0.55, 0.57, 0.0)
    lm[16] = (0.55, 0.61, 0.0)
    # Pinky curled
    lm[17] = (0.60, 0.63, 0.0)
    lm[18] = (0.60, 0.56, 0.0)
    lm[19] = (0.60, 0.60, 0.0)
    lm[20] = (0.60, 0.63, 0.0)
    return lm


def test_fist_all_fingers_down() -> None:
    extractor = FeatureExtractor()
    features = extractor.extract(DummyHand(_base_landmarks(), handedness="Right"))
    assert all(not up for up in features.finger_states.values())
    assert features.fingers_up_count == 0


def test_index_and_two_and_three_fingers_up() -> None:
    extractor = FeatureExtractor()
    lm = _base_landmarks()
    lm[8] = (0.45, 0.32, 0.0)
    f1 = extractor.extract(DummyHand(lm))
    assert f1.finger_states == {
        "thumb": False,
        "index": True,
        "middle": False,
        "ring": False,
        "pinky": False,
    }

    lm[12] = (0.50, 0.30, 0.0)
    f2 = extractor.extract(DummyHand(lm))
    assert f2.finger_states["index"] and f2.finger_states["middle"]
    assert f2.fingers_up_count == 2

    lm[16] = (0.55, 0.33, 0.0)
    f3 = extractor.extract(DummyHand(lm))
    assert f3.fingers_up_count == 3


def test_thumb_extended_right_and_left_hand() -> None:
    extractor = FeatureExtractor()
    lm_right = _base_landmarks()
    lm_right[3] = (0.37, 0.62, 0.0)
    lm_right[4] = (0.31, 0.56, 0.0)
    f_right = extractor.extract(DummyHand(lm_right, handedness="Right"))
    assert f_right.finger_states["thumb"] is True

    # Mirror X for Left hand
    lm_left = [(1.0 - x, y, z) for (x, y, z) in lm_right]
    f_left = extractor.extract(DummyHand(lm_left, handedness="Left"))
    assert f_left.finger_states["thumb"] is True


def test_pinch_distance_is_scale_invariant() -> None:
    extractor = FeatureExtractor()
    lm1 = _base_landmarks()
    lm1[4] = (0.40, 0.50, 0.0)
    lm1[8] = (0.45, 0.50, 0.0)
    d1 = extractor.extract(DummyHand(lm1)).pinch_thumb_index

    # Scale all coordinates around wrist by 0.5 (farther from camera)
    wx, wy, wz = lm1[0]
    lm2 = [(wx + 0.5 * (x - wx), wy + 0.5 * (y - wy), wz) for (x, y, z) in lm1]
    d2 = extractor.extract(DummyHand(lm2)).pinch_thumb_index
    assert abs(d1 - d2) < 1e-6


def test_swipe_right_detection() -> None:
    extractor = FeatureExtractor(
        swipe_history_size=5, swipe_min_distance=0.15, swipe_min_speed=0.02
    )
    swipes = []
    for step in range(5):
        shift = step * 0.06
        lm = [(x + shift, y, z) for (x, y, z) in _base_landmarks()]
        swipes.append(extractor.extract(DummyHand(lm)).swipe)
    assert swipes[-1] == "swipe_right"


def test_thumb_up_and_thumb_down_detection() -> None:
    extractor = FeatureExtractor()
    # Sideways fist with thumb pointing UP
    lm_up = _base_landmarks()
    lm_up[0] = (0.60, 0.55, 0.0)
    lm_up[5] = (0.48, 0.48, 0.0)
    lm_up[9] = (0.47, 0.54, 0.0)
    lm_up[13] = (0.48, 0.60, 0.0)
    lm_up[17] = (0.50, 0.65, 0.0)
    for mcp, pip, tip, y in ((5, 6, 8, 0.48), (9, 10, 12, 0.54), (13, 14, 16, 0.60), (17, 18, 20, 0.65)):
        lm_up[pip] = (0.42, y, 0.0)
        lm_up[tip] = (0.50, y, 0.0)
    lm_up[2] = (0.52, 0.44, 0.0)
    lm_up[3] = (0.52, 0.36, 0.0)
    lm_up[4] = (0.52, 0.28, 0.0)

    f_up = extractor.extract(DummyHand(lm_up, handedness="Right"))
    assert f_up.finger_states["thumb"] is True
    assert not f_up.finger_states["index"]
    assert f_up.thumb_direction == "up"

    # Mirror vertically for thumb pointing DOWN
    lm_down = [(x, 1.0 - y, z) for (x, y, z) in lm_up]
    f_down = extractor.extract(DummyHand(lm_down, handedness="Right"))
    assert f_down.finger_states["thumb"] is True
    assert f_down.thumb_direction == "down"


def test_gesture_engine_recognizes_thumb_up_even_when_curled_index_near_thumb() -> None:
    from core.gesture_engine import GestureEngine

    extractor = FeatureExtractor()
    lm_up = _base_landmarks()
    lm_up[0] = (0.60, 0.55, 0.0)
    lm_up[5] = (0.48, 0.48, 0.0)
    lm_up[9] = (0.47, 0.54, 0.0)
    lm_up[13] = (0.48, 0.60, 0.0)
    lm_up[17] = (0.50, 0.65, 0.0)
    for mcp, pip, tip, y in ((5, 6, 8, 0.48), (9, 10, 12, 0.54), (13, 14, 16, 0.60), (17, 18, 20, 0.65)):
        lm_up[pip] = (0.42, y, 0.0)
        lm_up[tip] = (0.50, y, 0.0)
    lm_up[2] = (0.52, 0.44, 0.0)
    lm_up[3] = (0.52, 0.39, 0.0)
    lm_up[4] = (0.52, 0.34, 0.0)

    features = extractor.extract(DummyHand(lm_up, handedness="Right"))
    engine = GestureEngine(pinch_threshold=0.9)
    label, _ = engine.recognize(features)
    assert label == "thumb_up"


def test_fist_beats_pinch_and_open_thumb_index_is_slider() -> None:
    from core.gesture_engine import GestureEngine

    extractor = FeatureExtractor()
    engine = GestureEngine(pinch_threshold=0.45)

    # Fist with thumb close to curled index tip must stay "fist", not pinch
    lm_fist = _base_landmarks()
    f_fist = extractor.extract(DummyHand(lm_fist, handedness="Right"))
    label_fist, _ = engine.recognize(f_fist)
    assert label_fist == "fist"

    # Thumb + Index open wide -> thumb_index_slider for 20-100% volume
    lm_open = _base_landmarks()
    lm_open[3] = (0.37, 0.62, 0.0)
    lm_open[4] = (0.30, 0.56, 0.0)
    lm_open[8] = (0.45, 0.32, 0.0)
    f_open = extractor.extract(DummyHand(lm_open, handedness="Right"))
    label_open, _ = engine.recognize(f_open)
    assert label_open == "thumb_index_slider"
