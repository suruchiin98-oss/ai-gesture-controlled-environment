"""Feature extraction from 21 MediaPipe hand landmarks."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Deque, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    from core.hand_detector import HandData

# MediaPipe hand landmark indices
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_TIP = 12
RING_PIP = 14
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_TIP = 20


@dataclass
class HandFeatures:
    """Extracted geometric, normalized, and motion features for one frame."""

    finger_states: Dict[str, bool]
    fingers_up_count: int
    hand_size: float
    pinch_thumb_index: float
    pinch_thumb_middle: float
    index_tip: Tuple[float, float]
    middle_tip: Tuple[float, float]
    palm_center: Tuple[float, float]
    thumb_direction: str
    swipe: Optional[str]
    normalized_landmarks_vector: List[float]


class FeatureExtractor:
    """Computes scale-invariant hand features and swipe motion history."""

    def __init__(
        self,
        swipe_history_size: int = 8,
        swipe_min_distance: float = 0.18,
        swipe_min_speed: float = 0.025,
    ) -> None:
        """Initialize feature extractor parameters.

        Args:
            swipe_history_size: Number of recent frames kept for swipe detection.
            swipe_min_distance: Minimum normalized horizontal travel for a swipe.
            swipe_min_speed: Minimum average per-frame speed for a swipe.
        """
        self.swipe_min_distance = swipe_min_distance
        self.swipe_min_speed = swipe_min_speed
        self._palm_history: Deque[Tuple[float, float]] = deque(
            maxlen=max(3, swipe_history_size)
        )

    @staticmethod
    def _dist_2d(
        p1: Tuple[float, float, float] | Tuple[float, float],
        p2: Tuple[float, float, float] | Tuple[float, float],
    ) -> float:
        """Compute 2D Euclidean distance between two normalized landmarks."""
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    def reset_motion_history(self) -> None:
        """Clear swipe motion buffer (call when hand disappears)."""
        self._palm_history.clear()

    def _compute_finger_states(
        self, lm: List[Tuple[float, float, float]], handedness: str, hand_size: float
    ) -> Dict[str, bool]:
        """Determine up/down state for all 5 fingers, handling thumb & handedness."""
        wrist = lm[WRIST]

        # Four non-thumb fingers: tip clearly further from both wrist and MCP than PIP joint.
        def _is_extended(mcp_idx: int, pip_idx: int, tip_idx: int) -> bool:
            return (
                self._dist_2d(wrist, lm[tip_idx])
                > self._dist_2d(wrist, lm[pip_idx]) * 1.18
                and self._dist_2d(lm[mcp_idx], lm[tip_idx])
                > self._dist_2d(lm[mcp_idx], lm[pip_idx])
            )

        index_up = _is_extended(INDEX_MCP, INDEX_PIP, INDEX_TIP)
        middle_up = _is_extended(MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP)
        ring_up = _is_extended(13, RING_PIP, RING_TIP)
        pinky_up = _is_extended(PINKY_MCP, PINKY_PIP, PINKY_TIP)

        # Thumb: compare tip-to-pinky-MCP vs IP-to-pinky-MCP and handedness side.
        thumb_tip = lm[THUMB_TIP]
        thumb_ip = lm[THUMB_IP]
        index_mcp = lm[INDEX_MCP]
        pinky_mcp = lm[PINKY_MCP]

        dist_tip_pinky = self._dist_2d(thumb_tip, pinky_mcp)
        dist_ip_pinky = self._dist_2d(thumb_ip, pinky_mcp)
        dist_tip_index_mcp = self._dist_2d(thumb_tip, index_mcp)

        # Check handedness-aware lateral extension along the palm axis.
        if handedness.lower() == "right":
            lateral_sign = -1.0 if index_mcp[0] <= pinky_mcp[0] else 1.0
        else:
            lateral_sign = 1.0 if index_mcp[0] >= pinky_mcp[0] else -1.0

        lateral_extended = (thumb_tip[0] - thumb_ip[0]) * lateral_sign > (
            0.08 * hand_size
        )
        radial_extended = (
            dist_tip_pinky > dist_ip_pinky * 1.15
            and dist_tip_index_mcp > 0.35 * hand_size
        )

        thumb_up = bool(radial_extended or (lateral_extended and dist_tip_pinky > dist_ip_pinky))

        return {
            "thumb": thumb_up,
            "index": index_up,
            "middle": middle_up,
            "ring": ring_up,
            "pinky": pinky_up,
        }

    def _detect_swipe(self, palm_center: Tuple[float, float]) -> Optional[str]:
        """Detect horizontal swipe_left or swipe_right from recent palm history."""
        self._palm_history.append(palm_center)
        if len(self._palm_history) < self._palm_history.maxlen:
            return None

        start_x, start_y = self._palm_history[0]
        end_x, end_y = self._palm_history[-1]
        dx = end_x - start_x
        dy = end_y - start_y
        avg_speed = abs(dx) / len(self._palm_history)

        if (
            abs(dx) >= self.swipe_min_distance
            and avg_speed >= self.swipe_min_speed
            and abs(dx) > 1.5 * abs(dy)
        ):
            self._palm_history.clear()
            return "swipe_right" if dx > 0 else "swipe_left"

        return None

    @staticmethod
    def normalize_landmarks_for_ml(
        lm: List[Tuple[float, float, float]], hand_size: float
    ) -> List[float]:
        """Translate landmarks relative to wrist and scale by hand size (63 floats)."""
        wx, wy, wz = lm[WRIST]
        scale = max(hand_size, 1e-5)
        vector: List[float] = []
        for x, y, z in lm:
            vector.extend(((x - wx) / scale, (y - wy) / scale, (z - wz) / scale))
        return vector

    def extract(self, hand_data: HandData) -> HandFeatures:
        """Compute all features from a detected HandData frame."""
        lm = hand_data.normalized_landmarks
        wrist = lm[WRIST]
        middle_mcp = lm[MIDDLE_MCP]

        # Hand size: wrist to middle-finger MCP (clamped away from zero).
        hand_size = max(self._dist_2d(wrist, middle_mcp), 1e-5)

        finger_states = self._compute_finger_states(lm, hand_data.handedness, hand_size)
        fingers_up_count = sum(1 for is_up in finger_states.values() if is_up)

        pinch_thumb_index = self._dist_2d(lm[THUMB_TIP], lm[INDEX_TIP]) / hand_size
        pinch_thumb_middle = self._dist_2d(lm[THUMB_TIP], lm[MIDDLE_TIP]) / hand_size

        palm_indices = (WRIST, INDEX_MCP, MIDDLE_MCP, 13, PINKY_MCP)
        palm_x = sum(lm[i][0] for i in palm_indices) / len(palm_indices)
        palm_y = sum(lm[i][1] for i in palm_indices) / len(palm_indices)
        palm_center = (palm_x, palm_y)

        # Vertical thumb direction for thumb_up / thumb_down fallback rules.
        thumb_dy = lm[THUMB_TIP][1] - lm[THUMB_MCP][1]
        if thumb_dy < -0.25 * hand_size:
            thumb_direction = "up"
        elif thumb_dy > 0.25 * hand_size:
            thumb_direction = "down"
        else:
            thumb_direction = "neutral"

        swipe = self._detect_swipe(palm_center)
        ml_vector = self.normalize_landmarks_for_ml(lm, hand_size)

        return HandFeatures(
            finger_states=finger_states,
            fingers_up_count=fingers_up_count,
            hand_size=hand_size,
            pinch_thumb_index=pinch_thumb_index,
            pinch_thumb_middle=pinch_thumb_middle,
            index_tip=(lm[INDEX_TIP][0], lm[INDEX_TIP][1]),
            middle_tip=(lm[MIDDLE_TIP][0], lm[MIDDLE_TIP][1]),
            palm_center=palm_center,
            thumb_direction=thumb_direction,
            swipe=swipe,
            normalized_landmarks_vector=ml_vector,
        )
