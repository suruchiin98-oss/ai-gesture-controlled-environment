"""OpenCV preview overlay drawing landmarks, mode, gesture, action, FPS, and hold bar."""

from __future__ import annotations

from typing import Any, Dict, Optional

import cv2
import numpy as np


class Overlay:
    """Renders real-time visual feedback directly onto the camera preview frame."""

    def __init__(self, config: Dict[str, Any]) -> None:
        """Load active box bounds from config.json."""
        box = config.get("mouse", {}).get("active_box", {})
        self.x_min = float(box.get("x_min", 0.15))
        self.y_min = float(box.get("y_min", 0.15))
        self.x_max = float(box.get("x_max", 0.85))
        self.y_max = float(box.get("y_max", 0.85))

    def draw(
        self,
        frame: np.ndarray,
        mode: str,
        safety_locked: bool,
        gesture: Optional[str],
        confidence: float,
        action_text: str,
        fps: float,
        hold_progress: float,
        status_note: Optional[str] = None,
    ) -> np.ndarray:
        """Annotate the BGR frame with active box, HUD bar, and hold-progress bar."""
        h, w = frame.shape[:2]

        # Draw active control region in MOUSE and CANVAS modes.
        if mode in ("MOUSE", "CANVAS") and not safety_locked:
            pt1 = (int(self.x_min * w), int(self.y_min * h))
            pt2 = (int(self.x_max * w), int(self.y_max * h))
            cv2.rectangle(frame, pt1, pt2, (80, 200, 255), 2)

        # Top translucent-style dark HUD bar.
        cv2.rectangle(frame, (0, 0), (w, 68), (22, 24, 30), -1)

        mode_color = (0, 90, 255) if safety_locked else (0, 215, 130)
        mode_label = f"MODE: {mode} [LOCKED]" if safety_locked else f"MODE: {mode}"
        cv2.putText(
            frame,
            mode_label,
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            mode_color,
            2,
            cv2.LINE_AA,
        )

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (w - 115, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 220, 255),
            2,
            cv2.LINE_AA,
        )

        gesture_str = (
            f"Gesture: {gesture} ({confidence:.2f})" if gesture else "Gesture: None"
        )
        cv2.putText(
            frame,
            gesture_str,
            (12, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )

        action_str = f"Action: {action_text}" if action_text else "Action: Idle"
        cv2.putText(
            frame,
            action_str[:32],
            (w // 2, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 210, 90),
            1,
            cv2.LINE_AA,
        )

        # Hold-progress bar along the bottom edge of the HUD.
        progress = max(0.0, min(1.0, float(hold_progress)))
        bar_w = int(w * progress)
        if bar_w > 0:
            bar_color = (0, 220, 120) if progress >= 1.0 else (0, 180, 255)
            cv2.rectangle(frame, (0, 64), (bar_w, 68), bar_color, -1)

        if status_note:
            cv2.rectangle(frame, (0, h - 32), (w, h), (30, 30, 40), -1)
            cv2.putText(
                frame,
                status_note[:70],
                (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (180, 220, 255),
                1,
                cv2.LINE_AA,
            )

        return frame
