"""MediaPipe Hands wrapper supporting both Tasks HandLandmarker and legacy mp.solutions."""

from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

DEFAULT_TASK_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_TASK_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"
)


@dataclass
class HandData:
    """Structured container for a single detected hand's landmarks and metadata."""

    pixel_landmarks: List[Tuple[int, int]]
    normalized_landmarks: List[Tuple[float, float, float]]
    handedness: str
    confidence: float
    raw_landmarks: object


class HandDetector:
    """Wraps MediaPipe Hands (Tasks API or legacy solutions) for 21-landmark detection."""

    def __init__(
        self,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.7,
        model_complexity: int = 1,
        model_asset_path: Optional[str | Path] = None,
        model_asset_url: str = DEFAULT_TASK_MODEL_URL,
    ) -> None:
        """Initialize MediaPipe Hand tracking backend.

        Supports legacy `mp.solutions.hands` when available, and automatically falls back
        to `mediapipe.tasks.python.vision.HandLandmarker` on newer MediaPipe versions
        (such as MediaPipe 1.4.0+ on macOS/Python 3.11).
        """
        self._use_solutions = hasattr(mp, "solutions") and hasattr(mp.solutions, "hands")
        self._last_timestamp_ms = 0

        if self._use_solutions:
            self._mp_hands = mp.solutions.hands
            self._mp_draw = mp.solutions.drawing_utils
            self._mp_styles = mp.solutions.drawing_styles
            self._hands = self._mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=max_num_hands,
                model_complexity=model_complexity,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._landmarker = None
            self._vision = None
        else:
            from mediapipe.tasks.python import BaseOptions, vision

            self._vision = vision
            task_path = (
                Path(model_asset_path)
                if model_asset_path is not None
                else DEFAULT_TASK_MODEL_PATH
            )
            self._ensure_task_model(task_path, model_asset_url)

            options = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(task_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)
            self._hands = None

    @staticmethod
    def _ensure_task_model(task_path: Path, model_url: str) -> None:
        """Ensure the MediaPipe hand_landmarker.task file exists locally."""
        if task_path.exists() and task_path.stat().st_size > 0:
            return
        task_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            print(f"Downloading MediaPipe HandLandmarker model to {task_path}...")
            urllib.request.urlretrieve(model_url, str(task_path))
        except Exception as exc:
            raise RuntimeError(
                f"MediaPipe model missing at {task_path} and auto-download failed ({exc}). "
                f"Download {model_url} manually and save it to {task_path}."
            ) from exc

    def detect(self, frame: np.ndarray) -> Optional[HandData]:
        """Run hand landmark detection on a BGR OpenCV frame."""
        if frame is None or frame.size == 0:
            return None

        height, width = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        if self._use_solutions and self._hands is not None:
            rgb_frame.flags.writeable = False
            results = self._hands.process(rgb_frame)
            rgb_frame.flags.writeable = True

            if not results.multi_hand_landmarks:
                return None

            hand_landmarks = results.multi_hand_landmarks[0]
            handedness = "Right"
            confidence = 1.0
            if results.multi_handedness:
                classification = results.multi_handedness[0].classification[0]
                handedness = classification.label
                confidence = float(classification.score)

            landmark_iterable = hand_landmarks.landmark
            raw_landmarks = hand_landmarks
        else:
            if self._landmarker is None:
                return None

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb_frame),
            )
            now_ms = int(time.monotonic() * 1000)
            timestamp_ms = max(now_ms, self._last_timestamp_ms + 1)
            self._last_timestamp_ms = timestamp_ms

            results = self._landmarker.detect_for_video(mp_image, timestamp_ms)
            if not results.hand_landmarks:
                return None

            hand_landmarks = results.hand_landmarks[0]
            handedness = "Right"
            confidence = 1.0
            if results.handedness and results.handedness[0]:
                cat = results.handedness[0][0]
                handedness = cat.category_name or cat.display_name or "Right"
                confidence = float(cat.score if cat.score is not None else 1.0)

            landmark_iterable = hand_landmarks
            raw_landmarks = hand_landmarks

        pixel_landmarks: List[Tuple[int, int]] = []
        normalized_landmarks: List[Tuple[float, float, float]] = []

        for lm in landmark_iterable:
            px = min(max(int(lm.x * width), 0), width - 1)
            py = min(max(int(lm.y * height), 0), height - 1)
            pixel_landmarks.append((px, py))
            normalized_landmarks.append((float(lm.x), float(lm.y), float(lm.z)))

        return HandData(
            pixel_landmarks=pixel_landmarks,
            normalized_landmarks=normalized_landmarks,
            handedness=handedness,
            confidence=confidence,
            raw_landmarks=raw_landmarks,
        )

    def draw_landmarks(
        self, frame: np.ndarray, hand_data: Optional[HandData]
    ) -> np.ndarray:
        """Draw the 21 hand landmarks and bone connections onto a BGR frame."""
        if hand_data is None or hand_data.raw_landmarks is None:
            return frame

        if self._use_solutions:
            self._mp_draw.draw_landmarks(
                frame,
                hand_data.raw_landmarks,
                self._mp_hands.HAND_CONNECTIONS,
                self._mp_styles.get_default_hand_landmarks_style(),
                self._mp_styles.get_default_hand_connections_style(),
            )
        elif self._vision is not None:
            self._vision.drawing_utils.draw_landmarks(
                frame,
                hand_data.raw_landmarks,
                self._vision.HandLandmarksConnections.HAND_CONNECTIONS,
                self._vision.drawing_styles.get_default_hand_landmarks_style(),
                self._vision.drawing_styles.get_default_hand_connections_style(),
            )
        return frame

    def close(self) -> None:
        """Release MediaPipe resources safely."""
        if self._hands is not None:
            self._hands.close()
            self._hands = None
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
