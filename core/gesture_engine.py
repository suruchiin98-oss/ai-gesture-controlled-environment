"""Hybrid gesture recognition engine combining deterministic rules and RandomForest ML."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import joblib
import numpy as np

from core.features import HandFeatures


class GestureEngine:
    """Recognizes continuous/geometric gestures via rules and static poses via ML."""

    ML_POSES = {"thumb_up", "thumb_down", "safety_lock"}

    def __init__(
        self,
        pinch_threshold: float = 0.35,
        ml_confidence_threshold: float = 0.65,
        model_path: str | Path = "ml/gesture_model.pkl",
    ) -> None:
        """Initialize rule thresholds and optionally load the trained ML classifier.

        Args:
            pinch_threshold: Normalized distance below which thumb+finger is a pinch.
            ml_confidence_threshold: Minimum RandomForest probability to accept ML label.
            model_path: Path to saved scikit-learn RandomForest model (.pkl).
        """
        self.pinch_threshold = pinch_threshold
        self.ml_confidence_threshold = ml_confidence_threshold
        self.model_path = Path(model_path)
        self._model = None
        self.reload_model()

    @property
    def has_ml_model(self) -> bool:
        """Return True when a trained scikit-learn model is loaded."""
        return self._model is not None

    def reload_model(self) -> bool:
        """Load or reload the trained RandomForest model from disk if present."""
        if self.model_path.exists():
            try:
                model = joblib.load(self.model_path)
                # Force single-thread inference to avoid joblib/loky overhead in frozen apps.
                if hasattr(model, "n_jobs"):
                    model.n_jobs = 1
                self._model = model
                return True
            except Exception:
                self._model = None
        else:
            self._model = None
        return False

    def _predict_ml(self, features: HandFeatures) -> Optional[Tuple[str, float]]:
        """Run the loaded RandomForest model on normalized 63-D landmark vector."""
        if self._model is None:
            return None

        sample = np.array([features.normalized_landmarks_vector], dtype=np.float32)
        if hasattr(self._model, "predict_proba"):
            probs = self._model.predict_proba(sample)[0]
            best_idx = int(np.argmax(probs))
            confidence = float(probs[best_idx])
            label = str(self._model.classes_[best_idx])
        else:
            label = str(self._model.predict(sample)[0])
            confidence = 1.0

        if confidence >= self.ml_confidence_threshold:
            return label, confidence
        return None

    def recognize(self, features: HandFeatures) -> Tuple[Optional[str], float]:
        """Classify current frame features into (gesture_label, confidence).

        Returns:
            (gesture_label, confidence) or (None, 0.0) when unrecognized/low confidence.
        """
        fs = features.finger_states
        thumb = fs["thumb"]
        index = fs["index"]
        middle = fs["middle"]
        ring = fs["ring"]
        pinky = fs["pinky"]

        # 1. Dynamic swipe gestures take priority over static poses.
        if features.swipe is not None:
            return features.swipe, 0.95

        # 2. Fist checked before pinch so thumb touching curled index doesn't trigger volume/click.
        if not thumb and not index and not middle and not ring and not pinky:
            return "fist", 0.95

        # 3. Index + pinky up (used for brightness pinch in Media mode) before pinch check.
        if index and pinky and not middle and not ring:
            return "index_pinky_up", 0.92

        # 4. Clear vertical thumb_up / thumb_down (with all 4 other fingers curled)
        # checked before pinch so a curled index finger doesn't trigger pinch instead.
        if (
            thumb
            and not index
            and not middle
            and not ring
            and not pinky
            and features.thumb_direction in ("up", "down")
        ):
            ml_result = self._predict_ml(features)
            if ml_result is not None and ml_result[0] in ("thumb_up", "thumb_down"):
                return ml_result
            return (
                "thumb_up" if features.thumb_direction == "up" else "thumb_down",
                0.88,
            )

        # 5. Pinch gestures (rule-based normalized distance).
        if features.pinch_thumb_index < self.pinch_threshold and not (
            middle and ring and pinky
        ):
            return "thumb_index_pinch", 0.92

        if features.pinch_thumb_middle < self.pinch_threshold and not (ring and pinky):
            return "thumb_middle_pinch", 0.90

        # 6. ML classifier for static poses (thumb_up, thumb_down, safety_lock, etc.).
        ml_result = self._predict_ml(features)
        if ml_result is not None and ml_result[0] in self.ML_POSES:
            return ml_result

        # 7. Rule-based static poses.
        if index and not middle and not ring and not pinky and not thumb:
            return "index_up", 0.95

        if thumb and index and not middle and not ring and not pinky:
            return "thumb_index_slider", 0.92

        if index and middle and not ring and not pinky and not thumb:
            return "two_fingers", 0.95

        if index and middle and ring and not pinky and not thumb:
            return "three_fingers", 0.93

        if thumb and index and middle and ring and pinky:
            return "open_palm", 0.95

        # 6. Geometric fallback for ML static poses when model isn't trained yet.
        if thumb and pinky and not index and not middle and not ring:
            return "safety_lock", 0.85

        if thumb and not index and not middle and not ring and not pinky:
            if features.thumb_direction == "up":
                return "thumb_up", 0.85
            if features.thumb_direction == "down":
                return "thumb_down", 0.85

        # Allow any extra custom ML label if confidence is high enough.
        if ml_result is not None:
            return ml_result

        return None, 0.0
