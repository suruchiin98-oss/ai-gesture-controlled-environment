"""Interactive webcam data collector for recording normalized hand landmark samples."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict

import cv2

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.camera import Camera
from core.features import FeatureExtractor
from core.hand_detector import HandDetector

DEFAULT_CSV_PATH = BASE_DIR / "ml" / "data" / "gestures.csv"
CONFIG_PATH = BASE_DIR / "config.json"

KEY_LABELS: Dict[int, str] = {
    ord("1"): "thumb_up",
    ord("2"): "thumb_down",
    ord("3"): "safety_lock",
    ord("4"): "open_palm",
    ord("5"): "fist",
    ord("6"): "three_fingers",
}


def _ensure_csv_header(csv_path: Path) -> None:
    """Create CSV directory and header row if gestures.csv does not exist yet."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists() and csv_path.stat().st_size > 0:
        return

    header = ["label"]
    for idx in range(21):
        header.extend([f"x{idx}", f"y{idx}", f"z{idx}"])

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)


def main() -> int:
    """Run standalone OpenCV sample collector (press 1-6 to record, q/Esc to quit)."""
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = json.load(file)

    cam_cfg = config["camera"]
    hd_cfg = config["hand_detector"]

    camera = Camera(
        camera_index=cam_cfg["index"],
        width=cam_cfg["width"],
        height=cam_cfg["height"],
        fps=cam_cfg["fps"],
        mirror=cam_cfg["mirror"],
    )
    if not camera.start():
        print(f"[ERROR] {camera.error_message}", file=sys.stderr)
        return 1

    detector = HandDetector(
        max_num_hands=hd_cfg["max_num_hands"],
        min_detection_confidence=hd_cfg["min_detection_confidence"],
        min_tracking_confidence=hd_cfg["min_tracking_confidence"],
        model_complexity=hd_cfg["model_complexity"],
        model_asset_path=BASE_DIR / hd_cfg.get("model_asset_path", "models/hand_landmarker.task"),
        model_asset_url=hd_cfg.get(
            "model_asset_url",
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        ),
    )
    extractor = FeatureExtractor()

    _ensure_csv_header(DEFAULT_CSV_PATH)
    counts: Dict[str, int] = {label: 0 for label in KEY_LABELS.values()}
    last_saved_msg = "Press 1-6 to save sample | q/Esc to quit"

    try:
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue

            hand_data = detector.detect(frame)
            detector.draw_landmarks(frame, hand_data)

            # Draw instructions banner.
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 80), (20, 20, 20), -1)
            cv2.putText(
                frame,
                "1:thumb_up  2:thumb_down  3:safety_lock  4:open_palm  5:fist  6:3_fingers",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (220, 220, 220),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                last_saved_msg,
                (10, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 230, 150),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("ML Gesture Data Collector", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

            if key in KEY_LABELS:
                label = KEY_LABELS[key]
                if hand_data is None:
                    last_saved_msg = f"No hand visible - cannot record '{label}'"
                else:
                    features = extractor.extract(hand_data)
                    row = [label] + features.normalized_landmarks_vector
                    with DEFAULT_CSV_PATH.open("a", newline="", encoding="utf-8") as file:
                        csv.writer(file).writerow(row)
                    counts[label] += 1
                    last_saved_msg = f"Saved '{label}' (session total: {counts[label]})"
    finally:
        detector.close()
        camera.release()
        cv2.destroyAllWindows()

    print(f"Data saved to {DEFAULT_CSV_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
