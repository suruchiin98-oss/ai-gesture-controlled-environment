"""Unit tests for RandomForest ML training helper."""

from __future__ import annotations

import csv
from pathlib import Path

from ml.train_model import train_model_with_report


def test_train_model_with_report_creates_model(tmp_path: Path) -> None:
    csv_path = tmp_path / "gestures.csv"
    model_path = tmp_path / "gesture_model.pkl"

    header = ["label"] + [f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for _ in range(10):
            writer.writerow(["thumb_up"] + [0.1] * 63)
            writer.writerow(["thumb_down"] + [-0.1] * 63)

    ok, report = train_model_with_report(csv_path=csv_path, model_path=model_path)
    assert ok is True
    assert model_path.exists()
    assert "Test Accuracy:" in report
    assert "Confusion Matrix:" in report
