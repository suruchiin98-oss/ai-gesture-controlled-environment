"""Train and evaluate a RandomForest gesture classifier from gestures.csv."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CSV_PATH = BASE_DIR / "ml" / "data" / "gestures.csv"
DEFAULT_MODEL_PATH = BASE_DIR / "ml" / "gesture_model.pkl"


def train_model_with_report(
    csv_path: Path = DEFAULT_CSV_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> Tuple[bool, str]:
    """Train RandomForestClassifier on gestures.csv and return (success, report_text)."""
    if not csv_path.exists():
        return (
            False,
            f"Dataset not found at {csv_path}. Collect samples first.",
        )

    df = pd.read_csv(csv_path)
    if df.empty or "label" not in df.columns:
        return False, "Dataset is empty or missing 'label' column."

    class_counts = df["label"].value_counts()
    lines = ["Samples per gesture class:", class_counts.to_string(), ""]

    if len(class_counts) < 2 or len(df) < 10:
        lines.append("Need at least 2 gesture classes and 10+ total samples to train.")
        return False, "\n".join(lines)

    X = df.drop(columns=["label"]).values
    y = df["label"].values

    stratify_y = y if int(class_counts.min()) >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify_y
    )

    clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    lines.append(f"Test Accuracy: {acc:.4f} ({acc * 100:.2f}%)\n")
    lines.append("Classification Report (Precision / Recall / F1):")
    lines.append(classification_report(y_test, y_pred, zero_division=0))
    lines.append("Confusion Matrix:")
    lines.append(str(confusion_matrix(y_test, y_pred, labels=clf.classes_)))
    lines.append(f"Classes order: {list(clf.classes_)}")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, model_path)
    lines.append(f"\nSaved trained model to {model_path}")
    return True, "\n".join(lines)


def train_and_evaluate(
    csv_path: Path = DEFAULT_CSV_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> int:
    """CLI entry point wrapping train_model_with_report."""
    ok, report = train_model_with_report(csv_path=csv_path, model_path=model_path)
    stream = sys.stdout if ok else sys.stderr
    print(report, file=stream)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(train_and_evaluate())
