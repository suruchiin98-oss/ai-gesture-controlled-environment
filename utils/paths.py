"""Cross-platform resource and writable data directory helpers for source & PyInstaller builds."""

from __future__ import annotations

import os
import platform
import sys
from pathlib import Path

APP_DIR_NAME = "AIGestureControl"


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller bundle."""
    return bool(getattr(sys, "frozen", False))


def get_resource_dir() -> Path:
    """Return directory containing bundled read-only assets (config, models)."""
    if is_frozen() and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent.parent


def get_data_dir() -> Path:
    """Return a writable directory for logs, recordings, drawings, and custom ML models."""
    if not is_frozen():
        return Path(__file__).resolve().parent.parent

    system = platform.system()
    if system == "Darwin":
        base = Path.home() / "Library" / "Application Support" / APP_DIR_NAME
    elif system == "Windows":
        appdata = os.environ.get("APPDATA")
        base = (Path(appdata) if appdata else Path.home()) / APP_DIR_NAME
    else:
        base = Path.home() / ".local" / "share" / APP_DIR_NAME

    base.mkdir(parents=True, exist_ok=True)
    return base
