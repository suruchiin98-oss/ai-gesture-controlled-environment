"""Entry point for AI Gesture Controlled Environment."""

from __future__ import annotations

import json
import multiprocessing
from pathlib import Path
from typing import Any, Dict

from ui.app_gui import GestureControlApp
from utils.paths import get_data_dir, get_resource_dir

BASE_DIR = get_resource_dir()
DATA_DIR = get_data_dir()
CONFIG_PATH = BASE_DIR / "config.json"


def load_config(path: Path = CONFIG_PATH) -> Dict[str, Any]:
    """Load application settings and gesture mappings from config.json."""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main() -> int:
    """Launch the CustomTkinter desktop application."""
    multiprocessing.freeze_support()
    config = load_config()
    app = GestureControlApp(config=config, base_dir=BASE_DIR, data_dir=DATA_DIR)
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
