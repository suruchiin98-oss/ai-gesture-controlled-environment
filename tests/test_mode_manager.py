"""Unit tests for ModeManager mode cycling, mapping lookup, and safety lock."""

from __future__ import annotations

import json
from pathlib import Path

from core.mode_manager import ModeManager

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"


def _load_mgr() -> ModeManager:
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        return ModeManager(json.load(file))


def test_mode_cycle_order() -> None:
    mgr = _load_mgr()
    assert mgr.current_mode == "MOUSE"
    assert mgr.cycle_mode() == "MEDIA"
    assert mgr.cycle_mode() == "PRESENTATION"
    assert mgr.cycle_mode() == "CANVAS"
    assert mgr.cycle_mode() == "MOUSE"


def test_mode_specific_mapping() -> None:
    mgr = _load_mgr()
    assert mgr.resolve_action("fist") == "REST"
    mgr.set_mode("MEDIA")
    assert mgr.resolve_action("fist") == "MUTE_UNMUTE"
    mgr.set_mode("PRESENTATION")
    assert mgr.resolve_action("fist") == "EXIT_SLIDESHOW"
    mgr.set_mode("CANVAS")
    assert mgr.resolve_action("index_up") == "DRAW"
    assert mgr.resolve_action("two_fingers") == "HOVER"
    assert mgr.resolve_action("thumb_middle_pinch") == "UNDO_STROKE"


def test_safety_lock_blocks_other_actions() -> None:
    mgr = _load_mgr()
    assert mgr.toggle_safety_lock() is True
    assert mgr.resolve_action("index_up") is None
    assert mgr.resolve_action("three_fingers") is None
    assert mgr.resolve_action("safety_lock") == "TOGGLE_SAFETY_LOCK"
    assert mgr.toggle_safety_lock() is False
    assert mgr.resolve_action("index_up") == "MOVE_CURSOR"
