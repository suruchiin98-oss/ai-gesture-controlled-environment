"""Unit tests for CanvasController (air-drawing, undo, color cycle, PNG export)."""

from __future__ import annotations

import json
from pathlib import Path

from controllers.canvas_controller import CanvasController

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"


def _make_canvas() -> CanvasController:
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        return CanvasController(json.load(file))


def test_canvas_draw_hover_undo_clear() -> None:
    canvas = _make_canvas()
    canvas.draw_at(0.3, 0.3)
    canvas.draw_at(0.5, 0.5)
    assert canvas.stroke_count == 1

    canvas.hover_at(0.6, 0.6)
    canvas.draw_at(0.7, 0.7)
    assert canvas.stroke_count == 2

    assert canvas.undo() is True
    assert canvas.stroke_count == 1

    canvas.clear()
    assert canvas.stroke_count == 0
    assert canvas.undo() is False


def test_canvas_color_theme_and_save_png(tmp_path: Path) -> None:
    canvas = _make_canvas()
    first = canvas.current_color_name
    second = canvas.cycle_color()
    assert second != first

    assert canvas.toggle_dark_mode() is False
    canvas.draw_at(0.4, 0.4)
    canvas.draw_at(0.6, 0.6)

    out_path = canvas.save_png(tmp_path)
    assert out_path.exists()
    assert out_path.suffix == ".png"
    assert out_path.stat().st_size > 0
