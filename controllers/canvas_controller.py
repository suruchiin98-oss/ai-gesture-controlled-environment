"""Air-drawing whiteboard controller for meetings, diagrams, and code explanations."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from utils.smoothing import ExponentialSmoother


@dataclass
class Stroke:
    """Single continuous pen stroke on the Air Canvas."""

    points: List[Tuple[int, int]] = field(default_factory=list)
    color_index: int = 0
    thickness: int = 5


class CanvasController:
    """Manages smooth air-writing strokes, colors, undo/clear, and PNG export."""

    # BGR palette tuples; index 4 adapts to dark/light board background.
    PALETTE: List[Tuple[str, Optional[Tuple[int, int, int]]]] = [
        ("Cyan", (255, 220, 60)),
        ("Yellow", (60, 230, 255)),
        ("Green", (100, 235, 120)),
        ("Red", (90, 90, 255)),
        ("Classic", None),
    ]

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialize Air Canvas dimensions, active box, and smoothing."""
        canvas_cfg = config.get("canvas", {})
        box = config.get("mouse", {}).get("active_box", {})

        self.width = int(canvas_cfg.get("width", 960))
        self.height = int(canvas_cfg.get("height", 540))
        self.brush_size = int(canvas_cfg.get("brush_size", 5))
        self.dark_mode = bool(canvas_cfg.get("dark_mode", True))
        self.save_dir_rel = str(canvas_cfg.get("save_dir", "data/drawings"))

        self.x_min = float(box.get("x_min", 0.15))
        self.y_min = float(box.get("y_min", 0.15))
        self.x_max = float(box.get("x_max", 0.85))
        self.y_max = float(box.get("y_max", 0.85))

        self.smoother = ExponentialSmoother(
            alpha=float(canvas_cfg.get("smoothing_alpha", 0.45))
        )

        self._strokes: List[Stroke] = []
        self._active_stroke: Optional[Stroke] = None
        self._color_index = 0
        self._cursor_pos: Optional[Tuple[int, int]] = None
        self._is_drawing = False

    @property
    def current_color_name(self) -> str:
        """Return the name of the active pen color."""
        return self.PALETTE[self._color_index][0]

    @property
    def stroke_count(self) -> int:
        """Return total completed + active strokes on the board."""
        return len(self._strokes)

    def _resolve_color(self, color_idx: int) -> Tuple[int, int, int]:
        """Return BGR tuple for a palette index, adapting Classic to board theme."""
        _, bgr = self.PALETTE[color_idx % len(self.PALETTE)]
        if bgr is not None:
            return bgr
        return (240, 244, 248) if self.dark_mode else (28, 30, 36)

    def _map_to_canvas(self, norm_x: float, norm_y: float) -> Tuple[int, int]:
        """Map normalized fingertip coords inside the active box to canvas pixels."""
        box_w = max(self.x_max - self.x_min, 1e-4)
        box_h = max(self.y_max - self.y_min, 1e-4)

        rel_x = max(0.0, min(1.0, (norm_x - self.x_min) / box_w))
        rel_y = max(0.0, min(1.0, (norm_y - self.y_min) / box_h))

        raw_x = rel_x * (self.width - 1)
        raw_y = rel_y * (self.height - 1)
        sx, sy = self.smoother.update(raw_x, raw_y)
        return int(round(sx)), int(round(sy))

    def draw_at(self, norm_x: float, norm_y: float) -> Tuple[int, int]:
        """Append a smoothed point to the active stroke (pen down)."""
        pt = self._map_to_canvas(norm_x, norm_y)
        self._cursor_pos = pt
        self._is_drawing = True

        if self._active_stroke is None:
            self._active_stroke = Stroke(
                points=[pt],
                color_index=self._color_index,
                thickness=self.brush_size,
            )
            self._strokes.append(self._active_stroke)
        else:
            last = self._active_stroke.points[-1]
            # Skip sub-2px duplicates to keep stroke list lightweight.
            if abs(pt[0] - last[0]) + abs(pt[1] - last[1]) >= 2:
                self._active_stroke.points.append(pt)

        return pt

    def hover_at(self, norm_x: float, norm_y: float) -> Tuple[int, int]:
        """Move the virtual pointer without drawing (pen up)."""
        if self._active_stroke is not None:
            self._active_stroke = None
        self._is_drawing = False
        pt = self._map_to_canvas(norm_x, norm_y)
        self._cursor_pos = pt
        return pt

    def lift_pen(self) -> None:
        """End current stroke and clear pointer state."""
        self._active_stroke = None
        self._is_drawing = False
        self._cursor_pos = None
        self.smoother.reset()

    def cycle_color(self) -> str:
        """Switch to the next ink color and return its name."""
        self._active_stroke = None
        self._color_index = (self._color_index + 1) % len(self.PALETTE)
        return self.current_color_name

    def set_color_index(self, idx: int) -> str:
        """Select a specific palette color index."""
        self._active_stroke = None
        self._color_index = idx % len(self.PALETTE)
        return self.current_color_name

    def set_brush_size(self, size: int) -> None:
        """Update stroke thickness [2..16]."""
        self.brush_size = max(2, min(16, int(size)))

    def toggle_dark_mode(self) -> bool:
        """Toggle between dark blackboard and light whiteboard."""
        self.dark_mode = not self.dark_mode
        return self.dark_mode

    def undo(self) -> bool:
        """Remove the most recent stroke from the canvas."""
        self._active_stroke = None
        self._is_drawing = False
        if not self._strokes:
            return False
        self._strokes.pop()
        return True

    def clear(self) -> None:
        """Erase all strokes from the canvas."""
        self._active_stroke = None
        self._is_drawing = False
        self._strokes.clear()

    def render_clean_board(self) -> np.ndarray:
        """Render the board background and all strokes without cursor/HUD overlays."""
        bg_color = (24, 26, 32) if self.dark_mode else (248, 249, 250)
        board = np.full((self.height, self.width, 3), bg_color, dtype=np.uint8)

        # Subtle grid dots so aligning flowcharts & code diagrams is easy.
        grid_color = (42, 46, 56) if self.dark_mode else (224, 228, 234)
        for gx in range(40, self.width, 40):
            for gy in range(40, self.height, 40):
                board[gy, gx] = grid_color

        for stroke in self._strokes:
            color = self._resolve_color(stroke.color_index)
            pts = stroke.points
            if len(pts) == 1:
                cv2.circle(
                    board, pts[0], max(1, stroke.thickness // 2), color, -1, cv2.LINE_AA
                )
            elif len(pts) > 1:
                for i in range(1, len(pts)):
                    cv2.line(
                        board,
                        pts[i - 1],
                        pts[i],
                        color,
                        stroke.thickness,
                        cv2.LINE_AA,
                    )
        return board

    def render(
        self,
        pip_frame: Optional[np.ndarray] = None,
        show_hud: bool = True,
    ) -> np.ndarray:
        """Render board with live pointer, status pill, and optional PiP webcam."""
        board = self.render_clean_board()

        # Draw virtual pen / hover pointer.
        if self._cursor_pos is not None:
            color = self._resolve_color(self._color_index)
            radius = max(5, self.brush_size + 2)
            if self._is_drawing:
                cv2.circle(board, self._cursor_pos, radius, color, 2, cv2.LINE_AA)
                cv2.circle(board, self._cursor_pos, 3, color, -1, cv2.LINE_AA)
            else:
                cv2.circle(board, self._cursor_pos, radius + 2, color, 1, cv2.LINE_AA)

        if show_hud:
            pen_state = "DRAWING" if self._is_drawing else "HOVER / READY"
            hud_bg = (36, 40, 48) if self.dark_mode else (230, 234, 240)
            hud_fg = (235, 238, 244) if self.dark_mode else (30, 34, 42)
            cv2.rectangle(board, (12, 12), (370, 46), hud_bg, -1)
            cv2.circle(board, (30, 29), 8, self._resolve_color(self._color_index), -1)
            cv2.putText(
                board,
                f"{self.current_color_name} | {self.brush_size}px | {pen_state}",
                (48, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                hud_fg,
                1,
                cv2.LINE_AA,
            )

        # Optional Picture-in-Picture mini camera in bottom-right corner.
        if pip_frame is not None and pip_frame.size > 0:
            pip_w, pip_h = 200, 150
            mini = cv2.resize(pip_frame, (pip_w, pip_h))
            x1 = self.width - pip_w - 14
            y1 = self.height - pip_h - 14
            cv2.rectangle(
                board,
                (x1 - 2, y1 - 2),
                (x1 + pip_w + 2, y1 + pip_h + 2),
                (90, 180, 255),
                2,
            )
            board[y1 : y1 + pip_h, x1 : x1 + pip_w] = mini

        return board

    def save_png(self, base_dir: Path) -> Path:
        """Save clean whiteboard artwork to disk as a PNG and return its path."""
        out_dir = base_dir / self.save_dir_rel
        out_dir.mkdir(parents=True, exist_ok=True)
        filename = f"whiteboard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        out_path = out_dir / filename
        cv2.imwrite(str(out_path), self.render_clean_board())
        return out_path
