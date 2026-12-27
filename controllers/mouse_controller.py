"""Virtual mouse controller mapping camera active-box coordinates to screen actions."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import pyautogui

from utils.smoothing import ExponentialSmoother


class MouseController:
    """Maps normalized hand coordinates to smooth cursor movement, clicks, drag, and scroll."""

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialize mouse bounds, smoothing, and PyAutoGUI safety settings."""
        mouse_cfg = config.get("mouse", {})
        box = mouse_cfg.get("active_box", {})

        self.x_min = float(box.get("x_min", 0.15))
        self.y_min = float(box.get("y_min", 0.15))
        self.x_max = float(box.get("x_max", 0.85))
        self.y_max = float(box.get("y_max", 0.85))

        self.sensitivity = float(mouse_cfg.get("sensitivity", 1.0))
        self.scroll_speed = float(mouse_cfg.get("scroll_speed", 40))

        # Disable artificial PyAutoGUI delay for 25+ FPS responsiveness; keep FAILSAFE on.
        pyautogui.PAUSE = 0
        pyautogui.FAILSAFE = bool(mouse_cfg.get("failsafe", True))

        try:
            self.screen_width, self.screen_height = pyautogui.size()
        except Exception:
            self.screen_width, self.screen_height = 1920, 1080

        self.smoother = ExponentialSmoother(
            alpha=float(mouse_cfg.get("smoothing_alpha", 0.35))
        )
        self._is_dragging = False
        self._prev_scroll_y: Optional[float] = None
        self._right_click_ready = True

    @property
    def is_dragging(self) -> bool:
        """Return True while left mouse button is held down for dragging."""
        return self._is_dragging

    def update_settings(
        self, sensitivity: Optional[float] = None, smoothing_alpha: Optional[float] = None
    ) -> None:
        """Update sensitivity or smoothing dynamically from the GUI."""
        if sensitivity is not None:
            self.sensitivity = max(0.3, min(2.5, float(sensitivity)))
        if smoothing_alpha is not None:
            self.smoother.alpha = smoothing_alpha

    def _map_to_screen(self, norm_x: float, norm_y: float) -> Tuple[float, float]:
        """Map normalized fingertip coordinates inside active box to screen pixels."""
        box_w = max(self.x_max - self.x_min, 1e-4)
        box_h = max(self.y_max - self.y_min, 1e-4)

        rel_x = (norm_x - self.x_min) / box_w
        rel_y = (norm_y - self.y_min) / box_h

        # Apply sensitivity around the center (0.5, 0.5) of the active box.
        scaled_x = 0.5 + (rel_x - 0.5) * self.sensitivity
        scaled_y = 0.5 + (rel_y - 0.5) * self.sensitivity

        clamped_x = max(0.0, min(1.0, scaled_x))
        clamped_y = max(0.0, min(1.0, scaled_y))

        px = clamped_x * max(1, self.screen_width - 1)
        py = clamped_y * max(1, self.screen_height - 1)
        return px, py

    def move_cursor(self, norm_x: float, norm_y: float) -> Tuple[int, int]:
        """Smoothly move the OS cursor to the mapped fingertip location."""
        raw_x, raw_y = self._map_to_screen(norm_x, norm_y)
        smooth_x, smooth_y = self.smoother.update(raw_x, raw_y)
        ix = int(round(smooth_x))
        iy = int(round(smooth_y))
        pyautogui.moveTo(ix, iy)
        return ix, iy

    def start_or_continue_drag(self, norm_x: float, norm_y: float) -> str:
        """Press left button on pinch start and drag cursor while held."""
        if not self._is_dragging:
            pyautogui.mouseDown(button="left")
            self._is_dragging = True
            self.move_cursor(norm_x, norm_y)
            return "Left Click / Drag Start"
        self.move_cursor(norm_x, norm_y)
        return "Dragging"

    def release_drag(self) -> None:
        """Release held left mouse button safely if currently dragging."""
        if self._is_dragging:
            try:
                pyautogui.mouseUp(button="left")
            finally:
                self._is_dragging = False

    def right_click(self) -> None:
        """Trigger a single right mouse click."""
        self.release_drag()
        pyautogui.rightClick()

    def scroll(self, norm_y: float) -> int:
        """Scroll vertically based on vertical movement of two fingers."""
        self.release_drag()
        if self._prev_scroll_y is None:
            self._prev_scroll_y = norm_y
            return 0

        dy = norm_y - self._prev_scroll_y
        self._prev_scroll_y = norm_y

        if abs(dy) < 0.004:
            return 0

        # Moving hand up (negative dy) scrolls up (+); down scrolls down (-).
        clicks = int(round(-dy * self.scroll_speed * 2.5))
        if clicks != 0:
            pyautogui.scroll(clicks)
        return clicks

    def reset_scroll(self) -> None:
        """Clear previous scroll baseline when leaving scroll gesture."""
        self._prev_scroll_y = None

    def rest(self) -> None:
        """Stop cursor movement and release any active drag or scroll state."""
        self.release_drag()
        self.reset_scroll()
        self.smoother.reset()
