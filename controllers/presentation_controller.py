"""Presentation controller for slide navigation and slideshow start/exit."""

from __future__ import annotations

import pyautogui


class PresentationController:
    """Sends keyboard shortcuts for PowerPoint, Keynote, Google Slides, and PDFs."""

    @staticmethod
    def next_slide() -> None:
        """Advance to the next slide (Right arrow)."""
        pyautogui.press("right")

    @staticmethod
    def previous_slide() -> None:
        """Go back to the previous slide (Left arrow)."""
        pyautogui.press("left")

    @staticmethod
    def start_slideshow() -> None:
        """Start slideshow mode (F5)."""
        pyautogui.press("f5")

    @staticmethod
    def exit_slideshow() -> None:
        """Exit slideshow mode (Esc)."""
        pyautogui.press("esc")
