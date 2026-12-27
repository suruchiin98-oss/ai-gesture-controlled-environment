"""Exponential smoothing utilities for jitter-free cursor movement."""

from __future__ import annotations

from typing import Optional, Tuple


class ExponentialSmoother:
    """Applies 2D exponential moving average (EMA) smoothing to coordinates."""

    def __init__(self, alpha: float = 0.35) -> None:
        """Initialize the smoother.

        Args:
            alpha: Smoothing factor in (0, 1]. Higher values respond faster;
                lower values produce smoother motion.
        """
        self._alpha = self._clamp_alpha(alpha)
        self._prev_x: Optional[float] = None
        self._prev_y: Optional[float] = None

    @staticmethod
    def _clamp_alpha(alpha: float) -> float:
        """Clamp alpha to a safe (0.05, 1.0] range."""
        return max(0.05, min(1.0, float(alpha)))

    @property
    def alpha(self) -> float:
        """Return the current smoothing factor."""
        return self._alpha

    @alpha.setter
    def alpha(self, value: float) -> None:
        """Update smoothing factor dynamically (e.g., from GUI slider)."""
        self._alpha = self._clamp_alpha(value)

    def update(self, x: float, y: float) -> Tuple[float, float]:
        """Smooth a raw (x, y) point against the previous smoothed state.

        Args:
            x: Raw X coordinate.
            y: Raw Y coordinate.

        Returns:
            Smoothed (x, y) tuple.
        """
        if self._prev_x is None or self._prev_y is None:
            self._prev_x = float(x)
            self._prev_y = float(y)
        else:
            self._prev_x = self._alpha * float(x) + (1.0 - self._alpha) * self._prev_x
            self._prev_y = self._alpha * float(y) + (1.0 - self._alpha) * self._prev_y

        return self._prev_x, self._prev_y

    def reset(self) -> None:
        """Clear stored previous coordinates (call when hand leaves or mode switches)."""
        self._prev_x = None
        self._prev_y = None
