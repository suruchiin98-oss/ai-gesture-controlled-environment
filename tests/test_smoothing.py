"""Unit tests for ExponentialSmoother."""

from __future__ import annotations

from utils.smoothing import ExponentialSmoother


def test_smoother_initial_point_and_convergence() -> None:
    smoother = ExponentialSmoother(alpha=0.5)
    assert smoother.update(100.0, 200.0) == (100.0, 200.0)

    x1, y1 = smoother.update(200.0, 400.0)
    assert x1 == 150.0
    assert y1 == 300.0

    smoother.reset()
    assert smoother.update(10.0, 20.0) == (10.0, 20.0)


def test_smoother_clamps_alpha() -> None:
    smoother = ExponentialSmoother(alpha=2.5)
    assert smoother.alpha == 1.0
    smoother.alpha = -1.0
    assert smoother.alpha == 0.05
