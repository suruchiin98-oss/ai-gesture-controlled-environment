"""Unit tests for GestureStabilizer hold checks, majority voting, and cooldowns."""

from __future__ import annotations

from core.stabilizer import GestureStabilizer


def test_stabilizer_requires_hold_frames() -> None:
    stab = GestureStabilizer(hold_frames=4, history_size=6, cooldown_sec=1.0)
    for i in range(3):
        res = stab.update("fist", now=float(i) * 0.05)
        assert not res.triggered
        assert res.hold_progress < 1.0

    res = stab.update("fist", now=0.2)
    assert res.triggered is True
    assert res.gesture == "fist"
    assert res.hold_progress == 1.0


def test_stabilizer_cooldown_blocks_rapid_retrigger() -> None:
    stab = GestureStabilizer(hold_frames=2, history_size=4, cooldown_sec=1.0)
    stab.update("open_palm", now=0.0)
    first = stab.update("open_palm", now=0.1)
    assert first.triggered is True

    too_soon = stab.update("open_palm", now=0.5)
    assert too_soon.triggered is False

    after_cd = stab.update("open_palm", now=1.2)
    assert after_cd.triggered is True


def test_stabilizer_continuous_action_does_not_cooldown() -> None:
    stab = GestureStabilizer(hold_frames=2, history_size=4, cooldown_sec=1.0)
    stab.update("index_up", is_continuous=True, now=0.0)
    r1 = stab.update("index_up", is_continuous=True, now=0.03)
    r2 = stab.update("index_up", is_continuous=True, now=0.06)
    assert r1.triggered is True
    assert r2.triggered is True


def test_stabilizer_require_release_prevents_toggle_repeat() -> None:
    stab = GestureStabilizer(hold_frames=2, history_size=4, cooldown_sec=1.0)
    stab.update("fist", require_release=True, now=0.0)
    first = stab.update("fist", require_release=True, now=0.1)
    assert first.triggered is True

    # Holding fist past cooldown must NOT re-trigger until released
    still_held = stab.update("fist", require_release=True, now=2.0)
    assert still_held.triggered is False

    # Release (no hand / other gesture clears majority)
    for t in (2.1, 2.2, 2.3):
        stab.update(None, require_release=True, now=t)

    stab.update("fist", require_release=True, now=2.4)
    stab.update("fist", require_release=True, now=2.5)
    second = stab.update("fist", require_release=True, now=2.6)
    assert second.triggered is True
