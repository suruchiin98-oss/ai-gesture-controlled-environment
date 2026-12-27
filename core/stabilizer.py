"""Gesture stabilization: majority voting, hold-frame checks, and cooldown timers."""

from __future__ import annotations

import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional


@dataclass
class StabilizedResult:
    """Output of the gesture stabilizer for one frame."""

    gesture: Optional[str]
    triggered: bool
    hold_progress: float


class GestureStabilizer:
    """Eliminates single-frame flicker and prevents accidental repeated triggers."""

    def __init__(
        self,
        hold_frames: int = 6,
        history_size: int = 8,
        cooldown_sec: float = 1.0,
    ) -> None:
        """Initialize stabilizer parameters.

        Args:
            hold_frames: Minimum consecutive frames before a gesture is accepted.
            history_size: Window size for majority-vote smoothing.
            cooldown_sec: Minimum seconds between repeated one-shot triggers.
        """
        self.hold_frames = max(1, int(hold_frames))
        self.history_size = max(self.hold_frames, int(history_size))
        self.cooldown_sec = max(0.0, float(cooldown_sec))

        self._history: Deque[Optional[str]] = deque(maxlen=self.history_size)
        self._current_gesture: Optional[str] = None
        self._consecutive_count = 0
        self._hold_start_time = 0.0
        self._last_trigger_times: Dict[str, float] = {}
        self._awaiting_release: Optional[str] = None

    def reset(self) -> None:
        """Reset smoothing window and hold counters."""
        self._history.clear()
        self._current_gesture = None
        self._consecutive_count = 0
        self._hold_start_time = 0.0
        self._awaiting_release = None

    def update(
        self,
        raw_gesture: Optional[str],
        required_hold_sec: float = 0.0,
        is_continuous: bool = False,
        custom_cooldown_sec: Optional[float] = None,
        require_release: bool = False,
        now: Optional[float] = None,
    ) -> StabilizedResult:
        """Process one frame's raw gesture and decide whether it is stable & ready.

        Args:
            raw_gesture: Predicted gesture label for the current frame (or None).
            required_hold_sec: Optional time hold requirement (e.g. 1.0s or 1.5s).
            is_continuous: True for continuous actions (cursor, scroll, volume slider).
            custom_cooldown_sec: Override default cooldown for a specific action.
            now: Optional monotonic timestamp (useful for deterministic unit tests).

        Returns:
            StabilizedResult with stabilized gesture, trigger flag, and progress [0, 1].
        """
        timestamp = time.monotonic() if now is None else now
        self._history.append(raw_gesture)

        # Swipes are transient motion events — allow immediate one-shot stabilization.
        if raw_gesture in ("swipe_left", "swipe_right"):
            cooldown = (
                self.cooldown_sec if custom_cooldown_sec is None else custom_cooldown_sec
            )
            last_time = self._last_trigger_times.get(raw_gesture, -1e9)
            if timestamp - last_time >= cooldown:
                self._last_trigger_times[raw_gesture] = timestamp
                return StabilizedResult(gesture=raw_gesture, triggered=True, hold_progress=1.0)
            return StabilizedResult(gesture=raw_gesture, triggered=False, hold_progress=0.0)

        # Majority vote over the recent history window.
        valid_votes = [g for g in self._history if g is not None]
        if not valid_votes:
            self._current_gesture = None
            self._consecutive_count = 0
            self._hold_start_time = 0.0
            self._awaiting_release = None
            return StabilizedResult(gesture=None, triggered=False, hold_progress=0.0)

        winner, count = Counter(valid_votes).most_common(1)[0]
        if count < max(1, len(self._history) // 2):
            self._current_gesture = None
            self._consecutive_count = 0
            self._hold_start_time = 0.0
            self._awaiting_release = None
            return StabilizedResult(gesture=None, triggered=False, hold_progress=0.0)

        if self._awaiting_release is not None and winner != self._awaiting_release:
            self._awaiting_release = None

        if winner == self._current_gesture:
            self._consecutive_count += 1
        else:
            self._current_gesture = winner
            self._consecutive_count = 1
            self._hold_start_time = timestamp

        if require_release and self._awaiting_release == winner:
            return StabilizedResult(gesture=winner, triggered=False, hold_progress=1.0)

        frame_progress = min(1.0, self._consecutive_count / float(self.hold_frames))
        elapsed_hold = max(0.0, timestamp - self._hold_start_time)

        if required_hold_sec > 0.0:
            time_progress = min(1.0, elapsed_hold / required_hold_sec)
            hold_progress = min(frame_progress, time_progress)
            hold_satisfied = (
                self._consecutive_count >= self.hold_frames
                and elapsed_hold >= required_hold_sec
            )
        else:
            hold_progress = frame_progress
            hold_satisfied = self._consecutive_count >= self.hold_frames

        if not hold_satisfied:
            return StabilizedResult(
                gesture=winner, triggered=False, hold_progress=hold_progress
            )

        cooldown = (
            0.0
            if is_continuous and custom_cooldown_sec is None
            else (self.cooldown_sec if custom_cooldown_sec is None else custom_cooldown_sec)
        )

        if is_continuous and cooldown <= 0.0:
            return StabilizedResult(gesture=winner, triggered=True, hold_progress=1.0)

        last_time = self._last_trigger_times.get(winner, -1e9)
        if timestamp - last_time >= cooldown:
            self._last_trigger_times[winner] = timestamp
            if require_release:
                self._awaiting_release = winner
            if required_hold_sec > 0.0:
                # Require releasing or holding again after firing a timed gesture.
                self._hold_start_time = timestamp
            return StabilizedResult(gesture=winner, triggered=True, hold_progress=1.0)

        return StabilizedResult(gesture=winner, triggered=False, hold_progress=hold_progress)
