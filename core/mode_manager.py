"""Operating mode manager (MOUSE, MEDIA, PRESENTATION) and global safety lock."""

from __future__ import annotations

from typing import Any, Dict, List, Optional


class ModeManager:
    """Tracks the active operating mode, safety lock state, and gesture mappings."""

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialize mode order, default mode, and gesture mappings from config.json."""
        modes_cfg = config.get("modes", {})
        self.mode_order: List[str] = list(
            modes_cfg.get("order", ["MOUSE", "MEDIA", "PRESENTATION"])
        )
        default_mode = modes_cfg.get("default_mode", "MOUSE")
        self._current_mode: str = (
            default_mode if default_mode in self.mode_order else self.mode_order[0]
        )
        self._safety_locked: bool = False

        mappings = config.get("gesture_mappings", {})
        self._global_mappings: Dict[str, str] = dict(mappings.get("GLOBAL", {}))
        self._mode_mappings: Dict[str, Dict[str, str]] = {
            mode: dict(mappings.get(mode, {})) for mode in self.mode_order
        }

    @property
    def current_mode(self) -> str:
        """Return the active mode name (MOUSE, MEDIA, or PRESENTATION)."""
        return self._current_mode

    @property
    def safety_locked(self) -> bool:
        """Return True when the global safety lock is engaged."""
        return self._safety_locked

    def set_mode(self, mode: str) -> bool:
        """Switch directly to a named mode if valid."""
        upper = mode.upper()
        if upper in self.mode_order:
            self._current_mode = upper
            return True
        return False

    def cycle_mode(self) -> str:
        """Advance to the next mode in MOUSE -> MEDIA -> PRESENTATION order."""
        idx = self.mode_order.index(self._current_mode)
        next_idx = (idx + 1) % len(self.mode_order)
        self._current_mode = self.mode_order[next_idx]
        return self._current_mode

    def toggle_safety_lock(self) -> bool:
        """Toggle the global safety lock state and return the new state."""
        self._safety_locked = not self._safety_locked
        return self._safety_locked

    def resolve_action(self, gesture: Optional[str]) -> Optional[str]:
        """Map a stabilized gesture to an action in GLOBAL or current mode.

        When safety_locked is True, only TOGGLE_SAFETY_LOCK can be returned.
        """
        if not gesture:
            return None

        global_action = self._global_mappings.get(gesture)
        if self._safety_locked:
            return global_action if global_action == "TOGGLE_SAFETY_LOCK" else None

        if global_action is not None:
            return global_action

        return self._mode_mappings.get(self._current_mode, {}).get(gesture)

    def get_all_mappings(self) -> Dict[str, Dict[str, str]]:
        """Return a copy of all global and per-mode gesture mappings for UI/docs."""
        result = {"GLOBAL": dict(self._global_mappings)}
        for mode in self.mode_order:
            result[mode] = dict(self._mode_mappings.get(mode, {}))
        return result
