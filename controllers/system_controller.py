"""Platform-aware system controller for volume, brightness, and media keys."""

from __future__ import annotations

import platform
import subprocess
from typing import Any, Dict, Optional

import pyautogui


class SystemController:
    """Controls OS volume, display brightness (optional), and media playback."""

    # macOS NX media & brightness key codes
    _MAC_NX_KEYTYPE_BRIGHTNESS_UP = 2
    _MAC_NX_KEYTYPE_BRIGHTNESS_DOWN = 3
    _MAC_NX_KEYTYPE_PLAY = 16
    _MAC_NX_KEYTYPE_NEXT = 17
    _MAC_NX_KEYTYPE_PREVIOUS = 18

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialize platform-specific volume, media, and optional brightness backends."""
        self.os_name = platform.system()
        media_cfg = config.get("media", {})

        self.volume_pinch_min = float(media_cfg.get("volume_pinch_min", 0.15))
        self.volume_pinch_max = float(media_cfg.get("volume_pinch_max", 1.2))
        self.brightness_pinch_min = float(media_cfg.get("brightness_pinch_min", 0.15))
        self.brightness_pinch_max = float(media_cfg.get("brightness_pinch_max", 1.2))

        self._last_volume_pct: Optional[int] = None
        self._last_brightness_pct: Optional[int] = None
        self._last_brightness_step: Optional[int] = None
        self._windows_volume = None

        self.brightness_available = False
        self.brightness_status_message = ""
        self._sbc = None
        self._mac_brightness_keys = False
        self._mac_display_set = None
        self._mac_display_id = None

        if self.os_name == "Windows":
            self._init_windows_volume()

        self._init_brightness()

    @staticmethod
    def has_macos_accessibility() -> bool:
        """Return True on non-macOS or when macOS Accessibility permission is granted."""
        if platform.system() != "Darwin":
            return True
        try:
            import ctypes

            app_services = ctypes.CDLL(
                "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
            )
            app_services.AXIsProcessTrusted.restype = ctypes.c_bool
            return bool(app_services.AXIsProcessTrusted())
        except Exception:
            return True

    @staticmethod
    def request_macos_accessibility() -> bool:
        """Trigger the native macOS Accessibility permission prompt if not yet trusted."""
        if platform.system() != "Darwin":
            return True
        try:
            import ApplicationServices

            options = {ApplicationServices.kAXTrustedCheckOptionPrompt: True}
            return bool(ApplicationServices.AXIsProcessTrustedWithOptions(options))
        except Exception:
            return SystemController.has_macos_accessibility()

    def _init_windows_volume(self) -> None:
        """Lazy-load pycaw/comtypes only when running on Windows."""
        try:
            from ctypes import POINTER, cast

            from comtypes import CLSCTX_ALL
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

            devices = AudioUtilities.GetSpeakers()
            interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            self._windows_volume = cast(interface, POINTER(IAudioEndpointVolume))
        except Exception:
            self._windows_volume = None

    def _init_brightness(self) -> None:
        """Initialize macOS DisplayServices/brightness keys or screen-brightness-control."""
        if self.os_name == "Darwin":
            try:
                import ctypes

                import Quartz

                ds = ctypes.CDLL(
                    "/System/Library/PrivateFrameworks/DisplayServices.framework/DisplayServices"
                )
                get_fn = ds.DisplayServicesGetBrightness
                get_fn.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)]
                get_fn.restype = ctypes.c_int

                set_fn = ds.DisplayServicesSetBrightness
                set_fn.argtypes = [ctypes.c_uint32, ctypes.c_float]
                set_fn.restype = ctypes.c_int

                display_id = Quartz.CGMainDisplayID()
                current = ctypes.c_float()
                if get_fn(display_id, ctypes.byref(current)) == 0:
                    self._mac_display_set = set_fn
                    self._mac_display_id = display_id
                    self.brightness_available = True
                    self.brightness_status_message = (
                        "Brightness control ready (macOS DisplayServices)."
                    )
                    return
            except Exception:
                self._mac_display_set = None
                self._mac_display_id = None

            try:
                import AppKit  # noqa: F401
                import Quartz  # noqa: F401

                self._mac_brightness_keys = True
                self.brightness_available = True
                self.brightness_status_message = (
                    "Brightness control ready (macOS brightness keys)."
                )
                return
            except Exception:
                self._mac_brightness_keys = False

        try:
            import screen_brightness_control as sbc

            current = sbc.get_brightness(display=0)
            if current is None or (isinstance(current, list) and len(current) == 0):
                raise RuntimeError("No controllable display returned.")
            self._sbc = sbc
            self.brightness_available = True
            self.brightness_status_message = "Brightness control ready."
        except Exception as exc:
            self._sbc = None
            self.brightness_available = False
            self.brightness_status_message = (
                f"Brightness control unsupported on this machine ({exc}); feature disabled."
            )

    @staticmethod
    def _pinch_to_percent(pinch_dist: float, min_d: float, max_d: float) -> int:
        """Map a normalized pinch distance into an integer [0, 100] percentage."""
        span = max(max_d - min_d, 1e-4)
        ratio = (pinch_dist - min_d) / span
        clamped = max(0.0, min(1.0, ratio))
        return int(round(clamped * 100))

    @staticmethod
    def _run_osascript(script: str) -> Optional[str]:
        """Run an AppleScript snippet safely and return stdout or None on error."""
        try:
            result = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if result.returncode == 0:
                return result.stdout.strip()
        except Exception:
            pass
        return None

    def set_volume_from_pinch(self, pinch_distance: float) -> Optional[int]:
        """Set OS master output volume [0..100] mapped from pinch distance."""
        percent = self._pinch_to_percent(
            pinch_distance, self.volume_pinch_min, self.volume_pinch_max
        )
        if self._last_volume_pct is not None and abs(percent - self._last_volume_pct) < 2:
            return self._last_volume_pct

        if self.os_name == "Darwin":
            self._run_osascript(f"set volume output volume {percent}")
            self._last_volume_pct = percent
            return percent

        if self.os_name == "Windows" and self._windows_volume is not None:
            try:
                self._windows_volume.SetMasterVolumeLevelScalar(percent / 100.0, None)
                self._last_volume_pct = percent
                return percent
            except Exception:
                return None

        if self.os_name == "Linux":
            try:
                subprocess.run(
                    ["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{percent}%"],
                    capture_output=True,
                    timeout=1.5,
                    check=False,
                )
                self._last_volume_pct = percent
                return percent
            except Exception:
                return None

        return None

    def toggle_mute(self) -> bool:
        """Toggle OS master audio mute state."""
        if self.os_name == "Darwin":
            self._run_osascript(
                "set volume output muted not (output muted of (get volume settings))"
            )
            return True

        if self.os_name == "Windows" and self._windows_volume is not None:
            try:
                current = self._windows_volume.GetMute()
                self._windows_volume.SetMute(0 if current else 1, None)
                return True
            except Exception:
                return False

        try:
            pyautogui.press("volumemute")
            return True
        except Exception:
            return False

    def set_brightness_from_pinch(self, pinch_distance: float) -> Optional[int]:
        """Set display brightness [0..100] if supported, else fail safely."""
        if not self.brightness_available:
            return None

        percent = self._pinch_to_percent(
            pinch_distance, self.brightness_pinch_min, self.brightness_pinch_max
        )
        if (
            self._last_brightness_pct is not None
            and abs(percent - self._last_brightness_pct) < 3
        ):
            return self._last_brightness_pct

        try:
            if self._mac_display_set is not None and self._mac_display_id is not None:
                import ctypes

                rc = self._mac_display_set(
                    self._mac_display_id, ctypes.c_float(percent / 100.0)
                )
                if rc == 0:
                    self._last_brightness_pct = percent
                    return percent
            if self._mac_brightness_keys:
                target_step = int(round((percent / 100.0) * 16))
                if self._last_brightness_step is None:
                    self._last_brightness_step = target_step
                    self._last_brightness_pct = percent
                    return percent
                diff = target_step - self._last_brightness_step
                steps = min(2, abs(diff))
                for _ in range(steps):
                    if diff > 0:
                        self._post_mac_media_key(self._MAC_NX_KEYTYPE_BRIGHTNESS_UP)
                        self._last_brightness_step += 1
                    else:
                        self._post_mac_media_key(self._MAC_NX_KEYTYPE_BRIGHTNESS_DOWN)
                        self._last_brightness_step -= 1
                self._last_brightness_pct = int(
                    round((self._last_brightness_step / 16.0) * 100)
                )
                return self._last_brightness_pct
            if self._sbc is not None:
                self._sbc.set_brightness(percent, display=0)
                self._last_brightness_pct = percent
                return percent
            return None
        except Exception as exc:
            self.brightness_available = False
            self._mac_display_set = None
            self._mac_brightness_keys = False
            self._sbc = None
            self.brightness_status_message = (
                f"Brightness control disabled after error ({exc})."
            )
            return None

    def _post_mac_media_key(self, key_code: int) -> bool:
        """Post a macOS system media key event via pyobjc (AppKit + Quartz)."""
        try:
            import AppKit
            import Quartz

            for key_state in (0xA, 0xB):  # 0xA = key down, 0xB = key up
                flags = key_state << 8
                data1 = (key_code << 16) | flags
                event = AppKit.NSEvent.otherEventWithType_location_modifierFlags_timestamp_windowNumber_context_subtype_data1_data2_(
                    14,  # NSEventTypeSystemDefined
                    (0, 0),
                    flags,
                    0,
                    0,
                    None,
                    8,  # NX_SUBTYPE_AUX_CONTROL_BUTTONS
                    data1,
                    -1,
                )
                Quartz.CGEventPost(Quartz.kCGHIDEventTap, event.CGEvent())
            return True
        except Exception:
            return False

    def _osascript_media_fallback(self, command: str) -> bool:
        """Fallback media control for Spotify or Apple Music via osascript."""
        script = (
            'if application "Spotify" is running then\n'
            f'  tell application "Spotify" to {command}\n'
            'else if application "Music" is running then\n'
            f'  tell application "Music" to {command}\n'
            "end if"
        )
        return self._run_osascript(script) is not None

    def play_pause(self) -> bool:
        """Toggle media play/pause across platforms."""
        if self.os_name == "Darwin":
            if self._post_mac_media_key(self._MAC_NX_KEYTYPE_PLAY):
                return True
            return self._osascript_media_fallback("playpause")

        try:
            pyautogui.press("playpause")
            return True
        except Exception:
            return False

    def next_track(self) -> bool:
        """Skip to the next media track."""
        if self.os_name == "Darwin":
            if self._post_mac_media_key(self._MAC_NX_KEYTYPE_NEXT):
                return True
            return self._osascript_media_fallback("next track")

        try:
            pyautogui.press("nexttrack")
            return True
        except Exception:
            return False

    def previous_track(self) -> bool:
        """Return to the previous media track."""
        if self.os_name == "Darwin":
            if self._post_mac_media_key(self._MAC_NX_KEYTYPE_PREVIOUS):
                return True
            return self._osascript_media_fallback("previous track")

        try:
            pyautogui.press("prevtrack")
            return True
        except Exception:
            return False
