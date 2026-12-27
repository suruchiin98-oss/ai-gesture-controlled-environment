"""Unit tests for platform-aware SystemController (macOS osascript, media keys, optional brightness)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"


def _load_cfg() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def test_macos_volume_uses_osascript_and_brightness_disables_gracefully() -> None:
    cfg = _load_cfg()
    fake_sbc = SimpleNamespace(
        get_brightness=MagicMock(side_effect=RuntimeError("No DDC/CI display"))
    )
    fake_pyautogui = MagicMock()

    with patch.dict(
        sys.modules,
        {
            "screen_brightness_control": fake_sbc,
            "pyautogui": fake_pyautogui,
            "AppKit": None,
            "Quartz": None,
        },
    ), patch("platform.system", return_value="Darwin"), patch(
        "subprocess.run"
    ) as mock_run:
        mock_run.return_value = SimpleNamespace(returncode=0, stdout="")
        from controllers.system_controller import SystemController

        ctrl = SystemController(cfg)
        assert ctrl.os_name == "Darwin"
        assert ctrl.brightness_available is False
        assert "unsupported" in ctrl.brightness_status_message.lower()

        pct = ctrl.set_volume_from_pinch(0.60)
        assert pct == 50
        assert mock_run.called
        cmd = mock_run.call_args[0][0]
        assert cmd[0] == "osascript"
        assert "set volume output volume 50" in cmd[2]

        # Brightness disabled must return None without crashing.
        assert ctrl.set_brightness_from_pinch(0.5) is None


def test_macos_media_falls_back_to_osascript_when_pyobjc_missing() -> None:
    cfg = _load_cfg()
    fake_sbc = SimpleNamespace(get_brightness=MagicMock(return_value=[50]))
    fake_pyautogui = MagicMock()

    with patch.dict(
        sys.modules,
        {
            "screen_brightness_control": fake_sbc,
            "pyautogui": fake_pyautogui,
            "AppKit": None,
            "Quartz": None,
        },
    ), patch("platform.system", return_value="Darwin"), patch(
        "subprocess.run"
    ) as mock_run:
        mock_run.return_value = SimpleNamespace(returncode=0, stdout="")
        from controllers.system_controller import SystemController

        ctrl = SystemController(cfg)
        assert ctrl.play_pause() is True
        cmd = mock_run.call_args[0][0]
        assert cmd[0] == "osascript"
        assert "playpause" in cmd[2]


def test_macos_brightness_uses_nx_brightness_keys() -> None:
    cfg = _load_cfg()
    fake_appkit = SimpleNamespace(
        NSEvent=SimpleNamespace(
            otherEventWithType_location_modifierFlags_timestamp_windowNumber_context_subtype_data1_data2_=MagicMock(
                return_value=SimpleNamespace(CGEvent=MagicMock(return_value="ev"))
            )
        )
    )
    fake_quartz = SimpleNamespace(kCGHIDEventTap=0, CGEventPost=MagicMock())
    fake_pyautogui = MagicMock()

    with patch.dict(
        sys.modules,
        {
            "AppKit": fake_appkit,
            "Quartz": fake_quartz,
            "pyautogui": fake_pyautogui,
        },
    ), patch("platform.system", return_value="Darwin"):
        from controllers.system_controller import SystemController

        ctrl = SystemController(cfg)
        assert ctrl.brightness_available is True
        # Baseline call establishes starting step without posting key
        ctrl.set_brightness_from_pinch(0.675)
        # Larger pinch moves up a step and posts NX_KEYTYPE_BRIGHTNESS_UP (2)
        ctrl.set_brightness_from_pinch(1.1)
        assert fake_quartz.CGEventPost.called
