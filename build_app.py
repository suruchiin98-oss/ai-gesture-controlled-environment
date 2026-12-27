"""Cross-platform PyInstaller build script for macOS (.app + .dmg) and Windows (.zip)."""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST_DIR = ROOT / "dist"
APP_NAME = "AI Gesture Control"


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> int:
    os_name = platform.system()
    sep = ":" if os_name != "Windows" else ";"

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--windowed",
        "--name",
        APP_NAME,
        "--add-data",
        f"config.json{sep}.",
        "--add-data",
        f"models/hand_landmarker.task{sep}models",
        "--add-data",
        f"ml/gesture_model.pkl{sep}ml",
        "--collect-all",
        "mediapipe",
        "--collect-all",
        "customtkinter",
        "--hidden-import",
        "sklearn.ensemble",
        "--hidden-import",
        "sklearn.tree",
    ]
    if os_name == "Darwin":
        cmd.extend(["--osx-bundle-identifier", "com.suruchii98.aigesturecontrol"])
    cmd.append("main.py")

    run(cmd)

    if os_name == "Darwin":
        app_path = DIST_DIR / f"{APP_NAME}.app"
        plist_path = app_path / "Contents" / "Info.plist"
        desc = (
            "AI Gesture Control uses your webcam to track hand gestures in real time."
        )
        # Set or replace NSCameraUsageDescription so macOS prompts cleanly for Camera.
        subprocess.run(
            [
                "/usr/libexec/PlistBuddy",
                "-c",
                f"Set :NSCameraUsageDescription '{desc}'",
                str(plist_path),
            ],
            check=False,
        )
        subprocess.run(
            [
                "/usr/libexec/PlistBuddy",
                "-c",
                f"Add :NSCameraUsageDescription string {desc}",
                str(plist_path),
            ],
            check=False,
        )
        run(["codesign", "--force", "--deep", "--sign", "-", str(app_path)])

        staging = DIST_DIR / "dmg_staging"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        shutil.copytree(app_path, staging / f"{APP_NAME}.app", symlinks=True)
        (staging / "Applications").symlink_to("/Applications")

        dmg_path = DIST_DIR / "AI_Gesture_Control_macOS.dmg"
        if dmg_path.exists():
            dmg_path.unlink()
        run(
            [
                "hdiutil",
                "create",
                "-volname",
                APP_NAME,
                "-srcfolder",
                str(staging),
                "-ov",
                "-format",
                "UDZO",
                str(dmg_path),
            ]
        )
        shutil.rmtree(staging)
        print(f"\nBuilt macOS installer: {dmg_path}")
    elif os_name == "Windows":
        app_folder = DIST_DIR / APP_NAME
        archive_base = DIST_DIR / "AI_Gesture_Control_Windows"
        zip_path = shutil.make_archive(str(archive_base), "zip", str(app_folder))
        print(f"\nBuilt Windows package: {zip_path}")
    else:
        app_folder = DIST_DIR / APP_NAME
        archive_base = DIST_DIR / "AI_Gesture_Control_Linux"
        tar_path = shutil.make_archive(str(archive_base), "gztar", str(app_folder))
        print(f"\nBuilt Linux package: {tar_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
