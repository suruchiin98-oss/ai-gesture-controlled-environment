# AI Gesture Controlled Environment

A touch-free, real-time hand gesture desktop control and Air Canvas whiteboard application built with **Python 3.11**, **OpenCV**, **MediaPipe HandLandmarker**, **scikit-learn**, **PyAutoGUI**, and **CustomTkinter**.

Control your computer mouse, media playback, system volume & brightness, slide presentations, and an Air Canvas whiteboard using only a standard webcam—no extra hardware required.

---

## Download & Install (No Coding Required)

Pre-built standalone applications for **macOS** and **Windows** are available on the **[Releases](../../releases)** page:

| Operating System | Download File | Minimum Requirements |
|---|---|---|
| **macOS (Apple Silicon & Intel)** | `AI_Gesture_Control_macOS.dmg` | macOS 12+, Webcam, 8 GB RAM |
| **Windows (64-bit)** | `AI_Gesture_Control_Windows.zip` | Windows 10/11, Webcam, 8 GB RAM |

### Installing on macOS
1. Download **`AI_Gesture_Control_macOS.dmg`** from **[Releases](../../releases)** and open it.
2. Drag **AI Gesture Control** into your **Applications** folder.
3. On first launch, right-click **AI Gesture Control** → **Open** (click **Open** if macOS asks about an unidentified developer).
4. **Approve Permissions when prompted:**
   - **Accessibility:** The app automatically opens the macOS Accessibility prompt — click **Open System Settings**, toggle **AI Gesture Control** **ON**, and reopen the app.
   - **Camera:** Click **Start Camera** and click **Allow** when macOS asks for webcam access.

### Installing on Windows
1. Download **`AI_Gesture_Control_Windows.zip`** from **[Releases](../../releases)** and extract the folder.
2. Double-click **`AI Gesture Control.exe`**.
3. If Windows asks for Camera access, allow it in **Settings → Privacy & Security → Camera**.

---

## Key Features

- **4 Operating Modes (`MOUSE`, `MEDIA`, `PRESENTATION`, `CANVAS`) + Global Safety Lock:** Switch modes with a 1-second hand gesture or one click in the UI.
- **Smooth Virtual Mouse:** Active-box screen mapping, exponential smoothing, left click/drag, right click, two-finger scroll, and corner FailSafe.
- **Cross-Platform Media & System Control:**
  - **macOS:** `osascript` master volume & mute, `pyobjc` (`AppKit`/`Quartz`) media keys + `Spotify`/`Music` fallback, and native macOS brightness control.
  - **Windows:** `pycaw` + `comtypes` master audio & mute, `screen-brightness-control` display brightness, and media keys.
- **Presentation Controller:** Next/previous slide (`Right`/`Left`), start slideshow (`F5`), exit (`Esc`) for PowerPoint, Keynote, Google Slides, and PDFs.
- **Air Canvas Whiteboard (`CANVAS` Mode):** Draw diagrams and explain concepts live in meetings with 5 pen colors, brush size slider, undo, clear, dark/light board toggle, PiP mini-cam, PNG export (`data/drawings/`), and a clean **Pop-Out Board** window for screen sharing.
- **Hybrid AI Recognition:** Combines fast geometric rules with a trained `RandomForestClassifier` (`ml/gesture_model.pkl`) plus an in-app **ML Training** tab to capture samples and retrain anytime.
- **Live Light-Theme GUI & SQLite Reports:** Embedded webcam preview, live tuning sliders, feature toggles, Gesture Guide, and SQLite action logs + average FPS reports.

---

## Hand Gesture Reference

### Global Gestures (Every Mode)
| Emoji | Gesture | Hold | Action |
|---|---|---|---|
| 🤟 | Three fingers up (Index + Middle + Ring) | `1.0s` | Cycle Mode (`MOUSE` → `MEDIA` → `PRESENTATION` → `CANVAS`) |
| 🤙 | Thumb + Pinky out (middle 3 closed) | `1.5s` | Toggle Safety Lock (`[LOCKED]` pauses all actions) |

### `MOUSE` Mode
| Emoji | Gesture | Action |
|---|---|---|
| ☝️ | Index finger up | Move cursor (inside blue active box) |
| 🤏 | Thumb + Index pinch | Left click (hold to drag) |
| 🤌 | Thumb + Middle pinch | Right click |
| ✌️ | Index + Middle up (move up/down) | Vertical scroll |
| ✊ | Fist | Rest (stop moving cursor) |

### `MEDIA` Mode
| Emoji | Gesture | Action |
|---|---|---|
| 🖐️ | Open palm (hold `1.0s`) | Play / Pause |
| 👉💨 | Swipe right | Next track |
| 👈💨 | Swipe left | Previous track |
| 🤏 / 👆👍 | Thumb + Index pinch or open L-shape | Adjust master volume (`0%–100%`) |
| ✊ | Fist | Mute / Unmute |
| 🤘 | Index + Pinky up (move thumb in/out) | Display brightness |

### `PRESENTATION` Mode
| Emoji | Gesture | Action |
|---|---|---|
| 👉💨 / 👈💨 | Swipe right / left | Next / Previous slide (`Right` / `Left`) |
| 🖐️ | Open palm (hold `1.5s`) | Start slideshow (`F5`) |
| ✊ | Fist (hold `1.5s`) | Exit slideshow (`Esc`) |

### `CANVAS` Mode (Air Whiteboard)
| Emoji | Gesture | Action |
|---|---|---|
| ☝️ | Index finger up | Draw smooth stroke |
| ✌️ | Index + Middle up | Hover pointer (pen up) |
| 🤏 | Thumb + Index pinch | Cycle pen color |
| 🤌 | Thumb + Middle pinch | Undo last stroke |
| 🖐️ | Open palm (hold `1.5s`) | Clear board |
| 👍 | Thumb up | Save PNG to `data/drawings/` |
| ✊ | Fist | Rest (pen up) |

---

## Run From Source (Developers)

> **Python Version:** Python **3.10 or 3.11** is required.

### macOS
```zsh
brew install python@3.11
git clone <repo-url>
cd gesture_control
/opt/homebrew/opt/python@3.11/bin/python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```
*(Grant **Camera** and **Accessibility** permissions to your Terminal/IDE under **System Settings → Privacy & Security**.)*

### Windows
```bat
git clone <repo-url>
cd gesture_control
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

### Run Unit Tests & Build Installer Locally
```bash
pytest -v
pip install pyinstaller
python build_app.py
```

---

## Project Structure

```text
gesture_control/
├── main.py                         # Entry point (handles source & frozen app paths)
├── build_app.py                    # PyInstaller builder (.dmg on macOS / .zip on Windows)
├── config.json                     # All thresholds, active box, and gesture mappings
├── requirements.txt                # Platform-aware dependencies
├── core/                           # Camera, HandDetector, Features, Engine, Stabilizer, ModeManager
├── controllers/                    # MouseController, SystemController, PresentationController, CanvasController
├── ui/                             # CustomTkinter Light Theme GUI & OpenCV HUD Overlay
├── ml/                             # Data collector, RandomForest trainer, gestures.csv & gesture_model.pkl
├── models/                         # MediaPipe hand_landmarker.task
├── utils/                          # ExponentialSmoother, SQLite ActionLogger, frozen path helpers
├── tests/                          # 23 pytest unit tests
└── .github/workflows/release.yml   # Automated macOS + Windows Release builder
```

---

## Known Limitations

- Recognition accuracy drops in very low light or heavily cluttered backgrounds.
- Designed for **single-hand** tracking (`max_num_hands=1`).
- On external monitors without DDC/CI support, software brightness may be unavailable (automatically disabled with a GUI notice).
- Prolonged mid-air gestures can cause arm fatigue compared to a physical mouse.
