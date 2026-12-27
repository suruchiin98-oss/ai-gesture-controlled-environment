# AI Gesture Controlled Environment — Complete Project Documentation

A touch-free, real-time hand gesture desktop control and Air Canvas whiteboard application built with **Python 3.11**, **OpenCV**, **MediaPipe HandLandmarker**, **scikit-learn**, **PyAutoGUI**, and **CustomTkinter**.

---

## 1. Project Overview & Architecture

**AI Gesture Controlled Environment** turns a standard laptop webcam into a touch-free controller for your computer. Instead of relying solely on a mouse or keyboard, you can control the cursor, manage media playback and volume/brightness, run slide presentations, and draw diagrams on an Air Canvas whiteboard in real time.

### How the Pipeline Works (Every Frame)
1. **Video Capture (`core/camera.py`)**: Reads mirrored `640×480` frames from your webcam on a background thread for low-latency (`25–40+ FPS`).
2. **Hand Detection (`core/hand_detector.py`)**: Uses MediaPipe `HandLandmarker` (Tasks API, with legacy `mp.solutions.hands` fallback) to detect **21 3D hand landmarks** and handedness (`Left` / `Right`).
3. **Feature Extraction (`core/features.py`)**: Computes scale-invariant features—5 finger up/down states, wrist-normalized pinch distances, index fingertip position, and palm-motion swipe history (`swipe_left` / `swipe_right`).
4. **Hybrid Gesture Recognition (`core/gesture_engine.py`)**: Combines fast deterministic geometric rules (for continuous & finger-count gestures) with a trained `RandomForestClassifier` (`ml/gesture_model.pkl`) for static poses.
5. **Stabilization (`core/stabilizer.py`)**: Applies sliding-window majority voting, hold-frame checks, timed holds (`1.0s` / `1.5s`), per-action cooldowns, and release-before-retrigger for toggle actions.
6. **Mode Manager (`core/mode_manager.py`)**: Translates `(active_mode, gesture)` into an OS action using `config.json` across 4 modes: `MOUSE`, `MEDIA`, `PRESENTATION`, and `CANVAS`, plus a global **Safety Lock**.
7. **System & UI Execution (`controllers/`, `ui/`, `utils/`)**: Dispatches actions to the OS, updates the CustomTkinter GUI + HUD overlay, and logs every action and FPS sample to SQLite (`data/logs.db`).

---

## 2. Folder Structure

```text
gesture_control/
├── main.py                         # Application entry point
├── config.json                     # All thresholds, active box, and gesture mappings
├── requirements.txt                # Platform-aware dependencies (macOS & Windows)
├── README.md                       # Quick-start guide & examiner demo script
├── PROJECT_DOCUMENTATION.md        # This complete documentation
├── core/
│   ├── camera.py                   # Threaded OpenCV webcam capture
│   ├── hand_detector.py            # MediaPipe 21-landmark detector (Tasks + legacy)
│   ├── features.py                 # Finger states, normalized pinch, swipe history
│   ├── gesture_engine.py           # Hybrid rule engine + RandomForest classifier
│   ├── stabilizer.py               # Majority vote, hold frames, cooldowns, release lock
│   └── mode_manager.py             # MOUSE / MEDIA / PRESENTATION / CANVAS + safety lock
├── controllers/
│   ├── mouse_controller.py         # Active box mapping, EMA smoothing, click/drag/scroll
│   ├── system_controller.py        # Platform-aware volume, mute, brightness, media keys
│   ├── presentation_controller.py  # Slide navigation (Right/Left, F5, Esc)
│   └── canvas_controller.py        # Air Canvas whiteboard (draw, hover, undo, PNG export)
├── ui/
│   ├── overlay.py                  # HUD overlay (active box, mode, gesture, FPS, hold bar)
│   └── app_gui.py                  # CustomTkinter desktop app (5 tabs + Pop-Out Board)
├── ml/
│   ├── collect_data.py             # Standalone OpenCV sample collector
│   ├── train_model.py              # RandomForest trainer & evaluation report
│   ├── gesture_model.pkl           # Trained scikit-learn model (175 samples, 6 classes)
│   └── data/gestures.csv           # Recorded normalized landmark dataset
├── models/
│   └── hand_landmarker.task        # MediaPipe HandLandmarker model file
├── utils/
│   ├── smoothing.py                # 2D Exponential Moving Average (EMA) smoother
│   └── logger.py                   # SQLite action logging & usage summary reports
├── data/
│   ├── logs.db                     # SQLite action & FPS database
│   └── drawings/                   # Exported Air Canvas PNG snapshots
└── tests/                          # Automated pytest unit tests (23 tests)
```

---

## 3. Detailed Explanation of Every Feature

### A. Live Control & HUD Overlay (`ui/app_gui.py`, `ui/overlay.py`)
- **Embedded Preview:** Renders the webcam feed directly inside the CustomTkinter window (never opens a conflicting `cv2.imshow` window).
- **HUD Overlay:** Displays the active mode, `[LOCKED]` status, live FPS, detected gesture + confidence score, last executed action, a progress bar for timed holds, and a light-blue **Active Box** in `MOUSE` and `CANVAS` modes.
- **Live Tuning Sliders:** Adjust *Cursor Sensitivity*, *Smoothing Alpha*, *Click/Pinch Threshold*, and *Hold Frames* in real time without restarting.
- **Feature Toggles:** Independently enable/disable Mouse Control, Volume & Mute, Display Brightness, Media Playback Keys, Presentation Control, and Air Canvas Drawing.

### B. `MOUSE` Mode (`controllers/mouse_controller.py`)
- **Active Box Mapping:** Maps a comfortable inner rectangle (`15%–85%`) of the camera frame to the full screen so you never have to stretch your arm to reach screen edges.
- **Exponential Smoothing (`utils/smoothing.py`):** Smooths raw fingertip coordinates to eliminate hand jitter (`pyautogui.PAUSE = 0` for responsiveness).
- **Actions:** Cursor movement, left click & hold-to-drag, right click, two-finger vertical scroll, rest pose, and PyAutoGUI corner **FailSafe** (`FAILSAFE = True`).

### C. `MEDIA` Mode (`controllers/system_controller.py`)
- **Platform-Aware Volume & Mute:**
  - **macOS:** Uses `osascript` (`set volume output volume ...` and `output muted`) for instant master volume (`0–100%`) and mute toggle.
  - **Windows:** Uses `pycaw` + `comtypes` (`IAudioEndpointVolume`).
- **Media Playback Keys:**
  - **macOS:** Posts native `NX_KEYTYPE_PLAY` / `NEXT` / `PREVIOUS` HID events via `pyobjc` (`AppKit` + `Quartz`), with an automatic `osascript` fallback for **Spotify** and **Apple Music**.
  - **Windows:** Sends `playpause`, `nexttrack`, `prevtrack` via `PyAutoGUI`.
- **Display Brightness:**
  - **macOS:** Uses `DisplayServices` or native macOS brightness keys (`NX_KEYTYPE_BRIGHTNESS_UP` / `DOWN`).
  - **Windows:** Uses `screen-brightness-control` (automatically disables with a GUI notice if a display does not support software brightness).

### D. `PRESENTATION` Mode (`controllers/presentation_controller.py`)
- Controls **PowerPoint**, **Keynote**, **Google Slides**, and **PDF viewers** using `Right` (next slide), `Left` (previous slide), `F5` (start slideshow), and `Esc` (exit slideshow).

### E. `CANVAS` Mode — Air Canvas Whiteboard (`controllers/canvas_controller.py`)
- Designed for **online meetings, teaching, and explaining program logic/flowcharts** with hand gestures.
- **Toolbar & Controls:** 5 ink colors (`Cyan`, `Yellow`, `Green`, `Red`, `Classic`), Brush Size slider (`2–16px`), **Undo**, **Clear**, **Theme** toggle (Dark blackboard ↔ Light whiteboard), **Save PNG** (saves clean artwork to `data/drawings/`), **PiP Cam** toggle, and **Pop-Out Board** (a clean standalone window for screen-sharing in Zoom/Meet/Teams).

### F. Machine Learning Pipeline (`ml/collect_data.py`, `ml/train_model.py`)
- **In-App ML Training Tab:** Pick a gesture label, click **Capture 25 Samples**, and click **Train RandomForest Model** directly inside the GUI.
- **Evaluation Metrics:** Automatically prints **Test Accuracy**, **Precision / Recall / F1**, and the **Confusion Matrix**, then saves and hot-reloads `ml/gesture_model.pkl`.

### G. SQLite Logging & Usage Reports (`utils/logger.py`)
- Stores every executed action (`session_id`, `timestamp`, `mode`, `gesture`, `action`) and periodic FPS samples in `data/logs.db`.
- **Logs & Reports Tab:** Displays Total Actions, Sessions, Actions/Session, Average FPS, Most Used Gestures, and recent action history.

---

## 4. Complete Hand Gesture Reference (With Emojis)

### Global Gestures (Work in Every Mode)
| Emoji | Gesture Pose | Hold Time | Action | Purpose |
|---|---|---|---|---|
| 🤟 *(3 fingers)* | **Index + Middle + Ring up** (thumb & pinky closed) | `1.0 sec` | `CYCLE_MODE` | Switches mode: `MOUSE` → `MEDIA` → `PRESENTATION` → `CANVAS` |
| 🤙 | **Thumb + Pinky out** (middle 3 fingers closed) | `1.5 sec` | `TOGGLE_SAFETY_LOCK` | Pauses/resumes all system actions (`[LOCKED]`) |

### `MOUSE` Mode Gestures
| Emoji | Gesture Pose | Action | Purpose |
|---|---|---|---|
| ☝️ | **Index finger up only** | `MOVE_CURSOR` | Moves the mouse cursor smoothly inside the blue active box |
| 🤏 | **Thumb + Index pinch** | `LEFT_CLICK_DRAG` | Left-clicks (hold pinch while moving to drag windows/items) |
| 🤌 *(Thumb+Mid)* | **Thumb + Middle pinch** | `RIGHT_CLICK` | Triggers a right-click context menu |
| ✌️ | **Index + Middle up** (move up/down) | `SCROLL` | Scrolls pages/documents vertically |
| ✊ | **Fist** (all 5 fingers closed) | `REST` | Stops cursor movement and releases drag |

### `MEDIA` Mode Gestures
| Emoji | Gesture Pose | Action | Purpose |
|---|---|---|---|
| 🖐️ | **Open Palm** (all 5 fingers up, hold `1.0s`) | `PLAY_PAUSE` | Plays or pauses media |
| 👉💨 | **Swipe Right** (brisk left → right hand motion) | `NEXT_TRACK` | Skips to the next track/video |
| 👈💨 | **Swipe Left** (brisk right → left hand motion) | `PREVIOUS_TRACK` | Goes back to the previous track/video |
| 🤏 / 👆👍 *(L-shape)* | **Thumb + Index pinch or open L-shape** | `SET_VOLUME` | Adjusts system master volume smoothly (`0%` pinched → `100%` wide open) |
| ✊ | **Fist** (all 5 fingers closed) | `MUTE_UNMUTE` | Mutes or unmutes master audio (release & repeat to toggle) |
| 🤘 | **Index + Pinky up** (move thumb in/out) | `SET_BRIGHTNESS` | Adjusts display brightness |

### `PRESENTATION` Mode Gestures
| Emoji | Gesture Pose | Action | Purpose |
|---|---|---|---|
| 👉💨 | **Swipe Right** | `NEXT_SLIDE` | Advances to the next slide (`Right` arrow) |
| 👈💨 | **Swipe Left** | `PREVIOUS_SLIDE` | Returns to the previous slide (`Left` arrow) |
| 🖐️ | **Open Palm** (hold `1.5s`) | `START_SLIDESHOW` | Starts slideshow (`F5`) |
| ✊ | **Fist** (hold `1.5s`) | `EXIT_SLIDESHOW` | Exits slideshow (`Esc`) |

### `CANVAS` Mode Gestures (Air Whiteboard)
| Emoji | Gesture Pose | Action | Purpose |
|---|---|---|---|
| ☝️ | **Index finger up only** | `DRAW` | Draws smooth strokes on the Air Canvas |
| ✌️ | **Index + Middle up** | `HOVER` | Moves the pointer without drawing (pen up) |
| 🤏 | **Thumb + Index pinch** | `CYCLE_COLOR` | Switches pen color (`Cyan` → `Yellow` → `Green` → `Red` → `Classic`) |
| 🤌 *(Thumb+Mid)* | **Thumb + Middle pinch** | `UNDO_STROKE` | Undoes the last drawn stroke |
| 🖐️ | **Open Palm** (hold `1.5s`) | `CLEAR_CANVAS` | Clears the entire whiteboard |
| 👍 | **Thumb Up** (other 4 fingers closed) | `SAVE_CANVAS` | Saves a clean PNG snapshot to `data/drawings/` |
| ✊ | **Fist** | `REST` | Lifts pen / pauses drawing |

---

## 5. Step-by-Step Setup & How to Run

### macOS Setup (Python 3.11)
1. **Install Python 3.11** (if not installed):
   ```zsh
   brew install python@3.11
   ```
2. **Create & activate virtual environment, install dependencies:**
   ```zsh
   cd ~/Projects/gesture_control
   /opt/homebrew/opt/python@3.11/bin/python3.11 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Grant macOS Permissions (One-Time):**
   - **Camera:** **System Settings → Privacy & Security → Camera** → enable **Terminal** (or your IDE).
   - **Accessibility:** **System Settings → Privacy & Security → Accessibility** → enable **Terminal** (or your IDE), then **quit (`Cmd + Q`) and reopen Terminal**.
4. **Run the Application:**
   ```zsh
   cd ~/Projects/gesture_control
   source .venv/bin/activate
   python main.py
   ```
   Click **Start Camera** in the **Live Control** tab.
5. **Run Unit Tests:**
   ```zsh
   pytest -v
   ```

### Windows Setup (Python 3.10 / 3.11)
1. **Create & activate virtual environment, install dependencies:**
   ```bat
   cd gesture_control
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. **Run the Application:**
   ```bat
   python main.py
   ```

---

## 6. Publishing, Packaging & Cross-Platform Answers

1. **Can we publish this project, and where?**
   - **Yes.** Best platforms: **GitHub** (open-source code, README, screenshots, demo video, and Releases), **LinkedIn / Portfolio** (project showcase), **PyPI** (if packaged as a CLI/library), or **GitHub Releases / SourceForge / itch.io** (for downloadable `.dmg` / `.exe` installers).
2. **How to publish on GitHub:**
   - Add a `.gitignore` excluding `.venv/`, `__pycache__/`, `.pytest_cache/`, `data/logs.db`, and `data/drawings/`.
   - Initialize Git (`git init`), commit clean code + `README.md` + `PROJECT_DOCUMENTATION.md`, push to a GitHub repository, and attach packaged binaries in **GitHub Releases**.
3. **Can we make it an installable desktop software application?**
   - **Yes**, using **PyInstaller** (include `--add-data` for `config.json`, `models/hand_landmarker.task`, and `ml/gesture_model.pkl`):
     - **macOS:** Bundle as a `.app` (`--windowed`) and wrap in a `.dmg` (`create-dmg`). Add `NSCameraUsageDescription` to `Info.plist` so macOS prompts cleanly for Camera access.
     - **Windows:** Bundle as `.exe` (`--windowed`) and wrap in an installer using **Inno Setup** or **NSIS**.
4. **Will this work on Windows, and how?**
   - **Yes.** The codebase is cross-platform: `SystemController` checks `platform.system()` and automatically uses `pycaw` + `comtypes` for Windows volume/mute, `screen-brightness-control` for brightness, and `PyAutoGUI` for media keys, mouse, and slides (`requirements.txt` already handles Windows vs. macOS dependencies automatically).
