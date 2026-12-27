"""CustomTkinter desktop GUI rendering live camera preview without cv2.imshow."""

from __future__ import annotations

import csv
import queue
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import customtkinter as ctk
import numpy as np
import pandas as pd
import pyautogui
from PIL import Image

from controllers.canvas_controller import CanvasController
from controllers.mouse_controller import MouseController
from controllers.presentation_controller import PresentationController
from controllers.system_controller import SystemController
from core.camera import Camera
from core.features import FeatureExtractor, HandFeatures
from core.gesture_engine import GestureEngine
from core.hand_detector import HandDetector
from core.mode_manager import ModeManager
from core.stabilizer import GestureStabilizer
from ml.train_model import train_model_with_report
from ui.overlay import Overlay
from utils.logger import ActionLogger
from utils.paths import is_frozen


class GestureControlApp(ctk.CTk):
    """Main desktop window with live preview, Air Canvas, ML training, guide, and logs."""

    CONTINUOUS_ACTIONS = {
        "MOVE_CURSOR",
        "LEFT_CLICK_DRAG",
        "SCROLL",
        "SET_VOLUME",
        "SET_BRIGHTNESS",
        "DRAW",
        "HOVER",
    }
    TOGGLE_ACTIONS = {
        "MUTE_UNMUTE",
        "PLAY_PAUSE",
        "TOGGLE_SAFETY_LOCK",
        "CYCLE_MODE",
        "UNDO_STROKE",
        "CLEAR_CANVAS",
        "SAVE_CANVAS",
    }
    ML_GESTURE_LABELS = [
        "thumb_up",
        "thumb_down",
        "safety_lock",
        "open_palm",
        "fist",
        "three_fingers",
    ]

    # Modern Light Theme palette
    BG_APP = "#F4F6F9"
    BG_CARD = "#FFFFFF"
    BG_SUBTLE = "#F8FAFC"
    BG_PREVIEW = "#E9EEF5"
    BORDER_LIGHT = "#E2E8F0"
    TEXT_PRIMARY = "#0F172A"
    TEXT_SECONDARY = "#475569"
    ACCENT_BLUE = "#2563EB"
    ACCENT_BLUE_HOVER = "#1D4ED8"
    ACCENT_GREEN = "#15803D"
    ACCENT_GREEN_HOVER = "#166534"
    ACCENT_RED = "#DC2626"
    ACCENT_RED_HOVER = "#B91C1C"
    TEXT_INFO = "#1D4ED8"
    TEXT_SUCCESS = "#15803D"
    TEXT_WARN = "#B45309"
    TEXT_ERROR = "#DC2626"

    def __init__(
        self,
        config: Dict[str, Any],
        base_dir: Path,
        data_dir: Optional[Path] = None,
    ) -> None:
        """Initialize controllers, core pipeline, and CustomTkinter widgets."""
        super().__init__()
        self.config = config
        self.base_dir = base_dir
        self.data_dir = data_dir if data_dir is not None else base_dir

        ctk.set_appearance_mode("light")
        ctk.set_default_color_theme("blue")

        ui_cfg = config.get("ui", {})
        self.title(ui_cfg.get("window_title", "AI Gesture Controlled Environment"))
        self.geometry("1160x780")
        self.minsize(1000, 680)
        self.configure(fg_color=self.BG_APP)

        self.preview_width = int(ui_cfg.get("preview_width", 640))
        self.preview_height = int(ui_cfg.get("preview_height", 480))

        # Core pipeline components
        cam_cfg = config.get("camera", {})
        hd_cfg = config.get("hand_detector", {})
        feat_cfg = config.get("features", {})
        eng_cfg = config.get("gesture_engine", {})
        stab_cfg = config.get("stabilizer", {})

        self.camera: Optional[Camera] = None
        self.camera_index = int(cam_cfg.get("index", 0))
        model_asset_rel = hd_cfg.get(
            "model_asset_path", "models/hand_landmarker.task"
        )
        self.detector = HandDetector(
            max_num_hands=int(hd_cfg.get("max_num_hands", 1)),
            min_detection_confidence=float(hd_cfg.get("min_detection_confidence", 0.7)),
            min_tracking_confidence=float(hd_cfg.get("min_tracking_confidence", 0.7)),
            model_complexity=int(hd_cfg.get("model_complexity", 1)),
            model_asset_path=base_dir / model_asset_rel,
            model_asset_url=str(
                hd_cfg.get(
                    "model_asset_url",
                    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
                )
            ),
        )
        self.extractor = FeatureExtractor(
            swipe_history_size=int(feat_cfg.get("swipe_history_size", 8)),
            swipe_min_distance=float(feat_cfg.get("swipe_min_distance", 0.18)),
            swipe_min_speed=float(feat_cfg.get("swipe_min_speed", 0.025)),
        )
        bundled_model_path = base_dir / eng_cfg.get("model_path", "ml/gesture_model.pkl")
        user_model_path = self.data_dir / eng_cfg.get("model_path", "ml/gesture_model.pkl")
        model_path = user_model_path if user_model_path.exists() else bundled_model_path
        self.engine = GestureEngine(
            pinch_threshold=float(feat_cfg.get("pinch_threshold", 0.35)),
            ml_confidence_threshold=float(eng_cfg.get("ml_confidence_threshold", 0.65)),
            model_path=model_path,
        )
        self.stabilizer = GestureStabilizer(
            hold_frames=int(stab_cfg.get("hold_frames", 6)),
            history_size=int(stab_cfg.get("history_size", 8)),
            cooldown_sec=float(stab_cfg.get("cooldown_sec", 1.0)),
        )
        self.mode_manager = ModeManager(config)

        # Controllers & logger
        self.mouse_ctrl = MouseController(config)
        self.system_ctrl = SystemController(config)
        if is_frozen() and not self.system_ctrl.has_macos_accessibility():
            self.system_ctrl.request_macos_accessibility()
        self.presentation_ctrl = PresentationController()
        self.canvas_ctrl = CanvasController(config)
        self.overlay = Overlay(config)
        db_path = self.data_dir / config.get("logging", {}).get("db_path", "data/logs.db")
        self.logger = ActionLogger(db_path=db_path)

        # Runtime state
        self._running = False
        self._after_id: Optional[str] = None
        self._worker_thread: Optional[threading.Thread] = None
        self._frame_lock = threading.Lock()
        self._latest_annotated_frame: Optional[np.ndarray] = None
        self._ui_queue: queue.Queue = queue.Queue()
        self._preview_image: Optional[ctk.CTkImage] = None
        self._canvas_image: Optional[ctk.CTkImage] = None
        self._popout_image: Optional[ctk.CTkImage] = None
        self._popout_win: Optional[ctk.CTkToplevel] = None
        self._popout_label: Optional[ctk.CTkLabel] = None
        self._prev_time = time.perf_counter()
        self._fps = 0.0
        self._frame_counter = 0
        self._last_action_text = "Idle"
        self._last_logged_continuous: Dict[str, float] = {}

        # In-app ML capture state (stored in writable data_dir)
        self._ml_csv_path = self.data_dir / "ml" / "data" / "gestures.csv"
        self._ml_model_path = user_model_path
        self._ml_capture_remaining = 0
        self._ml_capture_label = self.ML_GESTURE_LABELS[0]

        # Feature toggles
        self.var_mouse_enabled = ctk.BooleanVar(value=True)
        self.var_volume_enabled = ctk.BooleanVar(value=True)
        self.var_brightness_enabled = ctk.BooleanVar(
            value=self.system_ctrl.brightness_available
        )
        self.var_media_enabled = ctk.BooleanVar(value=True)
        self.var_presentation_enabled = ctk.BooleanVar(value=True)
        self.var_canvas_enabled = ctk.BooleanVar(value=True)
        self.var_canvas_pip = ctk.BooleanVar(value=True)

        self._build_ui()
        self._refresh_canvas_display()
        self._refresh_ml_status()
        self._refresh_logs_tab()
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def _build_ui(self) -> None:
        """Construct header bar and tabs for Live Control, Air Canvas, ML Training, Guide, and Logs."""
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # Clean top header bar
        header = ctk.CTkFrame(
            self,
            fg_color=self.BG_CARD,
            corner_radius=12,
            border_width=1,
            border_color=self.BORDER_LIGHT,
        )
        header.grid(row=0, column=0, padx=16, pady=(12, 4), sticky="ew")

        title_col = ctk.CTkFrame(header, fg_color="transparent")
        title_col.pack(side="left", padx=16, pady=10)
        ctk.CTkLabel(
            title_col,
            text="AI Gesture Controlled Environment",
            font=ctk.CTkFont(size=19, weight="bold"),
            text_color=self.TEXT_PRIMARY,
            anchor="w",
        ).pack(anchor="w")
        ctk.CTkLabel(
            title_col,
            text="Touch-free desktop control, Air Canvas whiteboard & hybrid ML recognition",
            font=ctk.CTkFont(size=12),
            text_color=self.TEXT_SECONDARY,
            anchor="w",
        ).pack(anchor="w")

        self.header_badge = ctk.CTkLabel(
            header,
            text="  ● Camera Stopped  ",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=self.TEXT_SECONDARY,
            fg_color=self.BG_SUBTLE,
            corner_radius=16,
            height=28,
        )
        self.header_badge.pack(side="right", padx=16, pady=10)

        self.tabview = ctk.CTkTabview(
            self,
            fg_color=self.BG_CARD,
            segmented_button_fg_color=self.BG_SUBTLE,
            segmented_button_selected_color=self.ACCENT_BLUE,
            segmented_button_selected_hover_color=self.ACCENT_BLUE_HOVER,
            segmented_button_unselected_color=self.BG_SUBTLE,
            segmented_button_unselected_hover_color="#E2E8F0",
            text_color=self.TEXT_PRIMARY,
            corner_radius=12,
            border_width=1,
            border_color=self.BORDER_LIGHT,
        )
        self.tabview.grid(row=1, column=0, padx=16, pady=(6, 14), sticky="nsew")

        self.tab_live = self.tabview.add("Live Control")
        self.tab_canvas = self.tabview.add("Air Canvas")
        self.tab_ml = self.tabview.add("ML Training")
        self.tab_guide = self.tabview.add("Gesture Guide")
        self.tab_logs = self.tabview.add("Logs & Reports")

        self._build_live_tab()
        self._build_canvas_tab()
        self._build_ml_tab()
        self._build_guide_tab()
        self._build_logs_tab()

    def _build_live_tab(self) -> None:
        """Build left camera preview pane and right controls/sliders pane."""
        self.tab_live.grid_columnconfigure(0, weight=3)
        self.tab_live.grid_columnconfigure(1, weight=2)
        self.tab_live.grid_rowconfigure(0, weight=1)

        # Left: preview container
        preview_frame = ctk.CTkFrame(
            self.tab_live,
            fg_color=self.BG_SUBTLE,
            corner_radius=12,
            border_width=1,
            border_color=self.BORDER_LIGHT,
        )
        preview_frame.grid(row=0, column=0, padx=(8, 10), pady=8, sticky="nsew")
        preview_frame.grid_rowconfigure(0, weight=1)
        preview_frame.grid_columnconfigure(0, weight=1)

        self.preview_label = ctk.CTkLabel(
            preview_frame,
            text="Camera is stopped.\nClick 'Start Camera' to begin.",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color=self.TEXT_SECONDARY,
            fg_color=self.BG_PREVIEW,
            corner_radius=10,
        )
        self.preview_label.grid(row=0, column=0, padx=12, pady=(12, 8), sticky="nsew")

        self.status_label = ctk.CTkLabel(
            preview_frame,
            text=self._initial_status_text(),
            anchor="w",
            wraplength=600,
            font=ctk.CTkFont(size=12),
            text_color=self.TEXT_INFO,
        )
        self.status_label.grid(row=1, column=0, padx=14, pady=(0, 10), sticky="ew")

        # Right: scrollable control panel
        ctrl_frame = ctk.CTkScrollableFrame(
            self.tab_live,
            label_text="Controls & Settings",
            label_font=ctk.CTkFont(size=14, weight="bold"),
            label_fg_color=self.BG_SUBTLE,
            label_text_color=self.TEXT_PRIMARY,
            fg_color=self.BG_SUBTLE,
            corner_radius=12,
            border_width=1,
            border_color=self.BORDER_LIGHT,
        )
        ctrl_frame.grid(row=0, column=1, padx=(0, 8), pady=8, sticky="nsew")
        ctrl_frame.grid_columnconfigure(0, weight=1)

        # Start / Stop button
        self.start_btn = ctk.CTkButton(
            ctrl_frame,
            text="Start Camera",
            height=40,
            corner_radius=8,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color=self.ACCENT_BLUE,
            hover_color=self.ACCENT_BLUE_HOVER,
            command=self.toggle_running,
        )
        self.start_btn.pack(fill="x", padx=12, pady=(10, 12))

        # Mode selector
        ctk.CTkLabel(
            ctrl_frame,
            text="Active Mode",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=self.TEXT_PRIMARY,
            anchor="w",
        ).pack(fill="x", padx=12, pady=(4, 4))
        self.mode_selector = ctk.CTkSegmentedButton(
            ctrl_frame,
            values=self.mode_manager.mode_order,
            selected_color=self.ACCENT_BLUE,
            selected_hover_color=self.ACCENT_BLUE_HOVER,
            unselected_color="#E2E8F0",
            unselected_hover_color="#CBD5E1",
            text_color=self.TEXT_PRIMARY,
            command=self._on_mode_selected,
        )
        self.mode_selector.set(self.mode_manager.current_mode)
        self.mode_selector.pack(fill="x", padx=12, pady=(0, 12))

        # Camera index selector
        cam_row = ctk.CTkFrame(ctrl_frame, fg_color="transparent")
        cam_row.pack(fill="x", padx=12, pady=(2, 12))
        ctk.CTkLabel(
            cam_row,
            text="Camera Index",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=self.TEXT_PRIMARY,
        ).pack(side="left")
        self.cam_menu = ctk.CTkOptionMenu(
            cam_row,
            values=["0", "1", "2"],
            width=90,
            fg_color=self.BG_CARD,
            button_color=self.ACCENT_BLUE,
            button_hover_color=self.ACCENT_BLUE_HOVER,
            text_color=self.TEXT_PRIMARY,
            command=self._on_camera_changed,
        )
        self.cam_menu.set(str(self.camera_index))
        self.cam_menu.pack(side="right")

        # Sliders
        self.lbl_sens = ctk.CTkLabel(
            ctrl_frame,
            text=f"Cursor Sensitivity: {self.mouse_ctrl.sensitivity:.2f}",
            text_color=self.TEXT_PRIMARY,
            anchor="w",
        )
        self.lbl_sens.pack(fill="x", padx=12)
        self.slider_sens = ctk.CTkSlider(
            ctrl_frame, from_=0.5, to=2.0, number_of_steps=30, command=self._on_sens_change
        )
        self.slider_sens.set(self.mouse_ctrl.sensitivity)
        self.slider_sens.pack(fill="x", padx=12, pady=(0, 8))

        self.lbl_smooth = ctk.CTkLabel(
            ctrl_frame,
            text=f"Smoothing Alpha: {self.mouse_ctrl.smoother.alpha:.2f}",
            text_color=self.TEXT_PRIMARY,
            anchor="w",
        )
        self.lbl_smooth.pack(fill="x", padx=12)
        self.slider_smooth = ctk.CTkSlider(
            ctrl_frame, from_=0.1, to=0.9, number_of_steps=16, command=self._on_smooth_change
        )
        self.slider_smooth.set(self.mouse_ctrl.smoother.alpha)
        self.slider_smooth.pack(fill="x", padx=12, pady=(0, 8))

        self.lbl_pinch = ctk.CTkLabel(
            ctrl_frame,
            text=f"Click/Pinch Threshold: {self.engine.pinch_threshold:.2f}",
            text_color=self.TEXT_PRIMARY,
            anchor="w",
        )
        self.lbl_pinch.pack(fill="x", padx=12)
        self.slider_pinch = ctk.CTkSlider(
            ctrl_frame, from_=0.15, to=0.60, number_of_steps=18, command=self._on_pinch_change
        )
        self.slider_pinch.set(self.engine.pinch_threshold)
        self.slider_pinch.pack(fill="x", padx=12, pady=(0, 8))

        self.lbl_hold = ctk.CTkLabel(
            ctrl_frame,
            text=f"Hold Frames: {self.stabilizer.hold_frames}",
            text_color=self.TEXT_PRIMARY,
            anchor="w",
        )
        self.lbl_hold.pack(fill="x", padx=12)
        self.slider_hold = ctk.CTkSlider(
            ctrl_frame, from_=2, to=15, number_of_steps=13, command=self._on_hold_change
        )
        self.slider_hold.set(self.stabilizer.hold_frames)
        self.slider_hold.pack(fill="x", padx=12, pady=(0, 12))

        # Feature switches
        ctk.CTkLabel(
            ctrl_frame,
            text="Feature Toggles",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=self.TEXT_PRIMARY,
            anchor="w",
        ).pack(fill="x", padx=12, pady=(4, 6))
        ctk.CTkSwitch(
            ctrl_frame, text="Mouse Control", variable=self.var_mouse_enabled, text_color=self.TEXT_PRIMARY
        ).pack(anchor="w", padx=14, pady=3)
        ctk.CTkSwitch(
            ctrl_frame, text="Volume & Mute", variable=self.var_volume_enabled, text_color=self.TEXT_PRIMARY
        ).pack(anchor="w", padx=14, pady=3)

        self.brightness_switch = ctk.CTkSwitch(
            ctrl_frame, text="Display Brightness", variable=self.var_brightness_enabled, text_color=self.TEXT_PRIMARY
        )
        self.brightness_switch.pack(anchor="w", padx=14, pady=3)
        if not self.system_ctrl.brightness_available:
            self.brightness_switch.configure(state="disabled")
            ctk.CTkLabel(
                ctrl_frame,
                text=self.system_ctrl.brightness_status_message,
                text_color=self.TEXT_WARN,
                wraplength=280,
                justify="left",
                font=ctk.CTkFont(size=12),
            ).pack(anchor="w", padx=16, pady=(0, 6))

        ctk.CTkSwitch(
            ctrl_frame, text="Media Playback Keys", variable=self.var_media_enabled, text_color=self.TEXT_PRIMARY
        ).pack(anchor="w", padx=14, pady=3)
        ctk.CTkSwitch(
            ctrl_frame, text="Presentation Control", variable=self.var_presentation_enabled, text_color=self.TEXT_PRIMARY
        ).pack(anchor="w", padx=14, pady=3)
        ctk.CTkSwitch(
            ctrl_frame, text="Air Canvas Drawing", variable=self.var_canvas_enabled, text_color=self.TEXT_PRIMARY
        ).pack(anchor="w", padx=14, pady=3)

    def _build_canvas_tab(self) -> None:
        """Build Air Canvas whiteboard tab for meetings and code diagrams."""
        self.tab_canvas.grid_columnconfigure(0, weight=1)
        self.tab_canvas.grid_rowconfigure(1, weight=1)

        toolbar = ctk.CTkFrame(
            self.tab_canvas,
            fg_color=self.BG_SUBTLE,
            corner_radius=10,
            border_width=1,
            border_color=self.BORDER_LIGHT,
        )
        toolbar.grid(row=0, column=0, padx=10, pady=(8, 6), sticky="ew")

        # Color buttons
        for idx, (cname, _) in enumerate(self.canvas_ctrl.PALETTE):
            ctk.CTkButton(
                toolbar,
                text=cname,
                width=68,
                fg_color=self.ACCENT_BLUE,
                hover_color=self.ACCENT_BLUE_HOVER,
                command=lambda i=idx: self._canvas_set_color(i),
            ).pack(side="left", padx=3, pady=6)

        ctk.CTkLabel(toolbar, text="Size:", text_color=self.TEXT_PRIMARY).pack(side="left", padx=(8, 2))
        self.canvas_size_slider = ctk.CTkSlider(
            toolbar,
            from_=2,
            to=16,
            number_of_steps=14,
            width=95,
            command=self._canvas_brush_changed,
        )
        self.canvas_size_slider.set(self.canvas_ctrl.brush_size)
        self.canvas_size_slider.pack(side="left", padx=4)

        ctk.CTkButton(
            toolbar,
            text="Undo",
            width=65,
            fg_color="#475569",
            hover_color="#334155",
            command=self._canvas_undo,
        ).pack(side="left", padx=3)
        ctk.CTkButton(
            toolbar,
            text="Clear",
            width=65,
            fg_color=self.ACCENT_RED,
            hover_color=self.ACCENT_RED_HOVER,
            command=self._canvas_clear,
        ).pack(side="left", padx=3)
        ctk.CTkButton(
            toolbar,
            text="Theme",
            width=70,
            fg_color="#475569",
            hover_color="#334155",
            command=self._canvas_toggle_theme,
        ).pack(side="left", padx=3)
        ctk.CTkButton(
            toolbar,
            text="Save PNG",
            width=85,
            fg_color=self.ACCENT_BLUE,
            hover_color=self.ACCENT_BLUE_HOVER,
            command=self._canvas_save,
        ).pack(side="left", padx=3)

        ctk.CTkSwitch(
            toolbar,
            text="PiP Cam",
            variable=self.var_canvas_pip,
            width=85,
            text_color=self.TEXT_PRIMARY,
            command=self._refresh_canvas_display,
        ).pack(side="left", padx=6)

        ctk.CTkButton(
            toolbar,
            text="Pop-Out Board",
            width=115,
            fg_color=self.ACCENT_GREEN,
            hover_color=self.ACCENT_GREEN_HOVER,
            command=self._toggle_popout_canvas,
        ).pack(side="right", padx=8)

        self.canvas_label = ctk.CTkLabel(self.tab_canvas, text="")
        self.canvas_label.grid(row=1, column=0, padx=10, pady=(2, 6), sticky="nsew")

        self.canvas_status_label = ctk.CTkLabel(
            self.tab_canvas,
            text="Switch to CANVAS mode (or hold 3 fingers 1s) -> Index up = Draw | Two fingers = Hover | Thumb+Index = Color | Thumb+Middle = Undo | Open palm 1.5s = Clear | Thumb up = Save",
            anchor="w",
            text_color=self.TEXT_INFO,
        )
        self.canvas_status_label.grid(row=2, column=0, padx=12, pady=(0, 6), sticky="ew")

    def _build_ml_tab(self) -> None:
        """Build in-app ML sample recorder and RandomForest trainer tab."""
        self.tab_ml.grid_columnconfigure(0, weight=1)
        self.tab_ml.grid_rowconfigure(1, weight=1)

        top = ctk.CTkFrame(
            self.tab_ml,
            fg_color=self.BG_SUBTLE,
            corner_radius=10,
            border_width=1,
            border_color=self.BORDER_LIGHT,
        )
        top.grid(row=0, column=0, padx=12, pady=(12, 6), sticky="ew")

        ctk.CTkLabel(
            top, text="Gesture Label:", text_color=self.TEXT_PRIMARY, font=ctk.CTkFont(weight="bold")
        ).pack(side="left", padx=(12, 6), pady=10)
        self.ml_label_menu = ctk.CTkOptionMenu(
            top,
            values=self.ML_GESTURE_LABELS,
            width=150,
            fg_color=self.BG_CARD,
            button_color=self.ACCENT_BLUE,
            button_hover_color=self.ACCENT_BLUE_HOVER,
            text_color=self.TEXT_PRIMARY,
        )
        self.ml_label_menu.set(self.ML_GESTURE_LABELS[0])
        self.ml_label_menu.pack(side="left", padx=6)

        self.ml_capture_btn = ctk.CTkButton(
            top,
            text="Capture 25 Samples",
            width=165,
            fg_color=self.ACCENT_BLUE,
            hover_color=self.ACCENT_BLUE_HOVER,
            command=self._start_ml_capture,
        )
        self.ml_capture_btn.pack(side="left", padx=8)

        self.ml_train_btn = ctk.CTkButton(
            top,
            text="Train RandomForest Model",
            width=195,
            fg_color=self.ACCENT_GREEN,
            hover_color=self.ACCENT_GREEN_HOVER,
            command=self._train_ml_model,
        )
        self.ml_train_btn.pack(side="left", padx=8)

        self.ml_status_label = ctk.CTkLabel(
            top, text="", anchor="w", text_color=self.TEXT_INFO
        )
        self.ml_status_label.pack(side="left", padx=12, fill="x", expand=True)

        self.ml_report_textbox = ctk.CTkTextbox(
            self.tab_ml,
            font=ctk.CTkFont(family="Courier", size=13),
            fg_color=self.BG_SUBTLE,
            text_color=self.TEXT_PRIMARY,
            border_width=1,
            border_color=self.BORDER_LIGHT,
        )
        self.ml_report_textbox.grid(row=1, column=0, padx=12, pady=(6, 12), sticky="nsew")
        self.ml_report_textbox.insert(
            "1.0",
            "1. Click 'Start Camera' on the Live Control tab.\n"
            "2. Choose a gesture label above, hold that hand pose, and click 'Capture 25 Samples'.\n"
            "3. Repeat for at least 2-3 poses (100-200 samples each recommended for viva).\n"
            "4. Click 'Train RandomForest Model' to train ml/gesture_model.pkl and view Accuracy & Confusion Matrix.\n",
        )
        self.ml_report_textbox.configure(state="disabled")

    def _build_guide_tab(self) -> None:
        """Populate Gesture Guide tab directly from config.json mappings."""
        textbox = ctk.CTkTextbox(
            self.tab_guide,
            font=ctk.CTkFont(size=14),
            fg_color=self.BG_SUBTLE,
            text_color=self.TEXT_PRIMARY,
            border_width=1,
            border_color=self.BORDER_LIGHT,
        )
        textbox.pack(fill="both", expand=True, padx=12, pady=12)

        lines = ["GESTURE GUIDE (loaded from config.json)\n" + "=" * 48 + "\n"]
        for section, mapping in self.mode_manager.get_all_mappings().items():
            lines.append(f"[{section}]")
            for gesture, action in mapping.items():
                lines.append(f"  - {gesture:<22} ->  {action}")
            lines.append("")

        lines.append("Notes:")
        lines.append("  * Global 'three_fingers' holds 1.0s to cycle MOUSE > MEDIA > PRESENTATION > CANVAS.")
        lines.append("  * Global 'safety_lock' (thumb + pinky out) holds 1.5s to lock/unlock.")
        lines.append("  * In CANVAS mode, 'two_fingers' hovers without drawing; 'open_palm' (1.5s) clears.")
        lines.append("  * PyAutoGUI FAILSAFE is ON: move cursor to screen corner to pause.")

        textbox.insert("1.0", "\n".join(lines))
        textbox.configure(state="disabled")

    def _build_logs_tab(self) -> None:
        """Build Usage Report summary + recent SQLite action log table."""
        self.tab_logs.grid_columnconfigure(0, weight=1)
        self.tab_logs.grid_rowconfigure(1, weight=1)

        top_bar = ctk.CTkFrame(
            self.tab_logs,
            fg_color=self.BG_SUBTLE,
            corner_radius=10,
            border_width=1,
            border_color=self.BORDER_LIGHT,
        )
        top_bar.grid(row=0, column=0, padx=12, pady=(12, 6), sticky="ew")

        self.report_label = ctk.CTkLabel(
            top_bar,
            text="Usage report loading...",
            justify="left",
            anchor="w",
            text_color=self.TEXT_PRIMARY,
        )
        self.report_label.pack(side="left", padx=12, pady=8, fill="x", expand=True)

        ctk.CTkButton(
            top_bar,
            text="Refresh",
            width=95,
            fg_color=self.ACCENT_BLUE,
            hover_color=self.ACCENT_BLUE_HOVER,
            command=self._refresh_logs_tab,
        ).pack(side="right", padx=6, pady=8)
        ctk.CTkButton(
            top_bar,
            text="Clear Logs",
            width=95,
            fg_color=self.ACCENT_RED,
            hover_color=self.ACCENT_RED_HOVER,
            command=self._clear_logs,
        ).pack(side="right", padx=6, pady=8)

        self.logs_textbox = ctk.CTkTextbox(
            self.tab_logs,
            font=ctk.CTkFont(family="Courier", size=13),
            fg_color=self.BG_SUBTLE,
            text_color=self.TEXT_PRIMARY,
            border_width=1,
            border_color=self.BORDER_LIGHT,
        )
        self.logs_textbox.grid(row=1, column=0, padx=12, pady=(6, 12), sticky="nsew")

    def _initial_status_text(self) -> str:
        """Build initial status string including ML model, brightness, and Accessibility status."""
        if not self.system_ctrl.has_macos_accessibility():
            return (
                "WARNING: macOS Accessibility permission is OFF for Terminal — "
                "Enable it in System Settings > Privacy & Security > Accessibility and restart Terminal."
            )
        ml_note = (
            "ML model loaded"
            if self.engine.has_ml_model
            else "ML model not trained yet (using rule fallback; use ML Training tab)"
        )
        if not self.system_ctrl.brightness_available:
            return f"{ml_note} | {self.system_ctrl.brightness_status_message}"
        return f"Ready ({self.system_ctrl.os_name}) | {ml_note}"

    def _on_mode_selected(self, mode: str) -> None:
        self.mode_manager.set_mode(mode)
        self.mouse_ctrl.rest()
        self.canvas_ctrl.lift_pen()
        self.stabilizer.reset()
        self._last_action_text = f"Mode -> {mode}"
        if mode == "CANVAS":
            self.tabview.set("Air Canvas")
        elif self.tabview.get() == "Air Canvas":
            self.tabview.set("Live Control")

    def _on_camera_changed(self, value: str) -> None:
        self.camera_index = int(value)
        if self._running:
            self._stop_camera()
            self._start_camera()

    def _on_sens_change(self, val: float) -> None:
        self.mouse_ctrl.update_settings(sensitivity=val)
        self.lbl_sens.configure(text=f"Cursor Sensitivity: {val:.2f}")

    def _on_smooth_change(self, val: float) -> None:
        self.mouse_ctrl.update_settings(smoothing_alpha=val)
        self.lbl_smooth.configure(text=f"Smoothing Alpha: {val:.2f}")

    def _on_pinch_change(self, val: float) -> None:
        self.engine.pinch_threshold = float(val)
        self.lbl_pinch.configure(text=f"Click/Pinch Threshold: {val:.2f}")

    def _on_hold_change(self, val: float) -> None:
        frames = int(round(val))
        self.stabilizer.hold_frames = frames
        self.lbl_hold.configure(text=f"Hold Frames: {frames}")

    def toggle_running(self) -> None:
        """Start or stop webcam capture and gesture processing."""
        if self._running:
            self._stop_camera()
        else:
            self._start_camera()

    def _start_camera(self) -> None:
        cam_cfg = self.config.get("camera", {})
        self.camera = Camera(
            camera_index=self.camera_index,
            width=int(cam_cfg.get("width", 640)),
            height=int(cam_cfg.get("height", 480)),
            fps=int(cam_cfg.get("fps", 30)),
            mirror=bool(cam_cfg.get("mirror", True)),
        )
        if not self.camera.start():
            err = self.camera.error_message or "Could not open webcam."
            self.status_label.configure(text=err, text_color=self.TEXT_ERROR)
            self.camera = None
            return

        self._running = True
        self._prev_time = time.perf_counter()
        with self._frame_lock:
            self._latest_annotated_frame = None
        while not self._ui_queue.empty():
            try:
                self._ui_queue.get_nowait()
            except queue.Empty:
                break

        self.start_btn.configure(
            text="Stop Camera",
            fg_color=self.ACCENT_RED,
            hover_color=self.ACCENT_RED_HOVER,
        )
        self.header_badge.configure(
            text="  ● Live Tracking Active  ",
            text_color=self.TEXT_SUCCESS,
            fg_color="#DCFCE7",
        )
        self.status_label.configure(
            text=f"Running on camera {self.camera_index} ({self.system_ctrl.os_name})",
            text_color=self.TEXT_SUCCESS,
        )
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()
        self._schedule_ui_tick()

    def _stop_camera(self) -> None:
        self._running = False
        if self._after_id is not None:
            self.after_cancel(self._after_id)
            self._after_id = None

        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.5)
        self._worker_thread = None

        self.mouse_ctrl.rest()
        self.canvas_ctrl.lift_pen()
        self.stabilizer.reset()
        self.extractor.reset_motion_history()

        if self.camera is not None:
            self.camera.release()
            self.camera = None

        with self._frame_lock:
            self._latest_annotated_frame = None

        self.start_btn.configure(
            text="Start Camera",
            fg_color=self.ACCENT_BLUE,
            hover_color=self.ACCENT_BLUE_HOVER,
        )
        self.header_badge.configure(
            text="  ● Camera Stopped  ",
            text_color=self.TEXT_SECONDARY,
            fg_color=self.BG_SUBTLE,
        )
        self.preview_label.configure(
            image=None,
            text="Camera is stopped.\nClick 'Start Camera' to begin.",
        )
        self._preview_image = None

    def _schedule_ui_tick(self) -> None:
        if self._running:
            self._after_id = self.after(25, self._ui_tick)

    def _required_hold_seconds(self, gesture: Optional[str]) -> float:
        """Return configured hold seconds for timed global/presentation gestures."""
        stab_cfg = self.config.get("stabilizer", {})
        if gesture == "three_fingers":
            return float(stab_cfg.get("mode_switch_hold_sec", 1.0))
        if gesture == "safety_lock":
            return float(stab_cfg.get("safety_lock_hold_sec", 1.5))
        mode = self.mode_manager.current_mode
        if mode == "MEDIA" and gesture == "open_palm":
            return float(stab_cfg.get("mode_switch_hold_sec", 1.0))
        if mode == "PRESENTATION" and gesture in ("open_palm", "fist"):
            return float(stab_cfg.get("presentation_hold_sec", 1.5))
        if mode == "CANVAS" and gesture == "open_palm":
            return float(stab_cfg.get("presentation_hold_sec", 1.5))
        return 0.0

    def _worker_loop(self) -> None:
        """Background thread: capture, MediaPipe inference, gesture logic, and actions."""
        while self._running and self.camera is not None:
            if self.camera.error_message:
                self._ui_queue.put(("camera_error", self.camera.error_message))
                break

            ok, frame = self.camera.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue

            now = time.perf_counter()
            dt = now - self._prev_time
            self._prev_time = now
            if dt > 0:
                inst_fps = 1.0 / dt
                self._fps = (
                    0.85 * self._fps + 0.15 * inst_fps if self._fps > 0 else inst_fps
                )

            self._frame_counter += 1
            if self._frame_counter % 30 == 0 and self._fps > 0:
                self.logger.log_fps(self._fps)

            hand_data = self.detector.detect(frame)
            raw_gesture: Optional[str] = None
            confidence = 0.0
            features: Optional[HandFeatures] = None
            hold_progress = 0.0

            if hand_data is not None:
                self.detector.draw_landmarks(frame, hand_data)
                features = self.extractor.extract(hand_data)

                if self._ml_capture_remaining > 0:
                    self._record_ml_sample(features)

                raw_gesture, confidence = self.engine.recognize(features)

                potential_action = self.mode_manager.resolve_action(raw_gesture)
                is_continuous = potential_action in self.CONTINUOUS_ACTIONS
                req_hold = self._required_hold_seconds(raw_gesture)

                custom_cd: Optional[float] = None
                if potential_action in ("SET_VOLUME", "SET_BRIGHTNESS"):
                    custom_cd = float(
                        self.config.get("media", {}).get("continuous_cooldown_sec", 0.08)
                    )

                stab = self.stabilizer.update(
                    raw_gesture,
                    required_hold_sec=req_hold,
                    is_continuous=is_continuous,
                    custom_cooldown_sec=custom_cd,
                    require_release=(potential_action in self.TOGGLE_ACTIONS),
                )
                hold_progress = stab.hold_progress

                if stab.triggered and stab.gesture is not None:
                    action = self.mode_manager.resolve_action(stab.gesture)
                    if action is not None:
                        self._execute_action(action, stab.gesture, features)
                else:
                    if potential_action != "LEFT_CLICK_DRAG":
                        self.mouse_ctrl.release_drag()
                    if potential_action not in ("DRAW", "HOVER"):
                        self.canvas_ctrl.lift_pen()
            else:
                self.extractor.reset_motion_history()
                self.stabilizer.reset()
                self.mouse_ctrl.rest()
                self.canvas_ctrl.lift_pen()
                self._last_action_text = "No hand"

            status_note = None
            if (
                not self.system_ctrl.brightness_available
                and self.mode_manager.current_mode == "MEDIA"
            ):
                status_note = "Brightness unavailable on this display"

            self.overlay.draw(
                frame=frame,
                mode=self.mode_manager.current_mode,
                safety_locked=self.mode_manager.safety_locked,
                gesture=raw_gesture,
                confidence=confidence,
                action_text=self._last_action_text,
                fps=self._fps,
                hold_progress=hold_progress,
                status_note=status_note,
            )

            with self._frame_lock:
                self._latest_annotated_frame = frame

            time.sleep(0.002)

    def _ui_tick(self) -> None:
        """Main-thread UI updater: drains worker events and renders latest preview."""
        if not self._running:
            return

        while True:
            try:
                event, payload = self._ui_queue.get_nowait()
            except queue.Empty:
                break

            if event == "camera_error":
                self.status_label.configure(text=str(payload), text_color=self.TEXT_ERROR)
                self._stop_camera()
                return
            if event == "mode_changed":
                self.mode_selector.set(payload)
                if payload == "CANVAS":
                    self.tabview.set("Air Canvas")
                elif self.tabview.get() == "Air Canvas":
                    self.tabview.set("Live Control")
            elif event == "status":
                msg, color = payload
                self.status_label.configure(text=msg, text_color=color)
            elif event == "canvas_status":
                msg, color = payload
                self.canvas_status_label.configure(text=msg, text_color=color)
            elif event == "brightness_disabled":
                self.var_brightness_enabled.set(False)
                self.brightness_switch.configure(state="disabled")
                self.status_label.configure(text=str(payload), text_color=self.TEXT_WARN)
            elif event == "ml_refresh":
                self._refresh_ml_status()

        frame = None
        with self._frame_lock:
            if self._latest_annotated_frame is not None:
                frame = self._latest_annotated_frame
                self._latest_annotated_frame = None

        if frame is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            ctk_img = ctk.CTkImage(
                light_image=pil_img,
                dark_image=pil_img,
                size=(self.preview_width, self.preview_height),
            )
            self._preview_image = ctk_img
            self.preview_label.configure(image=ctk_img, text="")

            if self.tabview.get() == "Air Canvas" or self._popout_win is not None:
                self._refresh_canvas_display(pip_frame=frame)

        self._schedule_ui_tick()

    def _execute_action(self, action: str, gesture: str, features: HandFeatures) -> None:
        """Dispatch a stabilized gesture action to the matching controller."""
        mode = self.mode_manager.current_mode
        try:
            if action == "TOGGLE_SAFETY_LOCK":
                locked = self.mode_manager.toggle_safety_lock()
                self.mouse_ctrl.rest()
                self._last_action_text = "Safety LOCKED" if locked else "Safety UNLOCKED"
                self.logger.log_action(mode, gesture, action)
                return

            if action == "CYCLE_MODE":
                new_mode = self.mode_manager.cycle_mode()
                self.mouse_ctrl.rest()
                self.canvas_ctrl.lift_pen()
                self._ui_queue.put(("mode_changed", new_mode))
                self._last_action_text = f"Mode -> {new_mode}"
                self.logger.log_action(new_mode, gesture, action)
                return

            # Mouse actions
            if action == "MOVE_CURSOR" and self.var_mouse_enabled.get():
                self.mouse_ctrl.release_drag()
                self.mouse_ctrl.reset_scroll()
                self.mouse_ctrl.move_cursor(*features.index_tip)
                self._last_action_text = "Move Cursor"
                self._log_continuous(mode, gesture, action)
            elif action == "LEFT_CLICK_DRAG" and self.var_mouse_enabled.get():
                self.mouse_ctrl.reset_scroll()
                self._last_action_text = self.mouse_ctrl.start_or_continue_drag(
                    *features.index_tip
                )
                self._log_continuous(mode, gesture, action)
            elif action == "RIGHT_CLICK" and self.var_mouse_enabled.get():
                self.mouse_ctrl.right_click()
                self._last_action_text = "Right Click"
                self.logger.log_action(mode, gesture, action)
            elif action == "SCROLL" and self.var_mouse_enabled.get():
                self.mouse_ctrl.scroll(features.index_tip[1])
                self._last_action_text = "Scroll"
                self._log_continuous(mode, gesture, action)
            elif action == "REST":
                self.mouse_ctrl.rest()
                self._last_action_text = "Rest"

            # Media actions
            elif action == "PLAY_PAUSE" and self.var_media_enabled.get():
                self.system_ctrl.play_pause()
                self._last_action_text = "Play / Pause"
                self.logger.log_action(mode, gesture, action)
            elif action == "NEXT_TRACK" and self.var_media_enabled.get():
                self.system_ctrl.next_track()
                self._last_action_text = "Next Track"
                self.logger.log_action(mode, gesture, action)
            elif action == "PREVIOUS_TRACK" and self.var_media_enabled.get():
                self.system_ctrl.previous_track()
                self._last_action_text = "Previous Track"
                self.logger.log_action(mode, gesture, action)
            elif action == "SET_VOLUME" and self.var_volume_enabled.get():
                vol = self.system_ctrl.set_volume_from_pinch(features.pinch_thumb_index)
                self._last_action_text = f"Volume {vol}%" if vol is not None else "Volume"
                self._log_continuous(mode, gesture, action)
            elif action == "MUTE_UNMUTE" and self.var_volume_enabled.get():
                self.system_ctrl.toggle_mute()
                self._last_action_text = "Mute / Unmute"
                self.logger.log_action(mode, gesture, action)
            elif action == "SET_BRIGHTNESS":
                if not self.var_brightness_enabled.get() or not self.system_ctrl.brightness_available:
                    self._last_action_text = "Brightness Disabled"
                    if not self.system_ctrl.brightness_available:
                        self._ui_queue.put(
                            (
                                "brightness_disabled",
                                self.system_ctrl.brightness_status_message,
                            )
                        )
                    return
                level = self.system_ctrl.set_brightness_from_pinch(
                    features.pinch_thumb_index
                )
                if level is None and not self.system_ctrl.brightness_available:
                    self._ui_queue.put(
                        (
                            "brightness_disabled",
                            self.system_ctrl.brightness_status_message,
                        )
                    )
                    self._last_action_text = "Brightness Unsupported"
                else:
                    self._last_action_text = f"Brightness {level}%"
                    self._log_continuous(mode, gesture, action)

            # Presentation actions
            elif action == "NEXT_SLIDE" and self.var_presentation_enabled.get():
                self.presentation_ctrl.next_slide()
                self._last_action_text = "Next Slide"
                self.logger.log_action(mode, gesture, action)
            elif action == "PREVIOUS_SLIDE" and self.var_presentation_enabled.get():
                self.presentation_ctrl.previous_slide()
                self._last_action_text = "Previous Slide"
                self.logger.log_action(mode, gesture, action)
            elif action == "START_SLIDESHOW" and self.var_presentation_enabled.get():
                self.presentation_ctrl.start_slideshow()
                self._last_action_text = "Start Slideshow (F5)"
                self.logger.log_action(mode, gesture, action)
            elif action == "EXIT_SLIDESHOW" and self.var_presentation_enabled.get():
                self.presentation_ctrl.exit_slideshow()
                self._last_action_text = "Exit Slideshow (Esc)"
                self.logger.log_action(mode, gesture, action)

            # Air Canvas actions
            elif action == "DRAW" and self.var_canvas_enabled.get():
                self.canvas_ctrl.draw_at(*features.index_tip)
                self._last_action_text = f"Draw ({self.canvas_ctrl.current_color_name})"
                self._log_continuous(mode, gesture, action)
            elif action == "HOVER" and self.var_canvas_enabled.get():
                self.canvas_ctrl.hover_at(*features.index_tip)
                self._last_action_text = "Canvas Hover"
            elif action == "CYCLE_COLOR" and self.var_canvas_enabled.get():
                cname = self.canvas_ctrl.cycle_color()
                self._last_action_text = f"Pen Color -> {cname}"
                self.logger.log_action(mode, gesture, action)
            elif action == "UNDO_STROKE" and self.var_canvas_enabled.get():
                undone = self.canvas_ctrl.undo()
                self._last_action_text = "Undo Stroke" if undone else "Nothing to Undo"
                if undone:
                    self.logger.log_action(mode, gesture, action)
            elif action == "CLEAR_CANVAS" and self.var_canvas_enabled.get():
                self.canvas_ctrl.clear()
                self._last_action_text = "Canvas Cleared"
                self.logger.log_action(mode, gesture, action)
            elif action == "SAVE_CANVAS" and self.var_canvas_enabled.get():
                saved = self.canvas_ctrl.save_png(self.data_dir)
                self._last_action_text = f"Saved {saved.name}"
                self._ui_queue.put(
                    (
                        "canvas_status",
                        (f"Saved whiteboard snapshot to {saved}", self.TEXT_SUCCESS),
                    )
                )
                self.logger.log_action(mode, gesture, action)

        except pyautogui.FailSafeException:
            self.mouse_ctrl.rest()
            if not self.mode_manager.safety_locked:
                self.mode_manager.toggle_safety_lock()
            self._last_action_text = "FailSafe Triggered (LOCKED)"
            self._ui_queue.put(
                (
                    "status",
                    (
                        "PyAutoGUI FailSafe triggered at screen corner — Safety Lock ON.",
                        self.TEXT_WARN,
                    ),
                )
            )

    def _log_continuous(self, mode: str, gesture: str, action: str) -> None:
        """Throttle continuous action logging to SQLite (at most once every 2.0s)."""
        now = time.monotonic()
        last = self._last_logged_continuous.get(action, 0.0)
        if now - last >= 2.0:
            self._last_logged_continuous[action] = now
            self.logger.log_action(mode, gesture, action)

    def _refresh_logs_tab(self) -> None:
        """Reload usage report summary and recent action rows from SQLite."""
        report = self.logger.get_usage_report()
        top_str = ", ".join(
            f"{item['gesture']} ({item['count']})"
            for item in report["most_used_gestures"]
        ) or "None yet"

        summary = (
            f"Total Actions: {report['total_actions']}  |  "
            f"Sessions: {report['total_sessions']}  |  "
            f"Actions/Session: {report['actions_per_session']}  |  "
            f"Avg FPS: {report['average_fps']}\n"
            f"Most Used Gestures: {top_str}"
        )
        self.report_label.configure(text=summary)

        logs = self.logger.get_recent_logs(limit=60)
        self.logs_textbox.configure(state="normal")
        self.logs_textbox.delete("1.0", "end")
        if not logs:
            self.logs_textbox.insert("1.0", "No actions logged yet.")
        else:
            header = f"{'Timestamp':<20} {'Session':<10} {'Mode':<14} {'Gesture':<20} Action\n"
            rows = [header, "-" * 86 + "\n"]
            for row in logs:
                rows.append(
                    f"{row['timestamp']:<20} {row['session_id']:<10} "
                    f"{row['mode']:<14} {row['gesture']:<20} {row['action']}\n"
                )
            self.logs_textbox.insert("1.0", "".join(rows))
        self.logs_textbox.configure(state="disabled")

    def _clear_logs(self) -> None:
        self.logger.clear_logs()
        self._refresh_logs_tab()

    def _canvas_set_color(self, idx: int) -> None:
        cname = self.canvas_ctrl.set_color_index(idx)
        self.canvas_status_label.configure(text=f"Pen color set to {cname}")
        self._refresh_canvas_display()

    def _canvas_brush_changed(self, val: float) -> None:
        self.canvas_ctrl.set_brush_size(int(round(val)))
        self._refresh_canvas_display()

    def _canvas_undo(self) -> None:
        self.canvas_ctrl.undo()
        self._refresh_canvas_display()

    def _canvas_clear(self) -> None:
        self.canvas_ctrl.clear()
        self.canvas_status_label.configure(text="Canvas cleared.")
        self._refresh_canvas_display()

    def _canvas_toggle_theme(self) -> None:
        dark = self.canvas_ctrl.toggle_dark_mode()
        self.canvas_status_label.configure(
            text="Switched to Dark Board." if dark else "Switched to Light Whiteboard."
        )
        self._refresh_canvas_display()

    def _canvas_save(self) -> None:
        saved = self.canvas_ctrl.save_png(self.data_dir)
        self.canvas_status_label.configure(
            text=f"Saved whiteboard PNG: {saved}",
            text_color=self.TEXT_SUCCESS,
        )

    def _toggle_popout_canvas(self) -> None:
        """Open or close a clean standalone Whiteboard window for screen-sharing."""
        if self._popout_win is not None and self._popout_win.winfo_exists():
            self._close_popout_canvas()
            return

        win = ctk.CTkToplevel(self)
        win.title("Air Canvas Whiteboard (Share in Meetings)")
        win.geometry(f"{self.canvas_ctrl.width + 20}x{self.canvas_ctrl.height + 20}")
        win.protocol("WM_DELETE_WINDOW", self._close_popout_canvas)

        lbl = ctk.CTkLabel(win, text="")
        lbl.pack(fill="both", expand=True, padx=10, pady=10)
        self._popout_win = win
        self._popout_label = lbl
        self._refresh_canvas_display()

    def _close_popout_canvas(self) -> None:
        if self._popout_win is not None:
            try:
                self._popout_win.destroy()
            except Exception:
                pass
        self._popout_win = None
        self._popout_label = None
        self._popout_image = None

    def _refresh_canvas_display(self, pip_frame: Optional[Any] = None) -> None:
        """Render Air Canvas image into the embedded tab and optional pop-out window."""
        pip = pip_frame if self.var_canvas_pip.get() else None
        board_bgr = self.canvas_ctrl.render(pip_frame=pip, show_hud=True)
        rgb = cv2.cvtColor(board_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        ctk_img = ctk.CTkImage(
            light_image=pil_img,
            dark_image=pil_img,
            size=(920, 518),
        )
        self._canvas_image = ctk_img
        self.canvas_label.configure(image=ctk_img, text="")

        if (
            self._popout_win is not None
            and self._popout_win.winfo_exists()
            and self._popout_label is not None
        ):
            clean_bgr = self.canvas_ctrl.render(pip_frame=None, show_hud=False)
            clean_pil = Image.fromarray(cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB))
            pop_img = ctk.CTkImage(
                light_image=clean_pil,
                dark_image=clean_pil,
                size=(self.canvas_ctrl.width, self.canvas_ctrl.height),
            )
            self._popout_image = pop_img
            self._popout_label.configure(image=pop_img, text="")

    def _ensure_ml_csv_header(self) -> None:
        self._ml_csv_path.parent.mkdir(parents=True, exist_ok=True)
        if self._ml_csv_path.exists() and self._ml_csv_path.stat().st_size > 0:
            return
        header = ["label"]
        for idx in range(21):
            header.extend([f"x{idx}", f"y{idx}", f"z{idx}"])
        with self._ml_csv_path.open("w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(header)

    def _start_ml_capture(self) -> None:
        if not self._running:
            self.ml_status_label.configure(
                text="Start the camera first on the Live Control tab!",
                text_color=self.TEXT_ERROR,
            )
            return
        self._ensure_ml_csv_header()
        self._ml_capture_label = self.ml_label_menu.get()
        self._ml_capture_remaining = 25
        self.ml_status_label.configure(
            text=f"Capturing 25 samples for '{self._ml_capture_label}'...",
            text_color=self.TEXT_WARN,
        )

    def _record_ml_sample(self, features: HandFeatures) -> None:
        row = [self._ml_capture_label] + features.normalized_landmarks_vector
        with self._ml_csv_path.open("a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(row)
        self._ml_capture_remaining -= 1
        if self._ml_capture_remaining == 0:
            self._ui_queue.put(("ml_refresh", None))

    def _refresh_ml_status(self) -> None:
        model_state = "Model loaded" if self.engine.has_ml_model else "Model not trained"
        if not self._ml_csv_path.exists():
            self.ml_status_label.configure(
                text=f"{model_state} | 0 CSV samples", text_color=self.TEXT_INFO
            )
            return
        try:
            df = pd.read_csv(self._ml_csv_path)
            counts = df["label"].value_counts().to_dict() if not df.empty else {}
            summary = ", ".join(f"{k}: {v}" for k, v in counts.items()) or "empty"
            self.ml_status_label.configure(
                text=f"{model_state} | Total: {len(df)} ({summary})",
                text_color=self.TEXT_SUCCESS if self.engine.has_ml_model else self.TEXT_INFO,
            )
        except Exception:
            self.ml_status_label.configure(text=model_state, text_color=self.TEXT_INFO)

    def _train_ml_model(self) -> None:
        ok, report = train_model_with_report(
            csv_path=self._ml_csv_path, model_path=self._ml_model_path
        )
        if ok:
            self.engine.model_path = self._ml_model_path
            self.engine.reload_model()
            self.status_label.configure(
                text=self._initial_status_text(), text_color=self.TEXT_SUCCESS
            )
        self._refresh_ml_status()
        self.ml_report_textbox.configure(state="normal")
        self.ml_report_textbox.delete("1.0", "end")
        self.ml_report_textbox.insert("1.0", report)
        self.ml_report_textbox.configure(state="disabled")

    def on_close(self) -> None:
        """Release camera, MediaPipe detector, mouse drag, and SQLite on exit."""
        self._close_popout_canvas()
        self._stop_camera()
        self.detector.close()
        self.logger.close()
        self.destroy()
