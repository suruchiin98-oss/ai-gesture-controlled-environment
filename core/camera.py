"""Threaded webcam capture module with graceful error handling."""

from __future__ import annotations

import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np


class Camera:
    """Reads webcam frames continuously in a background thread for low latency."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        mirror: bool = True,
    ) -> None:
        """Initialize camera configuration without opening hardware yet.

        Args:
            camera_index: OpenCV camera device index (0 for default webcam).
            width: Desired frame width in pixels.
            height: Desired frame height in pixels.
            fps: Target capture frames per second.
            mirror: Whether to horizontally flip frames so movement feels natural.
        """
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        self.mirror = mirror

        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._running = False

        self._latest_frame: Optional[np.ndarray] = None
        self._has_frame = False
        self._error_message: Optional[str] = None
        self._consecutive_failures = 0

    @property
    def is_running(self) -> bool:
        """Return True while the capture thread is active."""
        return self._running

    @property
    def error_message(self) -> Optional[str]:
        """Return the latest camera error message, if any."""
        return self._error_message

    def start(self) -> bool:
        """Open the webcam and start the background reader thread.

        Returns:
            True if the camera opened successfully, False otherwise.
        """
        if self._running:
            return True

        self._error_message = None
        self._consecutive_failures = 0

        try:
            cap = cv2.VideoCapture(self.camera_index)
            if not cap or not cap.isOpened():
                self._error_message = (
                    f"Camera index {self.camera_index} not found or busy. "
                    "Check webcam connection and permissions."
                )
                if cap is not None:
                    cap.release()
                return False

            # Request configured resolution and FPS (hardware may choose nearest supported).
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)

            self._cap = cap
            self._running = True
            self._thread = threading.Thread(target=self._capture_loop, daemon=True)
            self._thread.start()
            return True
        except Exception as exc:
            self._error_message = f"Failed to start camera: {exc}"
            self.release()
            return False

    def _capture_loop(self) -> None:
        """Continuously grab frames from OpenCV on a worker thread."""
        max_failures = 30
        while self._running and self._cap is not None:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                self._consecutive_failures += 1
                if self._consecutive_failures >= max_failures:
                    self._error_message = (
                        "Webcam stopped sending frames (disconnected or busy)."
                    )
                    self._running = False
                    break
                time.sleep(0.02)
                continue

            self._consecutive_failures = 0
            if self.mirror:
                frame = cv2.flip(frame, 1)

            with self._lock:
                self._latest_frame = frame
                self._has_frame = True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Return a copy of the most recent captured frame.

        Returns:
            Tuple (success, frame). Frame is None if no frame is available yet.
        """
        with self._lock:
            if not self._has_frame or self._latest_frame is None:
                return False, None
            return True, self._latest_frame.copy()

    def release(self) -> None:
        """Stop the capture thread and safely release the OpenCV VideoCapture."""
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None

        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

        with self._lock:
            self._latest_frame = None
            self._has_frame = False

    def __enter__(self) -> "Camera":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
