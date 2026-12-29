"""Threaded webcam capture module using OpenCV.

All frames remain strictly in volatile memory (RAM) for local real-time
inference and are never saved to disk or transmitted over a network.
"""

import platform
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np


class CameraError(RuntimeError):
    """Raised when the webcam cannot be opened or fails unexpectedly."""


class CameraManager:
    """Manages non-blocking live webcam capture on a background thread."""

    def __init__(
        self,
        camera_index: int = 0,
        frame_width: int = 640,
        frame_height: int = 480,
    ) -> None:
        self.camera_index = camera_index
        self.frame_width = frame_width
        self.frame_height = frame_height

        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._running = False
        self._latest_frame: Optional[np.ndarray] = None
        self._last_error: Optional[str] = None
        self._fps: float = 0.0

    @property
    def is_running(self) -> bool:
        """Return True when the capture loop is actively running."""
        return self._running

    @property
    def fps(self) -> float:
        """Return the measured camera capture rate in frames per second."""
        return self._fps

    @property
    def last_error(self) -> Optional[str]:
        """Return the most recent capture error message, if any."""
        return self._last_error

    def _open_capture(self, index: int) -> cv2.VideoCapture:
        """Open VideoCapture using the best backend for the current OS."""
        if platform.system() == "Windows":
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap
            cap.release()
        return cv2.VideoCapture(index)

    def start(self, camera_index: Optional[int] = None) -> None:
        """Open the webcam and start the background capture thread."""
        if self._running:
            return

        if camera_index is not None:
            self.camera_index = camera_index

        self._last_error = None
        cap = self._open_capture(self.camera_index)
        if not cap.isOpened():
            cap.release()
            raise CameraError(
                f"Unable to open camera at index {self.camera_index}. "
                "Please check that your webcam is connected and not used by another app."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            cap.release()
            raise CameraError(
                f"Camera index {self.camera_index} opened, but failed to return a video frame."
            )

        with self._lock:
            self._latest_frame = first_frame

        self._cap = cap
        self._running = True
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="WebcamCaptureThread",
            daemon=True,
        )
        self._thread.start()

    def _capture_loop(self) -> None:
        """Continuously read frames in the background to prevent GUI lag."""
        frame_count = 0
        window_start = time.perf_counter()
        consecutive_failures = 0

        while self._running and self._cap is not None:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= 15:
                    self._last_error = (
                        "Lost signal from webcam. Please reconnect and restart the camera."
                    )
                    self._running = False
                    break
                time.sleep(0.02)
                continue

            consecutive_failures = 0
            with self._lock:
                self._latest_frame = frame

            frame_count += 1
            elapsed = time.perf_counter() - window_start
            if elapsed >= 0.5:
                self._fps = frame_count / elapsed
                frame_count = 0
                window_start = time.perf_counter()

            # Yield briefly so CPU usage stays reasonable
            time.sleep(0.002)

    def read_frame(self, mirror: bool = True) -> Tuple[bool, Optional[np.ndarray]]:
        """Return a thread-safe copy of the most recent captured frame."""
        with self._lock:
            if self._latest_frame is None:
                return False, None
            frame = self._latest_frame.copy()

        if mirror:
            frame = cv2.flip(frame, 1)
        return True, frame

    def stop(self) -> None:
        """Stop the background capture loop and release the webcam device."""
        self._running = False

        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None

        if self._cap is not None:
            self._cap.release()
            self._cap = None

        with self._lock:
            self._latest_frame = None
        self._fps = 0.0
