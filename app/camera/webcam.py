"""USB webcam and demo video capture."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from app.config import Settings

logger = logging.getLogger(__name__)


class CameraError(Exception):
    """Raised when the camera cannot be opened or read."""


class WebcamCapture:
    """Captures frames from a USB webcam or demo video file."""

    def __init__(self, settings: Settings, demo_mode: bool = False):
        self.settings = settings
        self.demo_mode = demo_mode
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_open = False
        self.last_error: Optional[str] = None
        self.source_label = ""

    def open(self) -> None:
        self.close()

        if self.demo_mode:
            video_path = Path(self.settings.demo_video_path)
            if not video_path.is_absolute():
                from app.config import BASE_DIR

                video_path = BASE_DIR / video_path
            if not video_path.exists():
                raise CameraError(
                    f"Demo video not found at {video_path}. "
                    "Place a sample video at data/demo/sample.mp4 or use a webcam."
                )
            self.cap = cv2.VideoCapture(str(video_path))
            self.source_label = f"Demo: {video_path.name}"
        else:
            self.cap = cv2.VideoCapture(self.settings.camera_index, cv2.CAP_DSHOW)
            self.source_label = f"USB Webcam (index {self.settings.camera_index})"

        if not self.cap or not self.cap.isOpened():
            self.is_open = False
            self.last_error = "Camera unavailable"
            raise CameraError(
                f"Could not open {self.source_label}. "
                "Check USB connection or try a different CAMERA_INDEX."
            )

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.camera_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.camera_height)
        self.is_open = True
        self.last_error = None
        logger.info("Camera opened: %s", self.source_label)

    def read(self) -> Optional[np.ndarray]:
        if not self.cap or not self.is_open:
            self.last_error = "Camera not open"
            return None

        ok, frame = self.cap.read()
        if not ok or frame is None:
            if self.demo_mode and self.cap is not None:
                # Loop demo video
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()
                if ok and frame is not None:
                    return frame
            self.last_error = "Failed to read frame"
            return None

        self.last_error = None
        return frame

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.is_open = False

    def restart(self, settings: Settings, demo_mode: Optional[bool] = None) -> None:
        self.settings = settings
        if demo_mode is not None:
            self.demo_mode = demo_mode
        self.open()
