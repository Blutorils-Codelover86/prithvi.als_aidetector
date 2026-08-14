"""Background detection pipeline and shared runtime state."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from app.ai.detector import DetectorError, LitterDetector
from app.camera.webcam import CameraError, WebcamCapture
from app.config import Settings
from app.events.event_manager import EventManager

logger = logging.getLogger(__name__)


@dataclass
class RuntimeState:
    settings: Settings
    demo_mode: bool = False
    detector: Optional[LitterDetector] = None
    camera: Optional[WebcamCapture] = None
    event_manager: Optional[EventManager] = None

    # Shared frame state
    lock: threading.Lock = field(default_factory=threading.Lock)
    latest_frame: Optional[np.ndarray] = None
    latest_jpeg: Optional[bytes] = None

    # Metrics
    fps: float = 0.0
    inference_ms: float = 0.0
    litter_count: int = 0
    frame_count: int = 0

    # Status
    camera_status: str = "initializing"
    ai_status: str = "initializing"
    last_error: Optional[str] = None
    is_running: bool = False

    _thread: Optional[threading.Thread] = field(default=None, repr=False)
    _stop_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def initialize(self) -> None:
        self.event_manager = EventManager(self.settings)
        self.detector = LitterDetector(self.settings)
        self.detector.load()
        self.ai_status = "ready"

        self.camera = WebcamCapture(self.settings, demo_mode=self.demo_mode)
        self.camera.open()
        self.camera_status = "connected"

    def start_processing(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._processing_loop, daemon=True)
        self._thread.start()
        self.is_running = True

    def stop_processing(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        if self.camera:
            self.camera.close()
        self.is_running = False
        self.camera_status = "stopped"

    def reload_camera(self) -> None:
        if not self.camera:
            return
        try:
            self.camera.restart(self.settings, self.demo_mode)
            self.camera_status = "connected"
            self.last_error = None
        except CameraError as exc:
            self.camera_status = "error"
            self.last_error = str(exc)
            raise

    def reload_detector(self) -> None:
        if not self.detector:
            return
        try:
            self.detector.settings = self.settings
            self.detector.load()
            self.ai_status = "ready"
            self.last_error = None
        except DetectorError as exc:
            self.ai_status = "error"
            self.last_error = str(exc)
            raise

    def apply_settings(self, new_settings: Settings) -> None:
        camera_changed = new_settings.camera_index != self.settings.camera_index
        model_changed = new_settings.model_path != self.settings.model_path
        self.settings = new_settings
        if self.event_manager:
            self.event_manager.update_settings(new_settings)
        if self.detector:
            self.detector.settings = new_settings
        if model_changed:
            self.reload_detector()
        if camera_changed and self.camera:
            self.reload_camera()

    def _processing_loop(self) -> None:
        assert self.detector and self.camera and self.event_manager

        fps_timer = time.time()
        fps_frames = 0
        frame_index = 0
        last_detections = []

        while not self._stop_event.is_set():
            frame = self.camera.read()
            if frame is None:
                self.camera_status = "error"
                self.last_error = self.camera.last_error or "No frame"
                time.sleep(0.5)
                continue

            self.camera_status = "connected"
            frame_index += 1
            run_inference = frame_index % max(1, self.settings.process_every_n_frames) == 0

            detections = last_detections
            inference_ms = self.inference_ms

            if run_inference:
                t0 = time.time()
                try:
                    detections = self.detector.detect(frame)
                    last_detections = detections
                    inference_ms = (time.time() - t0) * 1000
                    self.ai_status = "ready"
                except DetectorError as exc:
                    self.ai_status = "error"
                    self.last_error = str(exc)
                    detections = last_detections

                litter_only = [d for d in detections if d.is_litter]
                self.event_manager.process_frame(
                    frame,
                    litter_only,
                    camera_id=f"cam_{self.settings.camera_index}",
                )

            litter_count = sum(1 for d in detections if d.is_litter)
            annotated = self.detector.annotate_frame(
                frame,
                detections,
                fps=self.fps,
                inference_ms=inference_ms,
                litter_count=litter_count,
            )

            ok, jpeg = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                with self.lock:
                    self.latest_frame = annotated
                    self.latest_jpeg = jpeg.tobytes()
                    self.inference_ms = inference_ms
                    self.litter_count = litter_count
                    self.frame_count += 1

            fps_frames += 1
            elapsed = time.time() - fps_timer
            if elapsed >= 1.0:
                self.fps = fps_frames / elapsed
                fps_frames = 0
                fps_timer = time.time()

            time.sleep(0.001)

    def get_status(self) -> dict:
        return {
            "system": "ready" if self.is_running else "stopped",
            "camera": self.camera_status,
            "ai": self.ai_status,
            "camera_source": self.camera.source_label if self.camera else None,
            "model": self.detector.model_name if self.detector else None,
            "custom_model": self.detector.use_custom_model if self.detector else False,
            "detection_mode": (
                "custom_litter" if (self.detector and self.detector.use_custom_model) else "prototype_coco"
            ),
            "current_litter_count": self.litter_count,
            "fps": round(self.fps, 1),
            "inference_ms": round(self.inference_ms, 1),
            "zone": self.settings.zone_name,
            "demo_mode": self.demo_mode,
            "last_error": self.last_error,
            "frame_count": self.frame_count,
        }

    def iter_mjpeg(self):
        """Yield MJPEG multipart frames for the video feed."""
        boundary = b"--frame"
        while not self._stop_event.is_set():
            with self.lock:
                jpeg = self.latest_jpeg
            if jpeg:
                yield boundary + b"\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            time.sleep(0.033)  # ~30 fps max stream rate
