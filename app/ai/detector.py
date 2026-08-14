"""YOLO-based object detector with litter class mapping."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from app.ai.class_mapping import MappedDetection, map_class
from app.config import Settings

logger = logging.getLogger(__name__)


class DetectorError(Exception):
    """Raised when the detector cannot load or run inference."""


class LitterDetector:
    """Wraps Ultralytics YOLO for litter-related object detection."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.model = None
        self.model_name = ""
        self.use_custom_model = False
        self.is_loaded = False
        self.last_error: Optional[str] = None
        self.class_names: dict[int, str] = {}

    def load(self) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise DetectorError(
                "Ultralytics is not installed. Run: pip install ultralytics"
            ) from exc

        model_path = self._resolve_model_path()
        try:
            self.model = YOLO(str(model_path))
            self.model_name = model_path.name
            names = getattr(self.model, "names", {}) or {}
            self.class_names = {int(k): str(v) for k, v in names.items()}
            self.use_custom_model = self._detect_custom_model()
            self.is_loaded = True
            self.last_error = None
            logger.info("Loaded model: %s (custom=%s)", model_path, self.use_custom_model)
        except Exception as exc:
            self.is_loaded = False
            self.last_error = str(exc)
            raise DetectorError(f"Failed to load model at {model_path}: {exc}") from exc

    def _resolve_model_path(self) -> Path:
        path = self.settings.resolved_model_path
        if path.exists():
            return path

        # Auto-download default model when missing (requires internet once).
        default_name = path.name or "yolo11n.pt"
        logger.info("Model not found at %s. Attempting to download %s...", path, default_name)
        try:
            from ultralytics import YOLO

            path.parent.mkdir(parents=True, exist_ok=True)
            downloaded = YOLO(default_name)
            src = Path(getattr(downloaded, "ckpt_path", default_name))
            if src.exists() and src.resolve() != path.resolve():
                shutil.copy2(src, path)
            elif not path.exists():
                # Ultralytics may cache in user dir; try common location
                cache = Path.home() / ".cache" / "ultralytics" / default_name
                if cache.exists():
                    shutil.copy2(cache, path)
                else:
                    # Save from loaded model weights path
                    if hasattr(downloaded, "ckpt_path") and Path(downloaded.ckpt_path).exists():
                        shutil.copy2(downloaded.ckpt_path, path)
            return path if path.exists() else Path(downloaded.ckpt_path)
        except Exception as exc:
            raise DetectorError(
                f"Model missing at {path} and auto-download failed: {exc}. "
                "Connect to the internet once or place yolo11n.pt in models/."
            ) from exc

    def _detect_custom_model(self) -> bool:
        """Heuristic: custom litter models use litter-specific class names."""
        from app.ai.class_mapping import CUSTOM_LITTER_CLASSES

        model_classes = {v.lower() for v in self.class_names.values()}
        overlap = model_classes & CUSTOM_LITTER_CLASSES
        # If most classes are litter-specific, treat as custom model
        return len(overlap) >= 3 and len(overlap) >= len(model_classes) * 0.5

    def detect(self, frame: np.ndarray) -> list[MappedDetection]:
        if not self.is_loaded or self.model is None:
            raise DetectorError("Detector is not loaded")

        try:
            results = self.model.predict(
                source=frame,
                conf=self.settings.confidence_threshold,
                imgsz=self.settings.inference_size,
                verbose=False,
            )
        except Exception as exc:
            self.last_error = str(exc)
            raise DetectorError(f"Inference failed: {exc}") from exc

        detections: list[MappedDetection] = []
        if not results:
            return detections

        result = results[0]
        boxes = result.boxes
        if boxes is None:
            return detections

        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            raw_class = self.class_names.get(cls_id, str(cls_id))
            litter_class = map_class(raw_class, self.use_custom_model)
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            detections.append(
                MappedDetection(
                    raw_class=raw_class,
                    litter_class=litter_class,
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                    is_litter=litter_class is not None,
                )
            )
        return detections

    def annotate_frame(
        self,
        frame: np.ndarray,
        detections: list[MappedDetection],
        fps: float = 0.0,
        inference_ms: float = 0.0,
        litter_count: int = 0,
    ) -> np.ndarray:
        annotated = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            if det.is_litter:
                color = (46, 204, 113)  # green for litter-related
                label = f"{det.litter_class} {det.confidence:.2f}"
            else:
                color = (100, 100, 100)  # gray for generic objects
                label = f"{det.raw_class} {det.confidence:.2f}"

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(
                annotated,
                label,
                (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )

        # HUD overlay
        hud_lines = [
            f"FPS: {fps:.1f}",
            f"Inference: {inference_ms:.0f} ms",
            f"Litter visible: {litter_count}",
            "Mode: Prototype (COCO generic detection)" if not self.use_custom_model else "Mode: Custom litter model",
        ]
        y = 24
        for line in hud_lines:
            cv2.putText(
                annotated,
                line,
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                line,
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (46, 204, 113),
                1,
                cv2.LINE_AA,
            )
            y += 22

        return annotated
