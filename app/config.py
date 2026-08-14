"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SNAPSHOTS_DIR = DATA_DIR / "snapshots"
DEMO_DIR = DATA_DIR / "demo"
MODELS_DIR = BASE_DIR / "models"
DB_PATH = DATA_DIR / "prithvi.db"

load_dotenv(BASE_DIR / ".env")


@dataclass
class Settings:
    """Runtime configuration for Prithvi."""

    camera_index: int = 0
    zone_name: str = "Main Corridor"
    confidence_threshold: float = 0.45
    min_consecutive_frames: int = 3
    event_cooldown_seconds: float = 5.0
    process_every_n_frames: int = 1
    model_path: str = "models/yolo11n.pt"
    host: str = "127.0.0.1"
    port: int = 8000
    camera_width: int = 640
    camera_height: int = 480
    inference_size: int = 416
    demo_mode: bool = False
    demo_video_path: str = "data/demo/sample.mp4"

    @property
    def resolved_model_path(self) -> Path:
        path = Path(self.model_path)
        if not path.is_absolute():
            path = BASE_DIR / path
        return path

    def update_from_dict(self, data: dict) -> None:
        mapping = {
            "camera_index": int,
            "zone_name": str,
            "confidence_threshold": float,
            "min_consecutive_frames": int,
            "event_cooldown_seconds": float,
            "process_every_n_frames": int,
            "model_path": str,
            "camera_width": int,
            "camera_height": int,
            "inference_size": int,
        }
        for key, caster in mapping.items():
            if key in data and data[key] is not None:
                setattr(self, key, caster(data[key]))

    def to_dict(self) -> dict:
        return {
            "camera_index": self.camera_index,
            "zone_name": self.zone_name,
            "confidence_threshold": self.confidence_threshold,
            "min_consecutive_frames": self.min_consecutive_frames,
            "event_cooldown_seconds": self.event_cooldown_seconds,
            "process_every_n_frames": self.process_every_n_frames,
            "model_path": self.model_path,
            "camera_width": self.camera_width,
            "camera_height": self.camera_height,
            "inference_size": self.inference_size,
        }


def load_settings() -> Settings:
    return Settings(
        camera_index=int(os.getenv("CAMERA_INDEX", "0")),
        zone_name=os.getenv("ZONE_NAME", "Main Corridor"),
        confidence_threshold=float(os.getenv("CONFIDENCE_THRESHOLD", "0.45")),
        min_consecutive_frames=int(os.getenv("MIN_CONSECUTIVE_FRAMES", "3")),
        event_cooldown_seconds=float(os.getenv("EVENT_COOLDOWN_SECONDS", "5")),
        process_every_n_frames=int(os.getenv("PROCESS_EVERY_N_FRAMES", "1")),
        model_path=os.getenv("MODEL_PATH", "models/yolo11n.pt"),
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
        camera_width=int(os.getenv("CAMERA_WIDTH", "640")),
        camera_height=int(os.getenv("CAMERA_HEIGHT", "480")),
        inference_size=int(os.getenv("INFERENCE_SIZE", "416")),
        demo_video_path=os.getenv("DEMO_VIDEO_PATH", "data/demo/sample.mp4"),
    )


def ensure_directories() -> None:
    for directory in (DATA_DIR, SNAPSHOTS_DIR, DEMO_DIR, MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
