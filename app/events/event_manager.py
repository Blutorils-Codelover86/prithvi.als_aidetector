"""Detection event persistence and cooldown logic."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from app.ai.class_mapping import MappedDetection
from app.config import SNAPSHOTS_DIR, Settings
from app.database import database as db

logger = logging.getLogger(__name__)


def _track_key(det: MappedDetection) -> str:
    x1, y1, x2, y2 = det.bbox
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    # Grid-based tracking to tolerate small bbox movement
    grid = 40
    return f"{det.litter_class}:{cx // grid}:{cy // grid}"


@dataclass
class TrackState:
    consecutive_frames: int = 0
    last_seen: float = 0.0
    last_event_time: float = 0.0
    best_detection: Optional[MappedDetection] = None


class EventManager:
    """Handles detection persistence, cooldown, snapshots, and DB events."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.tracks: dict[str, TrackState] = {}
        self.total_events_created = 0

    def update_settings(self, settings: Settings) -> None:
        self.settings = settings

    def process_frame(
        self,
        frame: np.ndarray,
        detections: list[MappedDetection],
        camera_id: str,
    ) -> list[int]:
        """Process litter detections; return IDs of newly created events."""
        now = time.time()
        litter_dets = [d for d in detections if d.is_litter]
        active_keys: set[str] = set()
        created_ids: list[int] = []

        for det in litter_dets:
            key = _track_key(det)
            active_keys.add(key)
            track = self.tracks.setdefault(key, TrackState())
            track.consecutive_frames += 1
            track.last_seen = now
            if track.best_detection is None or det.confidence > track.best_detection.confidence:
                track.best_detection = det

            if track.consecutive_frames >= self.settings.min_consecutive_frames:
                cooldown_ok = (now - track.last_event_time) >= self.settings.event_cooldown_seconds
                if cooldown_ok and track.best_detection is not None:
                    event_id = self._create_event(frame, track.best_detection, camera_id)
                    if event_id:
                        created_ids.append(event_id)
                        track.last_event_time = now
                        track.consecutive_frames = 0
                        track.best_detection = None

        # Reset tracks not seen this frame
        stale = [k for k, t in self.tracks.items() if k not in active_keys]
        for key in stale:
            track = self.tracks[key]
            if now - track.last_seen > 1.0:
                del self.tracks[key]
            else:
                track.consecutive_frames = 0

        return created_ids

    def _create_event(
        self,
        frame: np.ndarray,
        detection: MappedDetection,
        camera_id: str,
    ) -> Optional[int]:
        try:
            snapshot_path = self._save_snapshot(frame, detection.litter_class or detection.raw_class)
            event_id = db.create_event(
                camera_id=camera_id,
                zone=self.settings.zone_name,
                object_type=detection.litter_class or detection.raw_class,
                confidence=detection.confidence,
                bounding_box=detection.bbox,
                snapshot_path=snapshot_path,
            )
            self.total_events_created += 1
            logger.info(
                "Event #%s: %s (%.2f) in zone %s",
                event_id,
                detection.litter_class,
                detection.confidence,
                self.settings.zone_name,
            )
            return event_id
        except Exception as exc:
            logger.error("Failed to create event: %s", exc)
            return None

    def _save_snapshot(self, frame: np.ndarray, object_type: str) -> str:
        SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
        safe_type = object_type.replace(" ", "_").lower()
        filename = f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{safe_type}.jpg"
        path = SNAPSHOTS_DIR / filename
        ok = cv2.imwrite(str(path), frame)
        if not ok:
            raise OSError(f"Failed to write snapshot to {path}")
        return str(path.relative_to(SNAPSHOTS_DIR.parent.parent)).replace("\\", "/")

    @property
    def current_litter_count(self) -> int:
        return sum(1 for t in self.tracks.values() if t.consecutive_frames > 0)
