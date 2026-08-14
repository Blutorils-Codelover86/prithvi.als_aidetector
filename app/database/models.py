"""Database models and constants."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

EVENT_STATUSES = ("NEW", "REVIEWED", "CLEANED", "FALSE_POSITIVE")


@dataclass
class DetectionEvent:
    id: Optional[int]
    timestamp: str
    camera_id: str
    zone: str
    object_type: str
    confidence: float
    bounding_box: str
    snapshot_path: Optional[str]
    status: str
