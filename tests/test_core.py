"""Basic tests for Prithvi core logic."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from app.ai.class_mapping import map_class, is_litter_class
from app.config import Settings, load_settings
from app.database import database as db
from app.events.event_manager import EventManager, _track_key
from app.ai.class_mapping import MappedDetection


@pytest.fixture
def temp_db(tmp_path):
    path = tmp_path / "test.db"
    db.init_database(path)
    return path


def test_database_init(temp_db):
    assert temp_db.exists()


def test_event_creation(temp_db):
    event_id = db.create_event(
        camera_id="cam_0",
        zone="Main Corridor",
        object_type="bottle",
        confidence=0.87,
        bounding_box=(10, 20, 100, 200),
        snapshot_path="data/snapshots/test.jpg",
        db_path=temp_db,
    )
    assert event_id == 1
    events = db.get_events(db_path=temp_db)
    assert len(events) == 1
    assert events[0].object_type == "bottle"
    assert events[0].status == "NEW"


def test_event_status_update(temp_db):
    event_id = db.create_event(
        camera_id="cam_0",
        zone="Gate",
        object_type="cup",
        confidence=0.75,
        bounding_box=(1, 2, 3, 4),
        db_path=temp_db,
    )
    assert db.update_event_status(event_id, "REVIEWED", db_path=temp_db)
    event = db.get_event_by_id(event_id, db_path=temp_db)
    assert event.status == "REVIEWED"


def test_invalid_status_raises(temp_db):
    with pytest.raises(db.DatabaseError):
        db.update_event_status(1, "INVALID", db_path=temp_db)


def test_get_stats(temp_db):
    db.create_event("cam_0", "Garden", "bottle", 0.9, (0, 0, 1, 1), db_path=temp_db)
    stats = db.get_stats(db_path=temp_db)
    assert stats["total"] == 1
    assert stats["today"] >= 1


def test_class_mapping_coco():
    assert map_class("bottle") == "bottle"
    assert map_class("book") == "paper"
    assert map_class("person") is None
    assert is_litter_class("cup") is True
    assert is_litter_class("car") is False


def test_settings_update():
    settings = Settings()
    settings.update_from_dict({"zone_name": "Canteen", "confidence_threshold": 0.5})
    assert settings.zone_name == "Canteen"
    assert settings.confidence_threshold == 0.5


def test_detection_persistence_and_cooldown():
    settings = Settings(min_consecutive_frames=3, event_cooldown_seconds=10)
    manager = EventManager(settings)

    det = MappedDetection(
        raw_class="bottle",
        litter_class="bottle",
        confidence=0.9,
        bbox=(100, 100, 200, 200),
        is_litter=True,
    )

    import numpy as np

    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # First two frames should not create events (persistence)
    assert manager.process_frame(frame, [det], "cam_0") == []
    assert manager.process_frame(frame, [det], "cam_0") == []

    # Third consecutive frame triggers event (with mocked db)
    from unittest.mock import patch

    with patch("app.events.event_manager.db.create_event", return_value=42) as mock_create:
        with patch.object(manager, "_save_snapshot", return_value="data/snapshots/x.jpg"):
            ids = manager.process_frame(frame, [det], "cam_0")
            assert ids == [42]
            mock_create.assert_called_once()

            # Cooldown prevents immediate duplicate
            ids2 = manager.process_frame(frame, [det], "cam_0")
            assert ids2 == []


def test_track_key_groups_nearby():
    d1 = MappedDetection("bottle", "bottle", 0.8, (100, 100, 140, 140), True)
    d2 = MappedDetection("bottle", "bottle", 0.8, (105, 105, 145, 145), True)
    assert _track_key(d1) == _track_key(d2)
