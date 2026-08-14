"""FastAPI route definitions."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.config import BASE_DIR, Settings, load_settings
from app.database import database as db
from app.database.models import EVENT_STATUSES

router = APIRouter()


class StatusUpdate(BaseModel):
    status: str


class SettingsUpdate(BaseModel):
    camera_index: Optional[int] = None
    zone_name: Optional[str] = None
    confidence_threshold: Optional[float] = Field(None, ge=0.05, le=0.99)
    min_consecutive_frames: Optional[int] = Field(None, ge=1, le=30)
    event_cooldown_seconds: Optional[float] = Field(None, ge=1, le=300)
    process_every_n_frames: Optional[int] = Field(None, ge=1, le=10)
    model_path: Optional[str] = None
    camera_width: Optional[int] = Field(None, ge=320, le=1920)
    camera_height: Optional[int] = Field(None, ge=240, le=1080)
    inference_size: Optional[int] = Field(None, ge=320, le=1280)


def get_runtime(request: Request):
    return request.app.state.runtime


@router.get("/api/status")
def api_status(request: Request):
    runtime = get_runtime(request)
    return runtime.get_status()


@router.get("/api/stats")
def api_stats():
    return db.get_stats()


@router.get("/api/events")
def api_events(limit: int = 100):
    events = db.get_events(limit=limit)
    return [
        {
            "id": e.id,
            "timestamp": e.timestamp,
            "camera_id": e.camera_id,
            "zone": e.zone,
            "object_type": e.object_type,
            "confidence": e.confidence,
            "bounding_box": e.bounding_box,
            "snapshot_path": e.snapshot_path,
            "status": e.status,
        }
        for e in events
    ]


@router.post("/api/events/{event_id}/status")
def api_update_event_status(event_id: int, body: StatusUpdate):
    if body.status not in EVENT_STATUSES:
        raise HTTPException(status_code=400, detail=f"Invalid status. Use one of: {EVENT_STATUSES}")
    updated = db.update_event_status(event_id, body.status)
    if not updated:
        raise HTTPException(status_code=404, detail="Event not found")
    event = db.get_event_by_id(event_id)
    return {
        "id": event.id,
        "status": event.status,
    }


@router.get("/api/settings")
def api_get_settings(request: Request):
    runtime = get_runtime(request)
    data = runtime.settings.to_dict()
    data["demo_mode"] = runtime.demo_mode
    return data


@router.post("/api/settings")
def api_update_settings(body: SettingsUpdate, request: Request):
    runtime = get_runtime(request)
    current = runtime.settings.to_dict()
    updates = {k: v for k, v in body.model_dump().items() if v is not None}
    current.update(updates)
    new_settings = load_settings()
    new_settings.update_from_dict(current)
    try:
        runtime.apply_settings(new_settings)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return runtime.settings.to_dict()


@router.get("/video_feed")
def video_feed(request: Request):
    runtime = get_runtime(request)
    return StreamingResponse(
        runtime.iter_mjpeg(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@router.get("/snapshots/{filename}")
def get_snapshot(filename: str):
    path = BASE_DIR / "data" / "snapshots" / filename
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="Snapshot not found")
    return FileResponse(path)


@router.get("/api/zones")
def api_zones():
    return [
        "Main Corridor",
        "Canteen",
        "Playground",
        "Gate",
        "Classroom Block",
        "Garden",
        "Basketball Court",
    ]
