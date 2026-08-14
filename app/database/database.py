"""SQLite database operations."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Generator, Optional

from app.config import DB_PATH
from app.database.models import EVENT_STATUSES, DetectionEvent


class DatabaseError(Exception):
    pass


def _connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def get_connection(db_path: Path = DB_PATH) -> Generator[sqlite3.Connection, None, None]:
    conn = _connect(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_database(db_path: Path = DB_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS detection_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                camera_id TEXT NOT NULL,
                zone TEXT NOT NULL,
                object_type TEXT NOT NULL,
                confidence REAL NOT NULL,
                bounding_box TEXT NOT NULL,
                snapshot_path TEXT,
                status TEXT NOT NULL DEFAULT 'NEW'
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_events_timestamp ON detection_events(timestamp)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_events_zone ON detection_events(zone)"
        )


def create_event(
    camera_id: str,
    zone: str,
    object_type: str,
    confidence: float,
    bounding_box: tuple[int, int, int, int],
    snapshot_path: Optional[str] = None,
    status: str = "NEW",
    db_path: Path = DB_PATH,
) -> int:
    if status not in EVENT_STATUSES:
        raise DatabaseError(f"Invalid status: {status}")

    timestamp = datetime.now().isoformat(timespec="seconds")
    bbox_json = json.dumps(list(bounding_box))

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO detection_events
            (timestamp, camera_id, zone, object_type, confidence, bounding_box, snapshot_path, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (timestamp, camera_id, zone, object_type, confidence, bbox_json, snapshot_path, status),
        )
        return int(cursor.lastrowid)


def update_event_status(event_id: int, status: str, db_path: Path = DB_PATH) -> bool:
    if status not in EVENT_STATUSES:
        raise DatabaseError(f"Invalid status: {status}")

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            "UPDATE detection_events SET status = ? WHERE id = ?",
            (status, event_id),
        )
        return cursor.rowcount > 0


def get_events(limit: int = 100, db_path: Path = DB_PATH) -> list[DetectionEvent]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, timestamp, camera_id, zone, object_type, confidence,
                   bounding_box, snapshot_path, status
            FROM detection_events
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    return [_row_to_event(row) for row in rows]


def get_event_by_id(event_id: int, db_path: Path = DB_PATH) -> Optional[DetectionEvent]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT id, timestamp, camera_id, zone, object_type, confidence,
                   bounding_box, snapshot_path, status
            FROM detection_events WHERE id = ?
            """,
            (event_id,),
        ).fetchone()
    return _row_to_event(row) if row else None


def _row_to_event(row: sqlite3.Row) -> DetectionEvent:
    return DetectionEvent(
        id=row["id"],
        timestamp=row["timestamp"],
        camera_id=row["camera_id"],
        zone=row["zone"],
        object_type=row["object_type"],
        confidence=row["confidence"],
        bounding_box=row["bounding_box"],
        snapshot_path=row["snapshot_path"],
        status=row["status"],
    )


def get_stats(db_path: Path = DB_PATH) -> dict:
    now = datetime.now()
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    week_start = today_start - timedelta(days=today_start.weekday())

    with get_connection(db_path) as conn:
        total = conn.execute("SELECT COUNT(*) FROM detection_events").fetchone()[0]
        today = conn.execute(
            "SELECT COUNT(*) FROM detection_events WHERE timestamp >= ?",
            (today_start.isoformat(timespec="seconds"),),
        ).fetchone()[0]
        week = conn.execute(
            "SELECT COUNT(*) FROM detection_events WHERE timestamp >= ?",
            (week_start.isoformat(timespec="seconds"),),
        ).fetchone()[0]

        top_type_row = conn.execute(
            """
            SELECT object_type, COUNT(*) as cnt
            FROM detection_events
            GROUP BY object_type
            ORDER BY cnt DESC
            LIMIT 1
            """
        ).fetchone()
        most_common = top_type_row["object_type"] if top_type_row else None

        by_day = conn.execute(
            """
            SELECT substr(timestamp, 1, 10) as day, COUNT(*) as cnt
            FROM detection_events
            GROUP BY day
            ORDER BY day DESC
            LIMIT 14
            """
        ).fetchall()

        by_type = conn.execute(
            """
            SELECT object_type, COUNT(*) as cnt
            FROM detection_events
            GROUP BY object_type
            ORDER BY cnt DESC
            """
        ).fetchall()

        by_zone = conn.execute(
            """
            SELECT zone, COUNT(*) as cnt
            FROM detection_events
            GROUP BY zone
            ORDER BY cnt DESC
            """
        ).fetchall()

        by_hour = conn.execute(
            """
            SELECT substr(timestamp, 12, 2) as hour, COUNT(*) as cnt
            FROM detection_events
            GROUP BY hour
            ORDER BY hour
            """
        ).fetchall()

    return {
        "total": total,
        "today": today,
        "week": week,
        "most_common_type": most_common,
        "by_day": [{"label": r["day"], "count": r["cnt"]} for r in by_day][::-1],
        "by_type": [{"label": r["object_type"], "count": r["cnt"]} for r in by_type],
        "by_zone": [{"label": r["zone"], "count": r["cnt"]} for r in by_zone],
        "by_hour": [{"label": f"{r['hour']}:00", "count": r["cnt"]} for r in by_hour],
    }
