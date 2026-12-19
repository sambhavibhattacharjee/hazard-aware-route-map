"""Stores every detected pothole with its map location in a small SQLite database."""
import os
import sqlite3
import threading
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "cache", "potholes.db")
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
_lock = threading.Lock()


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # rows behave like dicts
    return conn


def init_db() -> None:
    """Creates the table the first time; does nothing if it already exists."""
    with _lock, _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS potholes (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                lat         REAL NOT NULL,
                lon         REAL NOT NULL,
                confidence  REAL NOT NULL,
                category    TEXT NOT NULL DEFAULT 'pothole',
                class_name  TEXT,
                box_w       REAL,
                box_h       REAL,
                image       TEXT,
                created_at  TEXT NOT NULL
            )
            """
        )


def add_detections(lat: float, lon: float, detections: list[dict], image_name: str) -> int:
    """Saves every pothole/obstacle found in one photo at the photo's location.
    Returns how many were saved."""
    now = datetime.now().isoformat(timespec="seconds")
    rows = [
        (
            float(lat), float(lon),
            float(d.get("confidence", 0.0) or 0.0),
            d.get("category", "pothole"),
            d.get("class"),
            d.get("width"), d.get("height"),
            image_name, now,
        )
        for d in detections
    ]
    if not rows:
        return 0
    with _lock, _connect() as conn:
        conn.executemany(
            "INSERT INTO potholes (lat, lon, confidence, category, class_name, box_w, box_h, image, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
    return len(rows)


def get_potholes(min_confidence: float = 0.0) -> list[dict]:
    """All saved hazards at or above the confidence threshold."""
    with _connect() as conn:
        cur = conn.execute(
            "SELECT * FROM potholes WHERE confidence >= ? ORDER BY id", (float(min_confidence),)
        )
        return [dict(row) for row in cur.fetchall()]


def delete_pothole(pothole_id: int) -> bool:
    """Removes one entry (e.g. a pothole that has been repaired)."""
    with _lock, _connect() as conn:
        cur = conn.execute("DELETE FROM potholes WHERE id = ?", (int(pothole_id),))
        return cur.rowcount > 0


init_db()