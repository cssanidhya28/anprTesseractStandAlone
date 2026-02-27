"""
database.py - SQLite database helpers for Indian ANPR System
"""

import sqlite3
from datetime import datetime
from config import DB_PATH


def get_connection():
    """Return a new SQLite connection (thread-safe)."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create tables if they don't exist."""
    conn = get_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS plates (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            plate_text  TEXT,
            confidence  REAL,
            timestamp   TEXT,
            image_name  TEXT
        )
    """)
    conn.commit()
    conn.close()
    print(f"Database ready: {DB_PATH}")


def save_plate(plate_text: str, confidence: float, source: str = "image") -> bool:
    """
    Save a detected plate to the database.
    Skips duplicates detected within the last 5 seconds.
    Returns True if saved, False if skipped.
    """
    conn = get_connection()
    cur  = conn.cursor()

    # Duplicate guard: same plate within 5 seconds
    cur.execute("""
        SELECT id FROM plates
        WHERE plate_text = ?
          AND datetime(timestamp) > datetime('now', '-5 seconds')
        LIMIT 1
    """, (plate_text,))

    if cur.fetchone() is not None:
        conn.close()
        return False

    cur.execute("""
        INSERT INTO plates (plate_text, confidence, timestamp, image_name)
        VALUES (?, ?, ?, ?)
    """, (
        plate_text,
        float(confidence),
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        source,
    ))
    conn.commit()
    conn.close()
    return True


def fetch_recent(limit: int = 100):
    """Return the most recent `limit` plate records as a list of dicts."""
    conn = get_connection()
    cur  = conn.cursor()
    cur.execute("""
        SELECT id, plate_text, confidence, timestamp, image_name
        FROM plates
        ORDER BY id DESC
        LIMIT ?
    """, (limit,))
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def total_count() -> int:
    """Return total number of records in the plates table."""
    conn = get_connection()
    (n,) = conn.execute("SELECT COUNT(*) FROM plates").fetchone()
    conn.close()
    return n
