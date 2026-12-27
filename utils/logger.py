"""SQLite logging and usage report module for executed gesture actions."""

from __future__ import annotations

import sqlite3
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


class ActionLogger:
    """Logs gesture actions and session FPS metrics into a local SQLite database."""

    def __init__(self, db_path: str | Path = "data/logs.db") -> None:
        """Open (or create) the SQLite database and initialize schema.

        Args:
            db_path: Path to the SQLite database file.
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.session_id = str(uuid.uuid4())[:8]
        self._lock = threading.Lock()
        self._conn: Optional[sqlite3.Connection] = sqlite3.connect(
            str(self.db_path), check_same_thread=False
        )
        self._create_tables()

    def _create_tables(self) -> None:
        """Create action_logs and fps_samples tables if they do not exist."""
        if self._conn is None:
            return
        with self._lock:
            cursor = self._conn.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS action_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    gesture TEXT NOT NULL,
                    action TEXT NOT NULL
                )
                """
            )
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS fps_samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    fps REAL NOT NULL
                )
                """
            )
            self._conn.commit()

    def log_action(self, mode: str, gesture: str, action: str) -> None:
        """Persist a single executed gesture action with an ISO timestamp."""
        if self._conn is None:
            return
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO action_logs (session_id, timestamp, mode, gesture, action)
                VALUES (?, ?, ?, ?, ?)
                """,
                (self.session_id, timestamp, mode, gesture, action),
            )
            self._conn.commit()

    def log_fps(self, fps: float) -> None:
        """Record an FPS sample for average-FPS reporting."""
        if self._conn is None or fps <= 0:
            return
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO fps_samples (session_id, timestamp, fps)
                VALUES (?, ?, ?)
                """,
                (self.session_id, timestamp, float(fps)),
            )
            self._conn.commit()

    def get_recent_logs(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Return the most recent logged actions in reverse chronological order."""
        if self._conn is None:
            return []
        with self._lock:
            cursor = self._conn.execute(
                """
                SELECT timestamp, session_id, mode, gesture, action
                FROM action_logs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            )
            rows = cursor.fetchall()
        return [
            {
                "timestamp": row[0],
                "session_id": row[1],
                "mode": row[2],
                "gesture": row[3],
                "action": row[4],
            }
            for row in rows
        ]

    def get_usage_report(self) -> Dict[str, Any]:
        """Generate summary statistics: most-used gestures, actions/session, avg FPS."""
        if self._conn is None:
            return {
                "total_actions": 0,
                "total_sessions": 0,
                "actions_per_session": 0.0,
                "average_fps": 0.0,
                "most_used_gestures": [],
            }

        with self._lock:
            total_actions = self._conn.execute(
                "SELECT COUNT(*) FROM action_logs"
            ).fetchone()[0]
            total_sessions = self._conn.execute(
                "SELECT COUNT(DISTINCT session_id) FROM action_logs"
            ).fetchone()[0]
            avg_fps_row = self._conn.execute(
                "SELECT AVG(fps) FROM fps_samples"
            ).fetchone()[0]
            top_gestures = self._conn.execute(
                """
                SELECT gesture, COUNT(*) AS count
                FROM action_logs
                GROUP BY gesture
                ORDER BY count DESC
                LIMIT 5
                """
            ).fetchall()

        actions_per_session = (
            round(total_actions / total_sessions, 2) if total_sessions > 0 else 0.0
        )
        average_fps = round(float(avg_fps_row), 1) if avg_fps_row is not None else 0.0

        return {
            "total_actions": int(total_actions),
            "total_sessions": int(total_sessions),
            "actions_per_session": actions_per_session,
            "average_fps": average_fps,
            "most_used_gestures": [
                {"gesture": row[0], "count": int(row[1])} for row in top_gestures
            ],
        }

    def clear_logs(self) -> None:
        """Delete all stored action logs and FPS samples."""
        if self._conn is None:
            return
        with self._lock:
            self._conn.execute("DELETE FROM action_logs")
            self._conn.execute("DELETE FROM fps_samples")
            self._conn.commit()

    def close(self) -> None:
        """Safely close the SQLite database connection."""
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                finally:
                    self._conn = None
