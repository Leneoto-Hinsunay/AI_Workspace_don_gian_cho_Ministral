"""Các phiên làm việc và checkpoints được lưu vào SQLite."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from .context import ConversationContext, utc_now


class CheckpointStore:
    def __init__(self, database_path: str | Path):
        self.database_path = Path(database_path).expanduser().resolve()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def _initialize(self) -> None:
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS checkpoints (
                    checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    label TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id)
                        ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_checkpoints_session
                    ON checkpoints(session_id, checkpoint_id DESC);
            """)

    def save_session(self, context: ConversationContext) -> None:
        context.touch()
        payload = json.dumps(context.to_dict(), ensure_ascii=False)
        with self._connect() as db:
            db.execute("""
                INSERT INTO sessions(session_id, task_id, payload, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    task_id=excluded.task_id,
                    payload=excluded.payload,
                    updated_at=excluded.updated_at
            """, (context.session_id, context.task_id, payload, context.updated_at))

    def load_session(self, session_id: str) -> ConversationContext | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT payload FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        return ConversationContext.from_dict(json.loads(row["payload"]))

    def create_checkpoint(
        self, context: ConversationContext, label: str = "automatic"
    ) -> int:
        self.save_session(context)
        payload = json.dumps(context.to_dict(), ensure_ascii=False)
        with self._connect() as db:
            cursor = db.execute("""
                INSERT INTO checkpoints(session_id, task_id, label, payload, created_at)
                VALUES (?, ?, ?, ?, ?)
            """, (
                context.session_id,
                context.task_id,
                label,
                payload,
                utc_now(),
            ))
            return int(cursor.lastrowid)

    def restore_checkpoint(self, checkpoint_id: int) -> ConversationContext:
        with self._connect() as db:
            row = db.execute(
                "SELECT payload FROM checkpoints WHERE checkpoint_id = ?",
                (checkpoint_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Checkpoint {checkpoint_id} does not exist")
        return ConversationContext.from_dict(json.loads(row["payload"]))

    def list_checkpoints(self, session_id: str, limit: int = 20) -> list[dict[str, Any]]:
        if limit < 1 or limit > 500:
            raise ValueError("limit must be between 1 and 500")
        with self._connect() as db:
            rows = db.execute("""
                SELECT checkpoint_id, task_id, label, created_at
                FROM checkpoints
                WHERE session_id = ?
                ORDER BY checkpoint_id DESC
                LIMIT ?
            """, (session_id, limit)).fetchall()
        return [dict(row) for row in rows]
