"""SQLite storage for call sessions, turns, escalation events, and researcher accounts.

One file (configs/app.yaml storage.database), standard-library sqlite3, no server. Research
data (dataset, clips, runs) stays in versioned files with hashes, not in this database.
"""

import json
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS researchers (
    id TEXT PRIMARY KEY,
    email TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    number INTEGER UNIQUE NOT NULL,
    domain TEXT NOT NULL,
    session_type TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    status TEXT NOT NULL,
    consent INTEGER NOT NULL,
    config_version TEXT NOT NULL,
    pipeline TEXT NOT NULL,
    step INTEGER NOT NULL DEFAULT 0,
    last_question TEXT NOT NULL,
    escalated INTEGER NOT NULL DEFAULT 0,
    situation TEXT,
    clarify_count INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS turns (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    turn_index INTEGER NOT NULL,
    role TEXT NOT NULL,
    offset_ms INTEGER NOT NULL,
    text TEXT NOT NULL,
    action TEXT,
    baseline_action TEXT,
    decision TEXT,
    emotion TEXT,
    top_tone TEXT,
    ser_confidence REAL,
    degraded INTEGER NOT NULL DEFAULT 0,
    ser_error TEXT,
    latency TEXT,
    audio_hash TEXT,
    reply_source TEXT
);
CREATE TABLE IF NOT EXISTS escalations (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    turn_id TEXT NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
    reason TEXT NOT NULL,
    urgency TEXT NOT NULL,
    status TEXT NOT NULL,
    context TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS turns_by_session ON turns(session_id, turn_index);
"""

JSON_COLUMNS = ("decision", "emotion", "latency", "context")

# Columns added after the first release, applied to existing database files on startup.
MIGRATIONS = {
    "sessions": {
        "situation": "TEXT",
        "clarify_count": "INTEGER NOT NULL DEFAULT 0",
    },
}


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def new_id() -> str:
    return str(uuid.uuid4())


class Database:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as db:
            db.executescript(SCHEMA)
            for table, columns in MIGRATIONS.items():
                present = {row["name"] for row in db.execute(f"PRAGMA table_info({table})")}
                for name, kind in columns.items():
                    if name not in present:
                        db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {kind}")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, check_same_thread=False)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    def _rows(self, sql: str, args=()) -> list[dict]:
        with self._lock, self._connect() as db:
            return [_decode(dict(row)) for row in db.execute(sql, args).fetchall()]

    def _write(self, sql: str, args=()) -> None:
        with self._lock, self._connect() as db:
            db.execute(sql, args)

    # Researchers
    def add_researcher(self, email: str, password_hash: str) -> None:
        self._write(
            "INSERT INTO researchers (id, email, password_hash, created_at) VALUES (?,?,?,?)",
            (new_id(), email.lower(), password_hash, now()),
        )

    def researcher(self, email: str) -> dict | None:
        rows = self._rows("SELECT * FROM researchers WHERE email = ?", (email.lower(),))
        return rows[0] if rows else None

    # Sessions
    def create_session(
        self,
        domain: str,
        consent: bool,
        config_version: str,
        pipeline: str,
        question: str,
        situation: str | None = None,
    ) -> dict:
        with self._lock, self._connect() as db:
            number = db.execute("SELECT COALESCE(MAX(number), 0) + 1 FROM sessions").fetchone()[0]
            session_id = new_id()
            db.execute(
                "INSERT INTO sessions (id, number, domain, session_type, started_at, status, "
                "consent, config_version, pipeline, last_question, situation) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    session_id,
                    number,
                    domain,
                    "Call",
                    now(),
                    "Active",
                    int(consent),
                    config_version,
                    pipeline,
                    question,
                    situation,
                ),
            )
        return self.session(session_id)

    def session(self, session_id: str) -> dict | None:
        rows = self._rows("SELECT * FROM sessions WHERE id = ?", (session_id,))
        return rows[0] if rows else None

    def update_session(self, session_id: str, **fields) -> None:
        columns = ", ".join(f"{name} = ?" for name in fields)
        self._write(f"UPDATE sessions SET {columns} WHERE id = ?", (*fields.values(), session_id))

    def sessions(self) -> list[dict]:
        return self._rows("SELECT * FROM sessions ORDER BY number DESC")

    def delete_session(self, session_id: str) -> None:
        self._write("DELETE FROM sessions WHERE id = ?", (session_id,))

    def delete_sessions(self, session_ids: list[str]) -> int:
        """Delete several sessions (and, by cascade, their turns) in one transaction."""
        if not session_ids:
            return 0
        marks = ",".join("?" * len(session_ids))
        with self._lock, self._connect() as db:
            return db.execute(f"DELETE FROM sessions WHERE id IN ({marks})", session_ids).rowcount

    # Turns and escalations
    def add_turn(self, session_id: str, role: str, offset_ms: int, text: str, **fields) -> str:
        turn_id = new_id()
        with self._lock, self._connect() as db:
            index = db.execute(
                "SELECT COUNT(*) FROM turns WHERE session_id = ?", (session_id,)
            ).fetchone()[0]
            values = {
                k: json.dumps(v) if k in JSON_COLUMNS and v is not None else v
                for k, v in fields.items()
            }
            names = ["id", "session_id", "turn_index", "role", "offset_ms", "text", *values]
            db.execute(
                f"INSERT INTO turns ({', '.join(names)}) VALUES ({', '.join('?' * len(names))})",
                (turn_id, session_id, index, role, offset_ms, text, *values.values()),
            )
        return turn_id

    def turns(self, session_id: str) -> list[dict]:
        return self._rows(
            "SELECT * FROM turns WHERE session_id = ? ORDER BY turn_index", (session_id,)
        )

    def all_caller_turns(self) -> list[dict]:
        return self._rows(
            "SELECT session_id, action, top_tone, degraded FROM turns WHERE role = 'caller'"
        )

    def add_escalation(
        self, session_id: str, turn_id: str, reason: str, urgency: str, context: dict
    ) -> None:
        self._write(
            "INSERT INTO escalations (id, session_id, turn_id, reason, urgency, status, context, "
            "created_at) VALUES (?,?,?,?,?,?,?,?)",
            (new_id(), session_id, turn_id, reason, urgency, "Emitted", json.dumps(context), now()),
        )

    def escalations(self, session_id: str) -> list[dict]:
        return self._rows(
            "SELECT * FROM escalations WHERE session_id = ? ORDER BY created_at", (session_id,)
        )


def _decode(row: dict) -> dict:
    for column in JSON_COLUMNS:
        if row.get(column) is not None:
            row[column] = json.loads(row[column])
    return row
