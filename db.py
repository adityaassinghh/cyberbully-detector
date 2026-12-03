"""SQLite store for the moderation queue.

Privacy by design: callers mask PII BEFORE storing (see service.ingest), authors are
stored as pseudonymous aliases only, and purge_older_than() enforces retention.
"""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

import pandas as pd

from . import config
from .labels import LABELS

# Module-level so tests can monkeypatch it.
DB_PATH = Path(os.getenv("CB_DB", str(config.DB_PATH)))

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    channel        TEXT NOT NULL,
    author         TEXT NOT NULL,
    text           TEXT NOT NULL,
    label          TEXT NOT NULL,
    confidence     REAL NOT NULL,
    probs          TEXT NOT NULL,
    top_words      TEXT NOT NULL,
    flagged        INTEGER NOT NULL,
    status         TEXT NOT NULL,           -- pending | clear | reviewed
    reviewed_label TEXT,
    decision       TEXT,                    -- confirmed | dismissed
    created_at     TEXT NOT NULL DEFAULT (datetime('now')),
    reviewed_at    TEXT
);
CREATE INDEX IF NOT EXISTS idx_messages_status  ON messages(status);
CREATE INDEX IF NOT EXISTS idx_messages_channel ON messages(channel, id);
"""


@contextmanager
def get_conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(SCHEMA)


def _row(r: sqlite3.Row) -> dict:
    d = dict(r)
    d["probs"] = json.loads(d["probs"])
    d["top_words"] = json.loads(d["top_words"])
    d["flagged"] = bool(d["flagged"])
    return d


def add_message(channel: str, author: str, text: str, result: dict) -> int:
    status = "pending" if result["flagged"] else "clear"
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO messages (channel, author, text, label, confidence, probs, top_words, flagged, status) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (
                channel,
                author,
                text,
                result["label"],
                result["confidence"],
                json.dumps(result["probs"]),
                json.dumps(result["top_words"]),
                int(result["flagged"]),
                status,
            ),
        )
        return int(cur.lastrowid)


def get_queue(status: str = "pending", limit: int = 100) -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM messages WHERE status=? ORDER BY id DESC LIMIT ?", (status, int(limit))
        ).fetchall()
    return [_row(r) for r in rows]


def get_context(message_id: int, n: int = 4) -> list[dict]:
    """The n messages that came just before this one in the same channel."""
    with get_conn() as conn:
        row = conn.execute("SELECT channel FROM messages WHERE id=?", (message_id,)).fetchone()
        if row is None:
            return []
        rows = conn.execute(
            "SELECT * FROM messages WHERE channel=? AND id<? ORDER BY id DESC LIMIT ?",
            (row["channel"], message_id, int(n)),
        ).fetchall()
    return [_row(r) for r in reversed(rows)]


def review(message_id: int, decision: str, corrected_label: Optional[str] = None) -> bool:
    """decision: 'confirm' keeps (or corrects) the flag; 'dismiss' = false alarm -> safe.

    Returns False if the message does not exist or was already reviewed.
    """
    if decision not in ("confirm", "dismiss"):
        raise ValueError("decision must be 'confirm' or 'dismiss'")
    with get_conn() as conn:
        row = conn.execute("SELECT label, status FROM messages WHERE id=?", (message_id,)).fetchone()
        if row is None or row["status"] != "pending":
            return False
        final = "safe" if decision == "dismiss" else (corrected_label or row["label"])
        if final not in LABELS:
            raise ValueError(f"label must be one of {LABELS}")
        outcome = "dismissed" if final == "safe" else "confirmed"
        conn.execute(
            "UPDATE messages SET status='reviewed', reviewed_label=?, decision=?, reviewed_at=datetime('now') WHERE id=?",
            (final, outcome, message_id),
        )
        return True


def stats() -> dict:
    with get_conn() as conn:
        total = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        by_status = {r["status"]: r["n"] for r in conn.execute("SELECT status, COUNT(*) AS n FROM messages GROUP BY status")}
        flagged_by_label = {
            r["label"]: r["n"]
            for r in conn.execute("SELECT label, COUNT(*) AS n FROM messages WHERE flagged=1 GROUP BY label")
        }
        dismissed = conn.execute("SELECT COUNT(*) FROM messages WHERE decision='dismissed'").fetchone()[0]
    reviewed = by_status.get("reviewed", 0)
    return {
        "total": total,
        "pending": by_status.get("pending", 0),
        "clear": by_status.get("clear", 0),
        "reviewed": reviewed,
        "flagged_by_label": flagged_by_label,
        "dismissed": dismissed,
        "false_alarm_rate": (dismissed / reviewed) if reviewed else None,
    }


def purge_older_than(days: int) -> int:
    """Retention: delete messages older than `days`. Returns the number deleted."""
    days = int(days)
    if days < 0:
        raise ValueError("days must be >= 0")
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM messages WHERE created_at < datetime('now', ?)", (f"-{days} days",))
        return cur.rowcount


def export_feedback(path: Path | str) -> int:
    """Append moderator-reviewed messages to a training CSV (text,label). Returns total rows in file.

    Only messages the model flagged ever reach a moderator, so this captures false alarms and
    confirmations but NOT harmful messages the model missed. Add those by hand.
    """
    path = Path(path)
    with get_conn() as conn:
        rows = conn.execute("SELECT text, reviewed_label AS label FROM messages WHERE status='reviewed'").fetchall()
    new = pd.DataFrame([{"text": r["text"], "label": r["label"]} for r in rows], columns=["text", "label"])
    if path.exists():
        new = pd.concat([pd.read_csv(path, encoding="utf-8"), new], ignore_index=True)
    new = new.drop_duplicates(subset="text", keep="last")
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False, encoding="utf-8")
    return len(new)
