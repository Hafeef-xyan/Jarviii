"""
memory/semantic_memory.py

PURPOSE:
  Persistent structured memory backed by SQLite (stdlib — no new pip deps).
  Stores facts, reminders, and user preferences that survive restarts.

TABLES:
  facts(key, value, confidence, updated_at)
  reminders(id, text, trigger_time, done)
  preferences(key, value, updated_at)

PUBLIC API:
  sm = SemanticMemory()
  sm.store_fact(key, value, confidence=1.0)
  sm.get_fact(key)               → str | None
  sm.get_all_facts()             → str  (formatted, for prompt injection)
  sm.store_reminder(text, trigger_time)
  sm.get_pending_reminders()     → list[dict]
  sm.mark_reminder_done(id)
  sm.store_preference(key, value)
  sm.get_preference(key)         → str | None
  sm.get_all_preferences()       → str  (formatted, for prompt injection)
  sm.clear_all()                 — deletes ALL rows from all three tables
"""

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from config.settings import MEMORY_CONFIG
from utils.logger import setup_logger

logger = setup_logger(__name__)

_CREATE_FACTS = """
CREATE TABLE IF NOT EXISTS facts (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    confidence REAL DEFAULT 1.0,
    updated_at TEXT NOT NULL
);
"""

_CREATE_REMINDERS = """
CREATE TABLE IF NOT EXISTS reminders (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    text         TEXT NOT NULL,
    trigger_time TEXT NOT NULL,
    done         INTEGER DEFAULT 0
);
"""

_CREATE_PREFERENCES = """
CREATE TABLE IF NOT EXISTS preferences (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

_CREATE_CONTACTS = """
CREATE TABLE IF NOT EXISTS contacts (
    name         TEXT PRIMARY KEY,
    relationship TEXT,
    phone        TEXT,
    notes        TEXT,
    updated_at   TEXT NOT NULL
);
"""


class SemanticMemory:
    """
    SQLite-backed structured semantic memory.

    Uses a per-instance threading.Lock for safe concurrent access from
    background fact-extraction threads and the main loop.
    SQLite is initialized lazily on first use and fails silently on error.
    """

    def __init__(self):
        self._db_path = MEMORY_CONFIG["semantic_db_path"]
        self._lock    = threading.Lock()
        self._conn    = None
        self._init_db()

    def _init_db(self) -> None:
        try:
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self._db_path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")   # safe for multi-thread
            conn.execute(_CREATE_FACTS)
            conn.execute(_CREATE_REMINDERS)
            conn.execute(_CREATE_PREFERENCES)
            conn.execute(_CREATE_CONTACTS)
            conn.commit()
            self._conn = conn
            logger.info(f"[SemanticMemory] SQLite ready ✅ ({self._db_path})")
        except Exception as e:
            logger.error(f"[SemanticMemory] init error: {e}")

    def _exec(self, sql: str, params: tuple = ()) -> Optional[sqlite3.Cursor]:
        """Thread-safe execute helper. Returns cursor or None on error."""
        if self._conn is None:
            return None
        try:
            with self._lock:
                cur = self._conn.execute(sql, params)
                self._conn.commit()
                return cur
        except Exception as e:
            logger.error(f"[SemanticMemory] SQL error: {e} | sql={sql!r}")
            return None

    # ── Facts ─────────────────────────────────────────────────────────────────

    def store_fact(self, key: str, value: str, confidence: float = 1.0) -> None:
        """
        Upserts a fact. Overwrites existing fact with the same key.

        Args:
            key        : Unique fact identifier (e.g. "user_name").
            value      : The fact value (e.g. "Faraz").
            confidence : 0.0–1.0. Lower = less certain. Default 1.0.
        """
        ts = datetime.now(timezone.utc).isoformat()
        self._exec(
            """INSERT INTO facts (key, value, confidence, updated_at)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(key) DO UPDATE SET
                   value=excluded.value,
                   confidence=excluded.confidence,
                   updated_at=excluded.updated_at""",
            (key.strip(), value.strip(), float(confidence), ts),
        )
        logger.debug(f"[SemanticMemory] store_fact: {key!r} = {value!r} ({confidence:.2f})")

    def get_fact(self, key: str) -> Optional[str]:
        """Returns the value for a fact key, or None if not found."""
        cur = self._exec("SELECT value FROM facts WHERE key = ?", (key.strip(),))
        if cur is None:
            return None
        row = cur.fetchone()
        return row["value"] if row else None

    def get_all_facts(self) -> str:
        """
        Returns all stored facts as a formatted string for prompt injection.
        Format: "  key: value (confidence X.XX)\n  ..."
        Returns "" if no facts stored.
        """
        if self._conn is None:
            return ""
        try:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT key, value, confidence FROM facts ORDER BY key"
                ).fetchall()
            if not rows:
                return ""
            lines = [
                f"  {r['key']}: {r['value']} (confidence {r['confidence']:.2f})"
                for r in rows
            ]
            return "\n".join(lines)
        except Exception as e:
            logger.error(f"[SemanticMemory] get_all_facts error: {e}")
            return ""

    # ── Reminders ─────────────────────────────────────────────────────────────

    def store_reminder(self, text: str, trigger_time: str) -> None:
        """
        Stores a reminder with an ISO 8601 trigger datetime.

        Args:
            text         : The reminder text.
            trigger_time : ISO 8601 datetime string (e.g. "2026-05-01T09:00:00Z").
        """
        self._exec(
            "INSERT INTO reminders (text, trigger_time) VALUES (?, ?)",
            (text.strip(), trigger_time.strip()),
        )
        logger.debug(f"[SemanticMemory] store_reminder: {text!r} @ {trigger_time}")

    def get_pending_reminders(self) -> list[dict]:
        """
        Returns all reminders whose trigger_time is <= now and done = 0.

        Returns:
            List of dicts: [{"id": int, "text": str, "trigger_time": str}, ...]
        """
        if self._conn is None:
            return []
        try:
            now = datetime.now(timezone.utc).isoformat()
            with self._lock:
                rows = self._conn.execute(
                    """SELECT id, text, trigger_time FROM reminders
                       WHERE done = 0 AND trigger_time <= ?
                       ORDER BY trigger_time""",
                    (now,),
                ).fetchall()
            return [
                {"id": r["id"], "text": r["text"], "trigger_time": r["trigger_time"]}
                for r in rows
            ]
        except Exception as e:
            logger.error(f"[SemanticMemory] get_pending_reminders error: {e}")
            return []

    def mark_reminder_done(self, reminder_id: int) -> None:
        """Marks a reminder as done by its integer ID."""
        self._exec(
            "UPDATE reminders SET done = 1 WHERE id = ?",
            (int(reminder_id),),
        )
        logger.debug(f"[SemanticMemory] mark_reminder_done: id={reminder_id}")

    # ── Preferences ───────────────────────────────────────────────────────────

    def store_preference(self, key: str, value: str) -> None:
        """
        Upserts a user preference.

        Args:
            key   : Preference key (e.g. "response_style").
            value : Preference value (e.g. "concise").
        """
        ts = datetime.now(timezone.utc).isoformat()
        self._exec(
            """INSERT INTO preferences (key, value, updated_at)
               VALUES (?, ?, ?)
               ON CONFLICT(key) DO UPDATE SET
                   value=excluded.value,
                   updated_at=excluded.updated_at""",
            (key.strip(), value.strip(), ts),
        )
        logger.debug(f"[SemanticMemory] store_preference: {key!r} = {value!r}")

    def get_preference(self, key: str) -> Optional[str]:
        """Returns the value for a preference key, or None if not found."""
        cur = self._exec(
            "SELECT value FROM preferences WHERE key = ?", (key.strip(),)
        )
        if cur is None:
            return None
        row = cur.fetchone()
        return row["value"] if row else None

    def get_all_preferences(self) -> str:
        """
        Returns all preferences as a formatted string for prompt injection.
        Returns "" if no preferences stored.
        """
        if self._conn is None:
            return ""
        try:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT key, value FROM preferences ORDER BY key"
                ).fetchall()
            if not rows:
                return ""
            lines = [f"  {r['key']}: {r['value']}" for r in rows]
            return "\n".join(lines)
        except Exception as e:
            logger.error(f"[SemanticMemory] get_all_preferences error: {e}")
            return ""

    # ── Contacts (Relationship Memory) ────────────────────────────────────────

    def store_contact(self, name: str, relationship: str = "",
                      phone: str = "", notes: str = "") -> None:
        """
        Upserts a contact. Stores the person's name and their relationship
        to the user (friend, mother, brother, colleague, etc.).

        Args:
            name         : Contact name as saved (e.g., "immachi", "sarang").
            relationship : Relationship to user (e.g., "mother", "friend").
            phone        : Optional phone number.
            notes        : Optional notes about the contact.
        """
        ts = datetime.now(timezone.utc).isoformat()
        self._exec(
            """INSERT INTO contacts (name, relationship, phone, notes, updated_at)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(name) DO UPDATE SET
                   relationship=COALESCE(NULLIF(excluded.relationship, ''), contacts.relationship),
                   phone=COALESCE(NULLIF(excluded.phone, ''), contacts.phone),
                   notes=COALESCE(NULLIF(excluded.notes, ''), contacts.notes),
                   updated_at=excluded.updated_at""",
            (name.strip().lower(), relationship.strip().lower(),
             phone.strip(), notes.strip(), ts),
        )
        logger.info(
            f"[SemanticMemory] store_contact: {name!r} "
            f"relationship={relationship!r}"
        )

    def get_contact_by_name(self, name: str) -> Optional[dict]:
        """Looks up a contact by their saved name."""
        cur = self._exec(
            "SELECT name, relationship, phone, notes FROM contacts WHERE name = ?",
            (name.strip().lower(),),
        )
        if cur is None:
            return None
        row = cur.fetchone()
        if row:
            return {
                "name": row["name"],
                "relationship": row["relationship"],
                "phone": row["phone"],
                "notes": row["notes"],
            }
        return None

    def get_contact_by_relationship(self, relationship: str) -> Optional[dict]:
        """
        Looks up a contact by their relationship to the user.
        E.g., get_contact_by_relationship("mother") → {"name": "immachi", ...}
        """
        if self._conn is None:
            return None
        try:
            with self._lock:
                row = self._conn.execute(
                    "SELECT name, relationship, phone, notes FROM contacts "
                    "WHERE relationship = ? ORDER BY updated_at DESC LIMIT 1",
                    (relationship.strip().lower(),),
                ).fetchone()
            if row:
                return {
                    "name": row["name"],
                    "relationship": row["relationship"],
                    "phone": row["phone"],
                    "notes": row["notes"],
                }
        except Exception as e:
            logger.error(f"[SemanticMemory] get_contact_by_relationship error: {e}")
        return None

    def search_contacts(self, query: str) -> list[dict]:
        """
        Searches contacts by partial name or relationship match.
        Returns list of matching contacts.
        """
        if self._conn is None:
            return []
        try:
            q = f"%{query.strip().lower()}%"
            with self._lock:
                rows = self._conn.execute(
                    "SELECT name, relationship, phone, notes FROM contacts "
                    "WHERE name LIKE ? OR relationship LIKE ? "
                    "ORDER BY updated_at DESC",
                    (q, q),
                ).fetchall()
            return [
                {"name": r["name"], "relationship": r["relationship"],
                 "phone": r["phone"], "notes": r["notes"]}
                for r in rows
            ]
        except Exception as e:
            logger.error(f"[SemanticMemory] search_contacts error: {e}")
            return []

    def get_all_contacts(self) -> str:
        """
        Returns all contacts as a formatted string for prompt injection.
        Format: "  name (relationship)\n  ..."
        """
        if self._conn is None:
            return ""
        try:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT name, relationship FROM contacts ORDER BY name"
                ).fetchall()
            if not rows:
                return ""
            lines = []
            for r in rows:
                rel = f" ({r['relationship']})" if r['relationship'] else ""
                lines.append(f"  {r['name']}{rel}")
            return "\n".join(lines)
        except Exception as e:
            logger.error(f"[SemanticMemory] get_all_contacts error: {e}")
            return ""

    # ── Maintenance ───────────────────────────────────────────────────────────

    def clear_all(self) -> None:
        """
        Deletes ALL records from every table (facts, reminders, preferences, contacts).
        Intended for startup cleanup or manual reset — use with caution.
        """
        if self._conn is None:
            logger.warning("[SemanticMemory] clear_all: DB not initialised — skipping.")
            return
        try:
            with self._lock:
                self._conn.execute("DELETE FROM facts")
                self._conn.execute("DELETE FROM reminders")
                self._conn.execute("DELETE FROM preferences")
                self._conn.execute("DELETE FROM contacts")
                self._conn.commit()
            logger.info("[SemanticMemory] clear_all: all tables wiped. ✅")
        except Exception as e:
            logger.error(f"[SemanticMemory] clear_all error: {e}")
