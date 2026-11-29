"""Local SQLite storage implementing the SilentSpeak ER schema (Section 12.5).

Tables:
  - MODEL_VERSION
  - GESTURE
  - TRAINING_SAMPLE
  - SESSION
  - TRANSLATION_LOG
  - SETTING
"""

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


class SilentSpeakDB:
    """Privacy-first local SQLite database for SilentSpeak."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS MODEL_VERSION (
                model_id INTEGER PRIMARY KEY AUTOINCREMENT,
                version TEXT NOT NULL,
                accuracy REAL NOT NULL,
                trained_on TEXT NOT NULL,
                file_path TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS GESTURE (
                gesture_id INTEGER PRIMARY KEY AUTOINCREMENT,
                label TEXT NOT NULL UNIQUE,
                domain TEXT NOT NULL DEFAULT 'General',
                phrase_text TEXT NOT NULL,
                language TEXT NOT NULL DEFAULT 'en'
            );

            CREATE TABLE IF NOT EXISTS TRAINING_SAMPLE (
                sample_id INTEGER PRIMARY KEY AUTOINCREMENT,
                gesture_id INTEGER NOT NULL,
                landmarks_file TEXT NOT NULL,
                signer_code TEXT NOT NULL DEFAULT 'S01',
                split TEXT NOT NULL DEFAULT 'train',
                FOREIGN KEY (gesture_id) REFERENCES GESTURE(gesture_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS SESSION (
                session_id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_id INTEGER,
                started_at TEXT NOT NULL,
                domain TEXT NOT NULL,
                avg_latency_ms REAL DEFAULT 0.0,
                FOREIGN KEY (model_id) REFERENCES MODEL_VERSION(model_id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS TRANSLATION_LOG (
                log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                gesture_id INTEGER,
                label TEXT NOT NULL,
                confidence REAL NOT NULL,
                timestamp TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES SESSION(session_id) ON DELETE CASCADE,
                FOREIGN KEY (gesture_id) REFERENCES GESTURE(gesture_id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS SETTING (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def set_setting(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT INTO SETTING (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value;",
            (key, str(value)),
        )
        self._conn.commit()

    def get_setting(self, key: str, default: Optional[str] = None) -> Optional[str]:
        row = self._conn.execute(
            "SELECT value FROM SETTING WHERE key = ?;", (key,)
        ).fetchone()
        return row["value"] if row else default

    def upsert_gesture(
        self,
        label: str,
        phrase_text: str,
        domain: str = "General",
        language: str = "en",
    ) -> int:
        self._conn.execute(
            """
            INSERT INTO GESTURE (label, domain, phrase_text, language)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(label) DO UPDATE SET
                domain = excluded.domain,
                phrase_text = excluded.phrase_text,
                language = excluded.language;
            """,
            (label, domain, phrase_text, language),
        )
        self._conn.commit()
        row = self._conn.execute(
            "SELECT gesture_id FROM GESTURE WHERE label = ?;", (label,)
        ).fetchone()
        return int(row["gesture_id"])

    def register_model_version(
        self, version: str, accuracy: float, file_path: str
    ) -> int:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        cur = self._conn.execute(
            "INSERT INTO MODEL_VERSION (version, accuracy, trained_on, file_path) "
            "VALUES (?, ?, ?, ?);",
            (version, float(accuracy), now, str(file_path)),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def get_latest_model_id(self) -> Optional[int]:
        row = self._conn.execute(
            "SELECT model_id FROM MODEL_VERSION ORDER BY model_id DESC LIMIT 1;"
        ).fetchone()
        return int(row["model_id"]) if row else None

    def register_training_sample(
        self,
        label: str,
        landmarks_file: str,
        signer_code: str = "S01",
        split: str = "train",
    ) -> int:
        gesture_id = self.upsert_gesture(label=label, phrase_text=label)
        cur = self._conn.execute(
            "INSERT INTO TRAINING_SAMPLE (gesture_id, landmarks_file, signer_code, split) "
            "VALUES (?, ?, ?, ?);",
            (gesture_id, str(landmarks_file), signer_code, split),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def start_session(self, domain: str, model_id: Optional[int] = None) -> int:
        now = datetime.now(timezone.utc).isoformat()
        cur = self._conn.execute(
            "INSERT INTO SESSION (model_id, started_at, domain, avg_latency_ms) "
            "VALUES (?, ?, ?, 0.0);",
            (model_id, now, domain),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def update_session_latency(self, session_id: int, avg_latency_ms: float) -> None:
        self._conn.execute(
            "UPDATE SESSION SET avg_latency_ms = ? WHERE session_id = ?;",
            (float(avg_latency_ms), session_id),
        )
        self._conn.commit()

    def log_translation(
        self, session_id: int, label: str, confidence: float
    ) -> int:
        row = self._conn.execute(
            "SELECT gesture_id FROM GESTURE WHERE label = ?;", (label,)
        ).fetchone()
        gesture_id = int(row["gesture_id"]) if row else None
        now = datetime.now(timezone.utc).isoformat()
        cur = self._conn.execute(
            "INSERT INTO TRANSLATION_LOG (session_id, gesture_id, label, confidence, timestamp) "
            "VALUES (?, ?, ?, ?, ?);",
            (session_id, gesture_id, label, float(confidence), now),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def get_recent_logs(self, limit: int = 50) -> List[Dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT log_id, session_id, label, confidence, timestamp "
            "FROM TRANSLATION_LOG ORDER BY log_id DESC LIMIT ?;",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def purge_old_logs(self, retention_days: int = 30) -> int:
        cutoff = (
            datetime.now(timezone.utc) - timedelta(days=retention_days)
        ).isoformat()
        cur = self._conn.execute(
            "DELETE FROM TRANSLATION_LOG WHERE timestamp < ?;", (cutoff,)
        )
        self._conn.commit()
        return cur.rowcount

    def clear_all_logs(self) -> None:
        self._conn.execute("DELETE FROM TRANSLATION_LOG;")
        self._conn.execute("DELETE FROM SESSION;")
        self._conn.commit()
