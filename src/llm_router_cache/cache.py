"""Persistent answer cache in SQLite: exact lookup first, then guarded cosine similarity."""

import hashlib
import json
import sqlite3
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import guard

_SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    id INTEGER PRIMARY KEY,
    namespace TEXT NOT NULL,
    query TEXT NOT NULL,
    vector BLOB,
    answer TEXT NOT NULL,
    model TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    expires_at REAL NOT NULL,
    last_used REAL NOT NULL,
    UNIQUE (namespace, query)
);
CREATE INDEX IF NOT EXISTS by_last_used ON entries (last_used);
CREATE INDEX IF NOT EXISTS by_expiry ON entries (expires_at);
"""
_SELECT_ENTRY = "SELECT id, query, answer, model, input_tokens, output_tokens FROM entries "
_MAX_CANDIDATES = 5


@dataclass(frozen=True)
class Entry:
    id: int
    query: str
    answer: str
    model: str
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class SemanticResult:
    entry: Entry | None
    similarity: float | None
    rejections: Counter[str]  # guard rule -> candidates it rejected


def namespace_key(**parts: str | int) -> str:
    """Hash everything that must match before an answer may be reused."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


class AnswerCache:
    def __init__(
        self,
        path: str,
        *,
        threshold: float,
        ttl_s: float,
        max_entries: int,
        use_guard: bool = True,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.threshold = threshold
        self._ttl_s = ttl_s
        self._max_entries = max_entries
        self._use_guard = use_guard
        self._clock = clock
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        self._db.close()

    def __len__(self) -> int:
        with self._lock:
            return self._db.execute("SELECT count(*) FROM entries").fetchone()[0]

    def _touch(self, entry_id: int, now: float) -> None:
        self._db.execute("UPDATE entries SET last_used = ? WHERE id = ?", (now, entry_id))

    def get_exact(self, namespace: str, query: str) -> Entry | None:
        now = self._clock()
        with self._lock:
            row = self._db.execute(
                _SELECT_ENTRY + "WHERE namespace = ? AND query = ? AND expires_at > ?",
                (namespace, query, now),
            ).fetchone()
            if row is None:
                return None
            self._touch(row[0], now)
        return Entry(*row)

    def find_similar(self, namespace: str, query: str, vector: np.ndarray) -> SemanticResult:
        """Brute-force scan of one namespace. Linear, but always consistent with the database."""
        now = self._clock()
        rejections: Counter[str] = Counter()
        with self._lock:
            rows = self._db.execute(
                "SELECT id, vector FROM entries "
                "WHERE namespace = ? AND expires_at > ? AND vector IS NOT NULL",
                (namespace, now),
            ).fetchall()
            if not rows:
                return SemanticResult(None, None, rejections)
            matrix = np.frombuffer(b"".join(row[1] for row in rows), dtype=np.float32)
            scores = matrix.reshape(len(rows), -1) @ vector
            for index in np.argsort(scores)[::-1][:_MAX_CANDIDATES]:
                if scores[index] < self.threshold:
                    break
                row = self._db.execute(_SELECT_ENTRY + "WHERE id = ?", (rows[index][0],)).fetchone()
                if row is None:  # another process evicted it meanwhile
                    continue
                entry = Entry(*row)
                rule = guard.mismatch(query, entry.query) if self._use_guard else None
                if rule is None:
                    self._touch(entry.id, now)
                    return SemanticResult(entry, float(scores[index]), rejections)
                rejections[rule] += 1
        return SemanticResult(None, None, rejections)

    def put(
        self,
        namespace: str,
        query: str,
        vector: np.ndarray | None,
        *,
        answer: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
    ) -> None:
        now = self._clock()
        blob = None if vector is None else vector.astype(np.float32).tobytes()
        values = (namespace, query, blob, answer, model, input_tokens, output_tokens)
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO entries (namespace, query, vector, answer, model, "
                "input_tokens, output_tokens, expires_at, last_used) VALUES (?,?,?,?,?,?,?,?,?)",
                (*values, now + self._ttl_s, now),
            )
            self._db.execute("DELETE FROM entries WHERE expires_at <= ?", (now,))
            self._db.execute(
                "DELETE FROM entries WHERE id IN (SELECT id FROM entries "
                "ORDER BY last_used DESC, id DESC LIMIT -1 OFFSET ?)",
                (self._max_entries,),
            )
