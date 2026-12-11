"""SQLite store for transcripts, ingest offsets and manual memories."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time
from typing import Iterable, Sequence

from .bm25 import tokenize
from .config import ensure_private_dir
from .model import Record
from .redact import redact

SCHEMA = '''
CREATE TABLE IF NOT EXISTS sessions (
  id INTEGER PRIMARY KEY,
  harness TEXT NOT NULL,
  session_id TEXT NOT NULL,
  path TEXT NOT NULL DEFAULT '',
  title TEXT NOT NULL DEFAULT '',
  started_at TEXT NOT NULL DEFAULT '',
  updated_at TEXT NOT NULL DEFAULT '',
  UNIQUE (harness, session_id)
);
CREATE TABLE IF NOT EXISTS records (
  id INTEGER PRIMARY KEY,
  session_key INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  entry_id TEXT NOT NULL,
  seq INTEGER NOT NULL,
  kind TEXT NOT NULL,
  speaker TEXT NOT NULL,
  ts TEXT NOT NULL,
  cwd TEXT NOT NULL,
  text TEXT NOT NULL,
  tokens TEXT NOT NULL,
  files TEXT NOT NULL DEFAULT '',
  redacted INTEGER NOT NULL DEFAULT 0,
  UNIQUE (session_key, entry_id)
);
CREATE INDEX IF NOT EXISTS records_session ON records(session_key, seq);
CREATE TABLE IF NOT EXISTS ingest_state (
  session_key INTEGER PRIMARY KEY,
  byte_offset INTEGER NOT NULL DEFAULT 0,
  line_offset INTEGER NOT NULL DEFAULT 0,
  record_count INTEGER NOT NULL DEFAULT 0,
  updated_at TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS memories (
  id INTEGER PRIMARY KEY,
  text TEXT NOT NULL,
  tags TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL,
  sha256 TEXT NOT NULL UNIQUE
);
'''


@dataclass(frozen=True)
class Stored:
    id: int
    session_id: str
    entry_id: str
    kind: str
    ts: str
    cwd: str
    text: str
    tokens: tuple[str, ...]


class Store:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        ensure_private_dir(self.path.parent)
        self.db = sqlite3.connect(str(self.path), timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=NORMAL')
        self.db.execute('PRAGMA foreign_keys=ON')
        self.db.executescript(SCHEMA)
        self.db.commit()
        for suffix in ('', '-wal', '-shm'):
            candidate = Path(str(self.path) + suffix)
            if candidate.exists():
                os.chmod(candidate, 0o600)

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> 'Store':
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- sessions and records -------------------------------------------------
    def session_key(self, harness: str, session_id: str, path: str = '', started_at: str = '') -> int:
        now = _now()
        row = self.db.execute('SELECT id FROM sessions WHERE harness=? AND session_id=?',
                              (harness, session_id)).fetchone()
        if row:
            self.db.execute('UPDATE sessions SET updated_at=?, path=CASE WHEN ?<>"" THEN ? ELSE path END WHERE id=?',
                            (now, path, path, row['id']))
            return int(row['id'])
        cursor = self.db.execute(
            'INSERT INTO sessions(harness, session_id, path, started_at, updated_at) VALUES (?,?,?,?,?)',
            (harness, session_id, path, started_at or now, now))
        return int(cursor.lastrowid)

    def insert_records(self, records: Sequence[Record]) -> int:
        if not records:
            return 0
        keys: dict[tuple[str, str], int] = {}
        inserted = 0
        for record in records:
            key = (record.harness, record.session_id)
            if key not in keys:
                keys[key] = self.session_key(record.harness, record.session_id)
            cursor = self.db.execute(
                'INSERT OR IGNORE INTO records(session_key, entry_id, seq, kind, speaker, ts, cwd, text, tokens, files, redacted) '
                'VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                (keys[key], record.entry_id, record.seq, record.kind, record.speaker, record.ts, record.cwd,
                 record.text, ' '.join(tokenize(record.text)), '\n'.join(record.files), int(record.redacted)))
            inserted += cursor.rowcount
            self._touch_title(keys[key], record)
        self.db.commit()
        return inserted

    def _touch_title(self, session_key: int, record: Record) -> None:
        if record.kind != 'user':
            return
        row = self.db.execute('SELECT title FROM sessions WHERE id=?', (session_key,)).fetchone()
        if row and not row['title']:
            title = ' '.join(record.text.split())[:160]
            self.db.execute('UPDATE sessions SET title=? WHERE id=?', (title, session_key))

    # -- ingest offsets -------------------------------------------------------
    def offset(self, session_key: int) -> tuple[int, int]:
        row = self.db.execute('SELECT byte_offset, line_offset FROM ingest_state WHERE session_key=?',
                              (session_key,)).fetchone()
        return (int(row['byte_offset']), int(row['line_offset'])) if row else (0, 0)

    def set_offset(self, session_key: int, byte_offset: int, line_offset: int, record_count: int) -> None:
        self.db.execute(
            'INSERT INTO ingest_state(session_key, byte_offset, line_offset, record_count, updated_at) VALUES (?,?,?,?,?) '
            'ON CONFLICT(session_key) DO UPDATE SET byte_offset=excluded.byte_offset, line_offset=excluded.line_offset, '
            'record_count=excluded.record_count, updated_at=excluded.updated_at',
            (session_key, byte_offset, line_offset, record_count, _now()))
        self.db.commit()

    def records_for_session(self, session_id: str, limit: int = 100000) -> list[Record]:
        """All stored records of one session, in transcript order."""
        rows = self.db.execute(
            'SELECT s.harness, s.session_id, r.entry_id, r.seq, r.kind, r.speaker, r.ts, r.cwd, r.text, r.files, r.redacted '
            'FROM records r JOIN sessions s ON s.id=r.session_key WHERE s.session_id=? ORDER BY r.seq, r.id LIMIT ?',
            (session_id, limit)).fetchall()
        return [Record(harness=row['harness'], session_id=row['session_id'], entry_id=row['entry_id'],
                       seq=int(row['seq']), kind=row['kind'], speaker=row['speaker'], ts=row['ts'],
                       cwd=row['cwd'], text=row['text'],
                       files=tuple(filter(None, row['files'].split('\n'))), redacted=bool(row['redacted']))
                for row in rows]

    # -- queries --------------------------------------------------------------
    def scan(self, limit: int) -> list[Stored]:
        rows = self.db.execute(
            'SELECT r.id, s.session_id, r.entry_id, r.kind, r.ts, r.cwd, r.text, r.tokens '
            'FROM records r JOIN sessions s ON s.id=r.session_key ORDER BY r.id DESC LIMIT ?', (limit,)).fetchall()
        return [Stored(row['id'], row['session_id'], row['entry_id'], row['kind'], row['ts'], row['cwd'],
                       row['text'], tuple(row['tokens'].split())) for row in rows]

    def recent_sessions(self, limit: int = 3) -> list[sqlite3.Row]:
        return self.db.execute(
            'SELECT s.session_id, s.harness, s.title, s.updated_at, COUNT(r.id) AS records '
            'FROM sessions s LEFT JOIN records r ON r.session_key=s.id '
            'GROUP BY s.id ORDER BY s.updated_at DESC LIMIT ?', (limit,)).fetchall()

    def stats(self) -> dict[str, object]:
        sessions = self.db.execute('SELECT COUNT(*) FROM sessions').fetchone()[0]
        records = self.db.execute('SELECT COUNT(*) FROM records').fetchone()[0]
        memories = self.db.execute('SELECT COUNT(*) FROM memories').fetchone()[0]
        first = self.db.execute('SELECT MIN(ts) FROM records').fetchone()[0] or ''
        last = self.db.execute('SELECT MAX(ts) FROM records').fetchone()[0] or ''
        size = self.path.stat().st_size if self.path.exists() else 0
        return dict(sessions=sessions, records=records, memories=memories, first=first, last=last, bytes=size)

    # -- manual memories ------------------------------------------------------
    def remember(self, text: str, tags: str = '') -> int:
        """Store one manual note after replacing credential values."""
        clean, _changed = redact(text)
        digest = hashlib.sha256(clean.encode('utf-8')).hexdigest()
        cursor = self.db.execute('INSERT OR IGNORE INTO memories(text, tags, created_at, sha256) VALUES (?,?,?,?)',
                                 (clean, tags, _now(), digest))
        self.db.commit()
        if cursor.rowcount:
            return int(cursor.lastrowid)
        row = self.db.execute('SELECT id FROM memories WHERE sha256=?', (digest,)).fetchone()
        return int(row['id'])

    def memories(self, limit: int = 50) -> list[sqlite3.Row]:
        return self.db.execute('SELECT * FROM memories ORDER BY id DESC LIMIT ?', (limit,)).fetchall()

    def search_memories(self, query: str, limit: int = 200) -> list[tuple[sqlite3.Row, int]]:
        """Recent notes that share at least one token with ``query``.

        The score is the number of distinct query tokens found in the note, with
        the same tokenizer as the BM25 index. Notes with no shared token are
        never returned; ties keep the newest note first.
        """
        terms = set(tokenize(query or ''))
        if not terms:
            return []
        matches: list[tuple[sqlite3.Row, int]] = []
        for row in self.memories(limit):
            overlap = terms & set(tokenize(str(row['text'])))
            if overlap:
                matches.append((row, len(overlap)))
        matches.sort(key=lambda item: int(item[0]['id']), reverse=True)
        matches.sort(key=lambda item: str(item[0]['created_at']), reverse=True)
        matches.sort(key=lambda item: -item[1])
        return matches

    # -- maintenance ----------------------------------------------------------
    def delete_session(self, session_id: str) -> int:
        row = self.db.execute('SELECT id FROM sessions WHERE session_id=?', (session_id,)).fetchone()
        if not row:
            return 0
        count = self.db.execute('SELECT COUNT(*) FROM records WHERE session_key=?', (row['id'],)).fetchone()[0]
        self.db.execute('DELETE FROM records WHERE session_key=?', (row['id'],))
        self.db.execute('DELETE FROM ingest_state WHERE session_key=?', (row['id'],))
        self.db.execute('DELETE FROM sessions WHERE id=?', (row['id'],))
        self.db.commit()
        return int(count)

    def purge_older_than(self, days: int) -> int:
        if days <= 0:
            return 0
        cutoff = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(time.time() - days * 86400))
        keys = [row['id'] for row in self.db.execute('SELECT id FROM sessions WHERE updated_at < ?', (cutoff,))]
        removed = 0
        for key in keys:
            removed += self.db.execute('SELECT COUNT(*) FROM records WHERE session_key=?', (key,)).fetchone()[0]
            self.db.execute('DELETE FROM records WHERE session_key=?', (key,))
            self.db.execute('DELETE FROM ingest_state WHERE session_key=?', (key,))
            self.db.execute('DELETE FROM sessions WHERE id=?', (key,))
        self.db.commit()
        return int(removed)


def _now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def export_json(rows: Iterable[sqlite3.Row]) -> str:
    return json.dumps([dict(row) for row in rows], ensure_ascii=False)
