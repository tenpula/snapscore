"""Local persistence.

Every exam lives in its own directory (database + files) so that it can be
backed up or deleted as a unit. SQLite in WAL mode with synchronous=FULL
gives crash safety: a committed transaction survives a forced kill.
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

GLOBAL_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL, pw_hash TEXT NOT NULL,
  role TEXT NOT NULL CHECK (role IN ('admin','grader')), created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS exams (
  id TEXT PRIMARY KEY, title TEXT NOT NULL, created_by TEXT, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS exam_members (
  exam_id TEXT NOT NULL, username TEXT NOT NULL, PRIMARY KEY (exam_id, username));
"""

EXAM_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS source_docs (
  id INTEGER PRIMARY KEY, role TEXT NOT NULL, filename TEXT, sha256 TEXT NOT NULL,
  path TEXT, text TEXT, created_at REAL NOT NULL, UNIQUE (role, sha256));
CREATE TABLE IF NOT EXISTS items (
  id TEXT PRIMARY KEY, ord INTEGER NOT NULL, label TEXT NOT NULL, question_text TEXT,
  answer_text TEXT, points REAL, conditions TEXT, issues TEXT NOT NULL DEFAULT '[]',
  confirmed INTEGER NOT NULL DEFAULT 0, box_height REAL NOT NULL DEFAULT 18);
CREATE TABLE IF NOT EXISTS rules (
  id INTEGER PRIMARY KEY, item_id TEXT NOT NULL REFERENCES items(id), version INTEGER NOT NULL,
  rule_json TEXT NOT NULL, source TEXT NOT NULL, status TEXT NOT NULL
    CHECK (status IN ('proposed','approved','superseded','rejected')),
  notes TEXT, created_at REAL NOT NULL, created_by TEXT,
  approved_at REAL, approved_by TEXT, UNIQUE (item_id, version));
CREATE TABLE IF NOT EXISTS llm_runs (
  id INTEGER PRIMARY KEY, item_id TEXT, model TEXT, prompt TEXT, raw_output TEXT,
  accepted INTEGER NOT NULL, errors TEXT, seconds REAL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS students (id TEXT PRIMARY KEY, name TEXT);
CREATE TABLE IF NOT EXISTS sheets (
  id INTEGER PRIMARY KEY, sha256 TEXT UNIQUE NOT NULL, filename TEXT, path TEXT NOT NULL,
  status TEXT NOT NULL, issues TEXT NOT NULL DEFAULT '[]', created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS pages (
  id INTEGER PRIMARY KEY, sheet_id INTEGER NOT NULL REFERENCES sheets(id), page_index INTEGER NOT NULL,
  image_path TEXT, page_no INTEGER, student_id TEXT, status TEXT NOT NULL,
  issues TEXT NOT NULL DEFAULT '[]', quality TEXT, UNIQUE (sheet_id, page_index));
CREATE TABLE IF NOT EXISTS answers (
  id INTEGER PRIMARY KEY, student_id TEXT NOT NULL, item_id TEXT NOT NULL, page_id INTEGER,
  crop_path TEXT, ocr_text TEXT, ocr_conf REAL, recog_status TEXT NOT NULL, text TEXT,
  corrected_by TEXT, corrected_at REAL, UNIQUE (student_id, item_id));
CREATE TABLE IF NOT EXISTS grades (
  id INTEGER PRIMARY KEY, answer_id INTEGER NOT NULL REFERENCES answers(id), rule_id INTEGER,
  status TEXT NOT NULL, score REAL, reason TEXT, evidence TEXT, answer_text TEXT,
  source TEXT NOT NULL CHECK (source IN ('auto','human')), grader TEXT, comment TEXT,
  engine_version TEXT, created_at REAL NOT NULL,
  state TEXT NOT NULL CHECK (state IN ('current','history','pending_approval','rejected')));
CREATE INDEX IF NOT EXISTS grades_answer ON grades(answer_id, state);
CREATE TABLE IF NOT EXISTS jobs (
  id INTEGER PRIMARY KEY, kind TEXT NOT NULL, target TEXT NOT NULL, status TEXT NOT NULL,
  attempts INTEGER NOT NULL DEFAULT 0, error TEXT, updated_at REAL NOT NULL,
  UNIQUE (kind, target));
CREATE TABLE IF NOT EXISTS finalizations (
  id INTEGER PRIMARY KEY, created_at REAL NOT NULL, username TEXT, snapshot TEXT NOT NULL,
  active INTEGER NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY, ts REAL NOT NULL, username TEXT, action TEXT NOT NULL, detail TEXT);
CREATE TABLE IF NOT EXISTS time_study (
  id INTEGER PRIMARY KEY, answer_id INTEGER NOT NULL REFERENCES answers(id), username TEXT NOT NULL,
  started_at REAL NOT NULL, ended_at REAL, score REAL, UNIQUE (answer_id, username));
"""


def _connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), timeout=30, isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=FULL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA secure_delete=ON")
    return conn


@contextmanager
def tx(conn: sqlite3.Connection):
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


def secure_mkdir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path, 0o700)
    return path


def atomic_write(path: Path, data: bytes) -> None:
    """Write via temp file + fsync + rename so a crash never leaves a torn file."""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    dfd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


class DataRoot:
    def __init__(self, root: str | os.PathLike):
        os.umask(0o077)
        self.root = secure_mkdir(Path(root).resolve())
        secure_mkdir(self.root / "exams")
        self.db = _connect(self.root / "app.db")
        self.db.executescript(GLOBAL_SCHEMA)
        os.chmod(self.root / "app.db", 0o600)

    def exam_dir(self, exam_id: str) -> Path:
        if not exam_id or not all(c in "0123456789abcdef" for c in exam_id):
            raise ValueError("invalid exam id")
        return self.root / "exams" / exam_id

    def open_exam(self, exam_id: str) -> sqlite3.Connection:
        d = self.exam_dir(exam_id)
        if not (d / "exam.db").exists():
            raise KeyError(exam_id)
        conn = _connect(d / "exam.db")
        conn.executescript(EXAM_SCHEMA)
        return conn

    def create_exam_storage(self, exam_id: str) -> sqlite3.Connection:
        d = secure_mkdir(self.exam_dir(exam_id))
        for sub in ("files", "pages", "crops", "tmp"):
            secure_mkdir(d / sub)
        conn = _connect(d / "exam.db")
        conn.executescript(EXAM_SCHEMA)
        os.chmod(d / "exam.db", 0o600)
        return conn


def now() -> float:
    return time.time()


def jdump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def jload(text, default=None):
    if text is None:
        return default
    return json.loads(text)
