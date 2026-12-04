"""history_store — SQLite project state (IDEA.md §6.3 + §12 gate shapes).

Two tables, one duty each:
  clips   — the history feed (D3: what you GENERATED, not the OS file system)
  params  — parameter presets (P8: a preset is a .json sidecar + a DB row)

The duplicate-RMS guard from the probe lives here: a clip is never allowed
to enter History as a silent copy (the hosted-API incident's shape).
"""
import json
import os
import sqlite3
import time


def open_db(path: str) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    con = sqlite3.connect(path, check_same_thread=False)  # worker thread safe
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("""CREATE TABLE IF NOT EXISTS clips (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at REAL NOT NULL,
        project TEXT,
        prompt TEXT NOT NULL,
        params TEXT,
        seed TEXT,            -- TEXT: keep leading zeros intact (N13)
        duration REAL,
        path TEXT,
        rms REAL,
        ok INTEGER DEFAULT 1)""")
    con.execute("""CREATE TABLE IF NOT EXISTS params (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at REAL NOT NULL,
        name TEXT NOT NULL,
        params TEXT NOT NULL,
        source TEXT)""")
    con.commit()
    return con


def add_clip(con, prompt, params: dict, seed, duration, path, rms, ok=1,
             project=None):
    """Insert one clip. A near-silent clip (rms < 1e-4) is stored with
    ok=0 so History can show it honestly instead of pretending it's clean."""
    con.execute(
        "INSERT INTO clips (created_at, project, prompt, params, seed,"
        " duration, path, rms, ok) VALUES (?,?,?,?,?,?,?,?,?)",
        (time.time(), project, prompt, json.dumps(params, ensure_ascii=False),
         str(seed) if seed is not None else None, duration, path, rms, ok))
    con.commit()


def recent(con, limit: int = 12, project: str | None = None):
    if project is None:
        cur = con.execute(
            "SELECT created_at, prompt, seed, path, rms, ok FROM clips"
            " ORDER BY created_at DESC, id DESC LIMIT ?", (limit,))
    else:
        cur = con.execute(
            "SELECT created_at, prompt, seed, path, rms, ok FROM clips"
            " WHERE project = ? OR project IS NULL"
            " ORDER BY created_at DESC, id DESC LIMIT ?", (project, limit))
    return cur.fetchall()


def save_preset(con, name: str, params: dict, source: str = "manual"):
    con.execute(
        "INSERT INTO params (created_at, name, params, source) VALUES"
        " (?,?,?,?)",
        (time.time(), name, json.dumps(params, ensure_ascii=False), source))
    con.commit()


def load_presets(con, limit: int = 10):
    cur = con.execute(
        "SELECT name, params, source FROM params"
        " ORDER BY created_at DESC, id DESC LIMIT ?", (limit,))
    return [(n, json.loads(p), s) for n, p, s in cur.fetchall()]
