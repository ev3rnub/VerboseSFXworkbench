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
    # t5 migration: title column for model-generated clip names (old DBs)
    cols = {row[1] for row in con.execute("PRAGMA table_info(clips)")}
    if "title" not in cols:
        con.execute("ALTER TABLE clips ADD COLUMN title TEXT")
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
    return con.execute("SELECT last_insert_rowid()").fetchone()[0]


def recent(con, limit: int = 12, project: str | None = None):
    """Row layout (index -> field): 0=id, 1=created_at, 2=prompt, 3=seed,
    4=path, 5=rms, 6=ok, 7=title (t5; None until the title worker lands).
    id first so rows can be deleted individually."""
    if project is None:
        cur = con.execute(
            "SELECT id, created_at, prompt, seed, path, rms, ok, title"
            " FROM clips ORDER BY created_at DESC, id DESC LIMIT ?",
            (limit,))
    else:
        cur = con.execute(
            "SELECT id, created_at, prompt, seed, path, rms, ok, title"
            " FROM clips WHERE project = ? OR project IS NULL"
            " ORDER BY created_at DESC, id DESC LIMIT ?", (project, limit))
    return cur.fetchall()


def delete_clip(con, clip_id: int):
    """Delete one history row; returns the wav path it referenced (or None).
    The caller decides whether to unlink the file."""
    row = con.execute("SELECT path FROM clips WHERE id = ?",
                      (clip_id,)).fetchone()
    con.execute("DELETE FROM clips WHERE id = ?", (clip_id,))
    con.commit()
    return row[0] if row else None


def delete_all_clips(con):
    """Delete every history row; returns (row_count, [wav paths])."""
    rows = con.execute("SELECT path FROM clips").fetchall()
    con.execute("DELETE FROM clips")
    con.commit()
    return len(rows), [r[0] for r in rows]


def set_title(con, clip_id: int, title: str):
    """Attach a model-generated clip title (t5). Best effort — the UI
    falls back to the raw prompt whenever title is NULL/empty."""
    con.execute("UPDATE clips SET title = ? WHERE id = ?", (title, clip_id))
    con.commit()


def save_preset(con, name: str, params: dict, source: str = "manual"):
    con.execute(
        "INSERT INTO params (created_at, name, params, source) VALUES"
        " (?,?,?,?)",
        (time.time(), name, json.dumps(params, ensure_ascii=False), source))
    con.commit()


def upsert_preset(con, name: str, params: dict, source: str = "voice"):
    """Insert-or-replace a preset: same (name, source) is DELETED first so
    saving over an existing name never stacks duplicates (t3 spec).
    Returns True when an old row was replaced."""
    old = con.execute("SELECT id FROM params WHERE name = ? AND source = ?",
                      (name, source)).fetchall()
    save_preset(con, name, params, source=source)
    if old:
        ids = [r[0] for r in old]
        con.execute(
            "DELETE FROM params WHERE id IN (%s)" % ",".join("?" * len(ids)),
            ids)
        con.commit()
    return bool(old)


def delete_preset(con, name: str, source: str = "voice"):
    """Delete one preset by (name, source); returns rows deleted."""
    cur = con.execute("DELETE FROM params WHERE name = ? AND source = ?",
                      (name, source))
    con.commit()
    return cur.rowcount


def load_presets(con, limit: int = 10, source: str | None = None):
    """Presets newest-first. source=None returns every source; a source
    string narrows to that origin (e.g. 'voice' for kokoro presets)."""
    if source is None:
        cur = con.execute(
            "SELECT name, params, source FROM params"
            " ORDER BY created_at DESC, id DESC LIMIT ?", (limit,))
    else:
        cur = con.execute(
            "SELECT name, params, source FROM params WHERE source = ?"
            " ORDER BY created_at DESC, id DESC LIMIT ?", (source, limit))
    return [(n, json.loads(p), s) for n, p, s in cur.fetchall()]
