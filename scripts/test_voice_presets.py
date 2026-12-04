#!/usr/bin/env python3
"""t3 integration test: named voice presets (voice + speed combos).

Sandboxed like test_kokoro_ui.py — temp config paths, stub page with
inline run_thread, fake Kokoro server for the voice list. Verifies:

  1. history_store: load_presets source filter (None = all, 'voice' =
     only voice rows), upsert_preset overwrite-same-name (no dup rows),
     delete_preset, delete_all_clips leaves params untouched
  2. App boot: PRESET dropdown loaded with '— none —' + saved presets
     (preset survives a fresh App instance = "survives across sessions")
  3. save_voice_preset: empty name -> toast, no row; valid name ->
     params row source='voice', dropdown + map refreshed
  4. save over same name overwrites (exactly one row, new values)
  5. _apply_voice_preset: selection applies voice + speed to the knobs;
     '— none —' is a no-op; malformed rows are skipped
  6. delete_voice_preset: '— none —' refused; a saved preset is removed
     from DB + dropdown
  7. History delete-all (two clicks) keeps the params table intact

Run: .venv/bin/python scripts/test_voice_presets.py
"""
import json
import os
import shutil
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

# --- sandbox: keep the real repo's .cache/.data/.projects untouched ---
SANDBOX = tempfile.mkdtemp(prefix="vrsfx_t3_test_")
for sub in (".cache", ".data", ".projects"):
    os.makedirs(os.path.join(SANDBOX, sub), exist_ok=True)

import config  # noqa: E402
config.CACHE_DIR = os.path.join(SANDBOX, ".cache")
config.DB_PATH = os.path.join(SANDBOX, ".data", "history.db")
config.PROJECTS_DIR = os.path.join(SANDBOX, ".projects")

import voice_client  # noqa: E402
import history_store  # noqa: E402

FAKE_VOICES = ["af_heart", "af_bella", "am_michael", "bf_emma", "jf_nezumi"]


class FakeKokoro(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        p = urlparse(self.path)
        if p.path == "/health":
            body = json.dumps({"ok": True, "loaded": True}).encode()
            self.send_response(200)
        elif p.path == "/v1/voices":
            body = json.dumps({"voices": FAKE_VOICES}).encode()
            self.send_response(200)
        else:
            self.send_response(404)
            body = b""
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        self.send_response(404)
        self.end_headers()


class StubPage:
    """Minimal flet.Page stand-in: run_thread executes inline."""

    def __init__(self):
        self.controls = []
        self.on_resize = None
        self.on_keyboard_event = None
        self.on_disconnect = None

    def add(self, *controls):
        self.controls.extend(controls)

    def update(self):
        pass

    def run_thread(self, handler, *args, **kwargs):
        handler(*args, **kwargs)


class StubEngine:
    def __init__(self, *a, **k):
        self.stopped = 0
        self.enqueued = []
        self.worker_started = 0

    def set_sink(self, sink):
        self.sink = sink

    def start_worker(self):
        self.worker_started += 1

    def stop(self):
        self.stopped += 1

    def enqueue(self, job):
        self.enqueued.append(job)


def build_app():
    import app as app_mod
    app_mod.engine_client.EngineClient = StubEngine
    page = StubPage()
    a = app_mod.App(page)
    return a, app_mod


def param_rows(a, source=None):
    with a._db_lock:
        if source is None:
            return a.hist.execute(
                "SELECT name, params, source FROM params").fetchall()
        return a.hist.execute(
            "SELECT name, params, source FROM params WHERE source = ?",
            (source,)).fetchall()


def main():
    server = HTTPServer(("127.0.0.1", 0), FakeKokoro)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    voice_client.KOKORO_BASE_URL = f"http://127.0.0.1:{port}"

    fails = []

    def check(name, cond, detail=""):
        if cond:
            print(f"  ok  {name}")
        else:
            print(f"  FAIL {name} {detail}")
            fails.append(name)

    try:
        # ---------- 1. history_store level ----------
        print("history_store (source filter + upsert):")
        import sqlite3
        con = sqlite3.connect(":memory:")
        con.execute("CREATE TABLE params (id INTEGER PRIMARY KEY AUTOINCREMENT,"
                    " created_at REAL NOT NULL, name TEXT NOT NULL,"
                    " params TEXT NOT NULL, source TEXT)")
        history_store.save_preset(con, "old", {"voice": "af_x", "speed": 1.0},
                                  source="voice")
        history_store.save_preset(con, "manual-thing", {"steps": 8},
                                  source="manual")
        got_all = history_store.load_presets(con)
        got_voice = history_store.load_presets(con, source="voice")
        check("load_presets(None) returns every source",
              {n for n, _, _ in got_all} == {"old", "manual-thing"},
              f"got {got_all}")
        check("load_presets(source='voice') filters",
              [n for n, _, _ in got_voice] == ["old"], f"got {got_voice}")
        replaced = history_store.upsert_preset(
            con, "old", {"voice": "af_bella", "speed": 1.25}, source="voice")
        rows = history_store.load_presets(con, source="voice")
        check("upsert same name overwrites (1 row, new values)",
              replaced and len(rows) == 1
              and rows[0][1] == {"voice": "af_bella", "speed": 1.25},
              f"rows={rows} replaced={replaced}")
        check("upsert of a NEW name does not claim a replace",
              not history_store.upsert_preset(
                  con, "brand-new", {"voice": "am_michael", "speed": 0.75},
                  source="voice"))
        check("delete_preset removes exactly one row",
              history_store.delete_preset(con, "old", source="voice") == 1
              and len(history_store.load_presets(con, source="voice")) == 1)
        # delete-all-clips must NOT touch params
        con.execute("CREATE TABLE clips (id INTEGER PRIMARY KEY AUTOINCREMENT,"
                    " created_at REAL NOT NULL, project TEXT,"
                    " prompt TEXT NOT NULL, params TEXT, seed TEXT,"
                    " duration REAL, path TEXT, rms REAL, ok INTEGER)")
        history_store.add_clip(con, "p", {"engine": "x"}, None, 1.0,
                               "/tmp/x.wav", 0.1)
        history_store.delete_all_clips(con)
        check("delete_all_clips leaves params untouched",
              len(history_store.load_presets(con)) == 2,
              f"presets={history_store.load_presets(con)}")
        con.close()

        # ---------- 2. App boot loads presets ----------
        print("\nApp boot + preset load:")
        a, app_mod = build_app()
        check("preset map starts empty", a.vpreset_map == {})
        check("preset dropdown has the none entry",
              [o.key for o in a.vpreset_dd.options]
              == [app_mod.App._VPRESET_NONE])
        # seed a preset the way a previous session would have left it
        with a._db_lock:
            history_store.save_preset(a.hist, "narrator",
                                      {"voice": "bf_emma", "speed": 0.75},
                                      source="voice")
        a._load_voice_presets()
        check("saved preset appears in dropdown",
              "narrator" in a.vpreset_map
              and [o.key for o in a.vpreset_dd.options]
              == [app_mod.App._VPRESET_NONE, "narrator"],
              f"map={a.vpreset_map}")
        # "survives across sessions": a FRESH App over the same DB sees it
        a2, _ = build_app()
        check("preset survives a fresh app instance (same DB)",
              a2.vpreset_map.get("narrator") == {"voice": "bf_emma",
                                                 "speed": 0.75},
              f"map={a2.vpreset_map}")
        a = a2

        # ---------- 3. save_voice_preset ----------
        print("\nSAVE current combo:")
        a.vpreset_name.value = ""
        a.save_voice_preset()
        check("empty name refused (no row)",
              len(param_rows(a, "voice")) == 1)
        a.voice_dd.value = "am_michael"
        a.speed_dd.value = "1.25x"
        a.vpreset_name.value = "  hero  "     # whitespace trimmed
        a.save_voice_preset()
        rows = param_rows(a, "voice")
        check("named combo persisted with source='voice'",
              any(n == "hero" and json.loads(p) ==
                  {"voice": "am_michael", "speed": 1.25}
                  for n, p, s in rows), f"rows={rows}")
        check("dropdown refreshed after save",
              "hero" in a.vpreset_map and a.vpreset_dd.value == "hero")

        # ---------- 4. overwrite same name ----------
        print("\nOverwrite same name:")
        a.voice_dd.value = "jf_nezumi"
        a.speed_dd.value = "0.5x"
        a.vpreset_name.value = "hero"
        a.save_voice_preset()
        rows = param_rows(a, "voice")
        hero_rows = [(n, p) for n, p, s in rows if n == "hero"]
        check("overwrite keeps exactly ONE row", len(hero_rows) == 1,
              f"rows={rows}")
        check("overwritten row holds the new combo",
              hero_rows and json.loads(hero_rows[0][1]) ==
              {"voice": "jf_nezumi", "speed": 0.5}, f"rows={rows}")

        # ---------- 5. apply preset ----------
        print("\nApply preset to knobs:")
        a.voice_dd.value = "af_heart"
        a.speed_dd.value = "1x"
        a.vpreset_dd.value = "narrator"
        a._apply_voice_preset()
        check("voice knob applied", a.voice_dd.value == "bf_emma",
              f"voice={a.voice_dd.value}")
        check("speed knob applied", a.speed_dd.value == "0.75x",
              f"speed={a.speed_dd.value}")
        a.vpreset_dd.value = app_mod.App._VPRESET_NONE
        a._apply_voice_preset()
        check("none entry is a no-op", a.voice_dd.value == "bf_emma")
        # malformed row skipped honestly
        with a._db_lock:
            history_store.save_preset(a.hist, "broken", {"nonsense": 1},
                                      source="voice")
        a._load_voice_presets()
        check("malformed preset row skipped", "broken" not in a.vpreset_map)
        with a._db_lock:
            a.hist.execute("DELETE FROM params WHERE name = 'broken'")
            a.hist.commit()

        # ---------- 6. delete preset ----------
        print("\nDEL selected preset:")
        a.vpreset_dd.value = app_mod.App._VPRESET_NONE
        a.delete_voice_preset()
        check("none entry not deletable",
              "narrator" in a.vpreset_map)
        a.vpreset_dd.value = "hero"
        a.delete_voice_preset()
        check("deleted preset gone from DB",
              not any(n == "hero" for n, _, _ in param_rows(a, "voice")))
        check("deleted preset gone from dropdown",
              "hero" not in a.vpreset_map
              and a.vpreset_dd.value == app_mod.App._VPRESET_NONE)

        # ---------- 7. History delete-all keeps params ----------
        print("\nHistory delete-all keeps presets:")
        with a._db_lock:
            a.hist.execute(
                "INSERT INTO clips (created_at, prompt, params, path)"
                " VALUES (1.0, 'x', '{}', ?)",
                (os.path.join(SANDBOX, ".cache", "ghost.wav"),))
            a.hist.commit()
        n_before = len(param_rows(a))
        a._del_all_armed = True          # arm so one click wipes
        a.delete_all_history()
        check("clips wiped",
              a.hist.execute("SELECT COUNT(*) FROM clips").fetchone()[0] == 0)
        check("params table intact after delete-all",
              len(param_rows(a)) == n_before)

    finally:
        server.shutdown()
        server.server_close()
        shutil.rmtree(SANDBOX, ignore_errors=True)

    print()
    if fails:
        print(f"{len(fails)} CHECK(S) FAILED: {fails}")
        return 1
    print("ALL TESTS PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())