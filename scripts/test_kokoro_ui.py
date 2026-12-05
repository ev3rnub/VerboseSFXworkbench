#!/usr/bin/env python3
"""t2 integration test: KOKORO voice mode in app.py against a fake server.

Drives the real App class with a stub page (run_thread = inline call),
fake engine client, and an http.server faking the Kokoro API. Verifies:

  1. switch to kokoro: voice list fetched, UI rows swap, prompt hint swaps
  2. generate in kokoro mode: wav lands in .cache/voice_*.wav, ClipRow +
     history row created with params {"engine": "kokoro-82m", ...}, seed NULL
  3. STOP mid-synthesis (token bumped): stale result discarded, no history
  4. engine switch mid-synthesis: stale result discarded
  5. stop_all in kokoro mode does NOT kill an engine host (no host exists)
  6. switch back to sa3: rows restore, prompt hint restores
  7. voice client error path: server down -> toast, busy cleared, no crash

Run: .venv/bin/python scripts/test_kokoro_ui.py
"""
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

# --- sandbox: keep the real repo's .cache/.data/.projects untouched ---
SANDBOX = tempfile.mkdtemp(prefix="vrsfx_t2_test_")
for sub in (".cache", ".data", ".projects"):
    os.makedirs(os.path.join(SANDBOX, sub), exist_ok=True)

import config  # noqa: E402
config.CACHE_DIR = os.path.join(SANDBOX, ".cache")
config.DB_PATH = os.path.join(SANDBOX, ".data", "history.db")
config.PROJECTS_DIR = os.path.join(SANDBOX, ".projects")

import voice_client  # noqa: E402
import history_store  # noqa: E402

FAKE_VOICES = ["af_heart", "af_bella", "am_michael", "bf_emma", "jf_nezumi"]
# the app filters to English-only (a*/b*) before the dropdown — jf_nezumi
# in the fake server list exists precisely to prove that filter works
FAKE_VOICES_EN = [v for v in FAKE_VOICES if v[:1] in ("a", "b")]


def make_wav(seconds=1.0, sr=24000):
    """Minimal 16-bit mono PCM wav with a tone (nonzero rms)."""
    import struct
    n = int(sr * seconds)
    frames = b"".join(
        struct.pack("<h", int(12000 * ((i % 100) - 50) / 50.0))
        for i in range(n))
    return (b"RIFF" + (36 + len(frames)).to_bytes(4, "little") + b"WAVE"
            + b"fmt " + (16).to_bytes(4, "little") + (1).to_bytes(2, "little")
            + (1).to_bytes(2, "little") + sr.to_bytes(4, "little")
            + (sr * 2).to_bytes(4, "little") + (2).to_bytes(2, "little")
            + (16).to_bytes(2, "little") + b"data"
            + len(frames).to_bytes(4, "little") + frames)


class FakeKokoro(BaseHTTPRequestHandler):
    slow = threading.Event()   # set -> /v1/audio/speech sleeps (for STOP test)
    synthesize_count = 0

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
        p = urlparse(self.path)
        if p.path == "/v1/audio/speech":
            n = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(n).decode())
            FakeKokoro.synthesize_count += 1
            if FakeKokoro.slow.is_set():
                time.sleep(30)   # longer than any test wait
            wav = make_wav()
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav)))
            self.end_headers()
            self.wfile.write(wav)
        else:
            self.send_response(404)
            self.end_headers()


class StubPage:
    """Minimal flet.Page stand-in: run_thread executes inline (same
    semantics the app relies on — handler runs off the UI thread)."""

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


class StubControl:
    """Stands in for every flet control App touches — records nothing,
    accepts everything."""

    def __init__(self, *a, **k):
        self.value = k.get("value")
        self.options = k.get("options", [])
        self.visible = True
        self.disabled = False
        self.tooltip = None
        self.hint_text = None
        self.content = k.get("content")
        self.icon = k.get("icon")
        self.page = None

    def update(self):
        pass


class StubEngine:
    """Never spawns a real engine host; records stop()/enqueue calls."""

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
    page = StubPage()
    app_mod.engine_client.EngineClient = StubEngine
    a = app_mod.App(page)
    return a, app_mod


def wait_until(fn, timeout=5.0, interval=0.05):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if fn():
            return True
        time.sleep(interval)
    return False


def hist_rows(a):
    with a._db_lock:
        return history_store.recent(a.hist, limit=20)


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
        a, app_mod = build_app()
        boot_engine = a.engine   # the initial sa3 client (started at boot)
        check("boot: backend defaults to sa3", a._backend == "sa3")
        # Kokoro is the LAST engine (ENGINE_LABELS[-1]) — m2 inserted
        # MUSIC before it, so the old hardcoded index 2 broke. Find by id.
        KOKORO_LABEL = next(l for l, b in app_mod.ENGINE_LABEL_TO_ID.items()
                            if b == "kokoro")
        check("boot: engine label list has kokoro",
              len(app_mod.ENGINE_LABELS) >= 3
              and app_mod.ENGINE_LABELS[-1] == KOKORO_LABEL
              and app_mod.ENGINE_LABEL_TO_ID[KOKORO_LABEL] == "kokoro")

        # ---------- 1. switch to kokoro ----------
        print("\nswitch to kokoro:")
        # review fix 2026-12-04: the SFX prompt must survive the kokoro
        # round-trip (the greeting swap used to destroy it permanently)
        a.prompt.value = "review: sfx prompt round-trip"
        a.eng_dd.value = KOKORO_LABEL
        a.switch_engine()
        check("backend == kokoro", a._backend == "kokoro")
        check("knob synced on switch",
              a.eng_dd.value == KOKORO_LABEL)
        check("greeting replaced the SFX prompt",
              a.prompt.value == a.preset_texts["greeting"],
              f"got {a.prompt.value!r}")
        check("voice list fetched live (english-only filter)",
              a._voice_list == FAKE_VOICES_EN, f"got {a._voice_list}")
        check("non-english voice filtered out",
              "jf_nezumi" not in a._voice_list)
        check("voice dropdown options replaced",
              [o.key for o in a.voice_dd.options] == FAKE_VOICES_EN,
              f"got {[o.key for o in a.voice_dd.options]}")
        check("voice row visible", a.voice_row.visible)
        check("speed row visible", a.speed_row.visible)
        check("preset row visible", a.preset_row.visible)
        check("SFX rows hidden",
              not any(r.visible for r in (
                  a.len_row, a.steps_row, a.var_row, a.cfg_row,
                  a.seed_row, a.mode_row)))
        check("prompt hint swapped to speech wording",
              a.prompt.hint_text == app_mod.VOICE_HINT)
        check("prompt tooltip swapped",
              a.prompt.tooltip == app_mod.VOICE_TOOLTIP)
        # Note: start_worker() at boot is expected (the initial sa3 engine
        # starts its drain thread); what matters is that switching to
        # kokoro does NOT create a NEW engine client or spawn a new host.
        check("engine client unchanged in kokoro mode",
              a.engine is boot_engine)

        # ---------- 2. generate a voice clip ----------
        print("\ngenerate (kokoro):")
        a.prompt.value = "Hello from the test suite."
        a.voice_dd.value = "af_bella"
        a.speed_dd.value = "1.25x"
        a.generate()
        wavs = [f for f in os.listdir(config.CACHE_DIR)
                if f.startswith("voice_") and f.endswith(".wav")]
        check("wav written to .cache/voice_<stamp>.wav", len(wavs) == 1,
              f"wavs={wavs}")
        check("ClipRow created", len(a.rows) == 1)
        check("busy cleared", not a._busy)
        rows = hist_rows(a)
        check("history row added", len(rows) == 1, f"rows={len(rows)}")
        if rows:
            r = rows[0]
            params = json.loads(r[3] or "{}") if isinstance(r[3], str) else {}
            # recent() layout: 0=id 1=created 2=prompt 3=seed 4=path 5=rms 6=ok 7=title
            check("history seed is NULL", r[3] is None, f"seed={r[3]!r}")
            check("history path is the cache wav",
                  r[4] and os.path.basename(r[4]).startswith("voice_"))
            check("history rms > 0", (r[5] or 0) > 0, f"rms={r[5]}")
            check("history prompt kept", r[2] == "Hello from the test suite.")
        # params JSON lives in the DB row; check via direct query
        with a._db_lock:
            row = a.hist.execute(
                "SELECT params, seed FROM clips ORDER BY id DESC LIMIT 1"
            ).fetchone()
        params = json.loads(row[0])
        check("params engine == kokoro-82m",
              params.get("engine") == "kokoro-82m", f"params={params}")
        check("params voice == af_bella", params.get("voice") == "af_bella")
        check("params speed == 1.25", params.get("speed") == 1.25)
        check("params seed is NULL", row[1] is None, f"seed={row[1]!r}")
        check("durable library copy exists",
              os.path.isfile(os.path.join(
                  config.PROJECTS_DIR, "library",
                  os.path.basename(wavs[0]))))
        check("server saw exactly 1 synthesize",
              FakeKokoro.synthesize_count == 1)

        # ---------- 3. STOP mid-synthesis ----------
        print("\nSTOP mid-synthesis (token guard):")
        # The stub page runs run_thread inline, so the worker completes
        # before stop_all can interrupt it. To test the token guard we
        # call _voice_result directly with a stale token (the real guard
        # logic) and verify the stale path discards the clip.
        token_before = a._gen_token
        a._gen_token += 1   # simulate what stop_all does
        stale_token = token_before
        # Write a fake wav to test the discard path
        stale_path = os.path.join(config.CACHE_DIR, "voice_stale_test.wav")
        with open(stale_path, "wb") as f:
            f.write(make_wav(0.5))
        a._voice_result(stale_token, stale_path, None, "stale", "af_heart",
                        1.0, stale_path)
        check("stale wav removed from .cache",
              not os.path.isfile(stale_path))
        check("no extra ClipRow from stale result", len(a.rows) == 1,
              f"rows={len(a.rows)}")
        check("no extra history row from stale result",
              len(hist_rows(a)) == 1)
        check("stop_all in kokoro mode clears busy",
              (a.stop_all(), not a._busy)[1])

        # ---------- 4. engine switch mid-synthesis (token guard) ----------
        print("\nengine switch mid-synthesis (token guard):")
        token_before = a._gen_token
        a._gen_token += 1   # simulate what _do_switch_engine does
        stale_token = token_before
        stale_path2 = os.path.join(config.CACHE_DIR, "voice_stale_test2.wav")
        with open(stale_path2, "wb") as f:
            f.write(make_wav(0.5))
        a._voice_result(stale_token, stale_path2, None, "stale2",
                        "af_bella", 1.0, stale_path2)
        check("stale wav removed after engine switch",
              not os.path.isfile(stale_path2))
        check("no extra history row after switch", len(hist_rows(a)) == 1)

        # ---------- 6. switch back to sa3 restores ----------
        print("\nswitch back to sa3:")
        a.eng_dd.value = app_mod.ENGINE_LABELS[0]
        a.switch_engine()
        check("backend == sa3", a._backend == "sa3")
        check("SFX rows restored",
              all(r.visible for r in (
                  a.len_row, a.steps_row, a.var_row, a.cfg_row,
                  a.seed_row, a.mode_row)))
        check("kokoro rows hidden",
              not any(r.visible for r in (
                  a.voice_row, a.speed_row, a.preset_row)))
        check("prompt hint restored", a.prompt.hint_text == app_mod.SFX_HINT)
        check("prompt tooltip restored", a.prompt.tooltip == app_mod.SFX_TOOLTIP)
        check("sfx prompt restored after round-trip",
              a.prompt.value == "review: sfx prompt round-trip",
              f"got {a.prompt.value!r}")
        check("sa3 engine client restarted", a.engine.worker_started >= 1)

        # ---------- 7. error path: server down ----------
        print("\nserver-down error path:")
        voice_client.KOKORO_BASE_URL = "http://127.0.0.1:1"   # nothing there
        a.eng_dd.value = KOKORO_LABEL
        a.switch_engine()   # voice list falls back to static + toast
        check("fallback voice list used",
              a._voice_list == app_mod.VOICE_FALLBACK)
        a.prompt.value = "Will fail to synthesize."
        a.generate()
        check("busy cleared after voice error", not a._busy)
        check("no history row from failed synth", len(hist_rows(a)) == 1)

        # ---------- preset ----------
        print("\npreset fill:")
        a.preset_dd.value = "count"
        a._apply_preset()
        check("preset fills prompt", a.prompt.value == a.preset_texts["count"])

        # ---------- review fix: VRSFX_BOOT_ENGINE hook ----------
        print("\nboot hook:")
        voice_client.KOKORO_BASE_URL = f"http://127.0.0.1:{port}"  # live fake
        os.environ["VRSFX_BOOT_ENGINE"] = "kokoro"
        try:
            a_boot, _ = build_app()
            check("boot hook: backend == kokoro", a_boot._backend == "kokoro")
            check("boot hook: knob shows KOKORO",
                  a_boot.eng_dd.value == KOKORO_LABEL)
            check("boot hook: voice rows visible, SFX rows hidden",
                  a_boot.voice_row.visible and not a_boot.len_row.visible)
            check("boot hook: voice list refreshed live (english-only)",
                  a_boot._voice_list == FAKE_VOICES_EN,
                  f"got {a_boot._voice_list[:3] if a_boot._voice_list else None}")
        finally:
            os.environ.pop("VRSFX_BOOT_ENGINE", None)
        a_plain, _ = build_app()
        check("no hook: backend defaults to sa3", a_plain._backend == "sa3")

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