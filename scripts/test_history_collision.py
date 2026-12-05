#!/usr/bin/env python3
"""History-collision regression test (2026-12-05 bug fix).

The bug: regenerating the SAME prompt+seed with a DIFFERENT duration
produced the SAME output filename (the tag hash was sha256(prompt|seed|i)
— duration/steps/cfg were not in it). The re-roll clobbered the .cache
wav AND the .projects/library copy that an OLDER history row pointed at,
so History PLAY sounded like the workbench clip (DB rows 105/106 shared
one library file, content = the newer 3.0 s take).

Secondary mechanism: from_history()/generate() replaced self.rows without
stopping the old rows, orphaning their afplay children which kept
sounding under whatever played next.

Fixes under test:
  1. engine_cli{,_moss,_music}.py: tag = sha256(prompt|seed|i|dur|steps|cfg)
     -> same prompt+seed at different knobs yields different filenames.
  2. app.py hist_row(): library collision guard — never clobber an
     existing library wav with different content; park the new take
     under `name~1.ext`. Identical content reuses the existing copy.
  3. app.py _clear_rows()/from_history(): rows are STOPPED before being
     replaced, so no orphaned afplay bleed.

Stub-page harness (test_timeline_ui / test_kokoro_ui pattern): real App
class, inline run_thread, sandboxed config paths, fake Popen recorder.
No engine, no torch, no audio device, no network.

Run: .venv/bin/python scripts/test_history_collision.py
"""
import hashlib
import io
import os
import shutil
import sys
import tempfile
import contextlib

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

# --- sandbox: keep the real repo's .cache/.data/.projects untouched ---
SANDBOX = tempfile.mkdtemp(prefix="vrsfx_collision_")
for sub in (".cache", ".data", ".projects"):
    os.makedirs(os.path.join(SANDBOX, sub), exist_ok=True)

import config  # noqa: E402
config.CACHE_DIR = os.path.join(SANDBOX, ".cache")
config.DB_PATH = os.path.join(SANDBOX, ".data", "history.db")
config.PROJECTS_DIR = os.path.join(SANDBOX, ".projects")

import audio_utils as au  # noqa: E402
import history_store  # noqa: E402

SR = 44100
_LIB = os.path.join(SANDBOX, ".projects", "library")

fails = []


def check(name, cond, detail=""):
    if cond:
        print(f"  ok  {name}")
    else:
        print(f"  FAIL {name} {detail}")
        fails.append(name)


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def tone_wav(path, seconds, freq, sr=SR, amp=0.4):
    # wav writers do NOT create parent dirs (known repo pitfall)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = int(sr * seconds)
    t = np.linspace(0.0, seconds, n, endpoint=False)
    x = amp * np.sin(2 * np.pi * freq * t)
    au.save_wav(path, x, sr)
    return path


def same_basename_wavs(tag_a, tag_b):
    """Two DIFFERENT-content wavs sharing ONE basename (the collision)."""
    d = os.path.join(SANDBOX, "wavs")
    os.makedirs(d, exist_ok=True)
    a = tone_wav(os.path.join(d, "take_a", "take.wav"), 1.0, 220.0)
    b = tone_wav(os.path.join(d, "take_b", "take.wav"), 2.0, 440.0)
    return a, b


# ----------------------------------------------------------------------
# stub page / engine (test_kokoro_ui pattern — inline run_thread)
# ----------------------------------------------------------------------
class StubPage:
    def __init__(self):
        self.controls = []
        self.width = 1280.0
        self.height = 800.0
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

    def set_sink(self, sink):
        self.sink = sink

    def start_worker(self):
        pass

    def stop(self):
        self.stopped += 1

    def enqueue(self, job):
        self.enqueued.append(job)


def build_app():
    import app as app_mod
    app_mod.engine_client.EngineClient = StubEngine
    # keep the title worker off the network (oMLX may be live)
    app_mod.titles.title_for = lambda p: ""
    page = StubPage()
    a = app_mod.App(page)
    return a, app_mod


class FakeProc:
    """Stand-in for an afplay child: 'still running' until killed."""

    def __init__(self):
        self.killed = False

    def poll(self):
        return None

    def kill(self):
        self.killed = True

    def wait(self):
        return 0


# ----------------------------------------------------------------------
# 1. engine filename uniqueness (the root cause)
# ----------------------------------------------------------------------
def test_engine_tag_uniqueness():
    print("\ntest_engine_tag_uniqueness (MOSS run_job, fake pipe):")
    import engine_cli_moss as em

    class FakePipe:
        def __call__(self, prompt, seconds, num_inference_steps,
                     cfg_scale, seed, negative_prompt, progress_bar_cmd):
            n = int(48000 * seconds)
            t = np.linspace(0.0, seconds, n, endpoint=False)
            return (0.2 * np.sin(2 * np.pi * 220.0 * t)).reshape(1, 1, n)

    out = os.path.join(SANDBOX, "engine_out")
    os.makedirs(out, exist_ok=True)
    job_base = {
        "prompt": "a low deep humming sound", "n": 1, "seeds": [478198],
        "steps": 25, "cfg_scale": 4.0, "out_dir": out,
    }

    def run(duration):
        job = dict(job_base, duration=duration)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            em.run_job(FakePipe(), job)
        return sorted(f for f in os.listdir(out) if f.endswith(".wav"))

    before = set(run(2.0))
    after = run(3.0)          # same prompt+seed, DIFFERENT duration
    new = set(after) - before
    check("different duration -> different filename", len(new) == 1,
          f"before={sorted(before)} after={sorted(after)}")
    # determinism preserved: same knobs again -> same filename, no growth
    third = run(3.0)
    check("same knobs again -> same filename (no duplication)",
          set(third) == set(after), f"{sorted(third)} vs {sorted(after)}")
    # and the two takes are distinct files on disk (no clobber)
    check("both takes exist on disk", len(set(after)) == 2,
          f"{sorted(after)}")


def test_all_clis_have_knob_tag():
    print("\ntest_all_clis_have_knob_tag (source scan):")
    for fname in ("engine_cli.py", "engine_cli_moss.py",
                  "engine_cli_music.py"):
        src = open(os.path.join(REPO, fname)).read()
        check(f"{fname}: tag hash includes dur/steps/cfg",
              "dur:g}|{steps}|{cfg_scale:g}" in src)


# ----------------------------------------------------------------------
# 2. hist_row library collision guard
# ----------------------------------------------------------------------
def test_hist_row_collision_guard():
    print("\ntest_hist_row_collision_guard:")
    a, app_mod = build_app()
    wa, wb = same_basename_wavs("a", "b")
    assert os.path.basename(wa) == os.path.basename(wb) == "take.wav"
    a._backend = "sa3"
    a._job = {"prompt": "take", "seeds": [1], "mode": "mode-a",
              "steps": 8, "cfg": 1.0, "dur": 1.0}

    a.hist_row(wa, 0.3)
    lib_take = os.path.join(_LIB, "take.wav")
    check("first take copied to library", os.path.isfile(lib_take))
    h_a = md5(wa)

    # the collision: a DIFFERENT wav with the SAME basename
    a._job = dict(a._job, dur=2.0)
    a.hist_row(wb, 0.4)
    lib_t1 = os.path.join(_LIB, "take~1.wav")
    check("colliding take parked under take~1.wav", os.path.isfile(lib_t1),
          f"library={sorted(os.listdir(_LIB))}")
    check("OLD library wav untouched (older history row keeps its audio)",
          os.path.isfile(lib_take) and md5(lib_take) == h_a,
          f"md5={md5(lib_take) if os.path.isfile(lib_take) else None}")
    check("new library wav holds the NEW take",
          os.path.isfile(lib_t1) and md5(lib_t1) == md5(wb))

    rows = history_store.recent(a.hist, limit=5)
    paths = [r[4] for r in rows]
    check("history rows point at DISTINCT library files",
          len(set(paths)) == len(paths) == 2, f"paths={paths}")
    check("newest row -> take~1.wav",
          paths and os.path.basename(paths[0]) == "take~1.wav",
          f"newest={paths[0] if paths else None}")

    # identical content -> reuse the existing copy, no ~2 file
    d = os.path.join(SANDBOX, "wavs", "take_c")
    os.makedirs(d, exist_ok=True)
    wc = shutil.copy2(wa, os.path.join(d, "take.wav"))
    a._job = dict(a._job, dur=1.0)
    a.hist_row(wc, 0.3)
    check("identical content reuses existing library copy",
          not os.path.exists(os.path.join(_LIB, "take~2.wav")),
          f"library={sorted(os.listdir(_LIB))}")
    rows = history_store.recent(a.hist, limit=5)
    check("identical-content row points back at take.wav",
          os.path.basename(rows[0][4]) == "take.wav",
          f"newest={rows[0][4]}")


# ----------------------------------------------------------------------
# 3. playback hygiene: no orphaned afplay when rows are replaced
# ----------------------------------------------------------------------
def test_from_history_stops_old_rows():
    print("\ntest_from_history_stops_old_rows:")
    a, app_mod = build_app()
    d = os.path.join(SANDBOX, "play")
    os.makedirs(d, exist_ok=True)
    wA = tone_wav(os.path.join(d, "clipA.wav"), 1.0, 220.0)
    wB = tone_wav(os.path.join(d, "clipB.wav"), 1.0, 440.0)

    # a workbench row that is 'currently playing'
    old = app_mod.ClipRow(a, wA, 0.3)
    proc = FakeProc()
    old.proc = proc
    old.playing = True
    a.rows = [old]

    # record (never spawn) afplay children
    real_popen = app_mod.subprocess.Popen
    calls = []

    class Recorder:
        def __call__(self, cmd, **kw):
            calls.append(list(cmd))
            return FakeProc()

    app_mod.subprocess.Popen = Recorder()
    try:
        a.from_history("clip B", wB, 0.3, play=True)
    finally:
        app_mod.subprocess.Popen = real_popen

    check("old workbench row's afplay was killed", proc.killed,
          f"killed={proc.killed}")
    check("workbench now holds ONLY the history clip",
          len(a.rows) == 1 and a.rows[0].path == wB,
          f"rows={[r.path for r in a.rows]}")
    check("played audio is the HISTORY wav, not the workbench one",
          any(wB in c for c in calls) and not any(wA in c for c in calls),
          f"popen calls={calls}")


def test_clear_rows_stops():
    print("\ntest_clear_rows_stops:")
    a, app_mod = build_app()
    d = os.path.join(SANDBOX, "play2")
    os.makedirs(d, exist_ok=True)
    w = tone_wav(os.path.join(d, "clip.wav"), 0.5, 330.0)
    r1 = app_mod.ClipRow(a, w, 0.2)
    r2 = app_mod.ClipRow(a, w, 0.2)
    p1, p2 = FakeProc(), FakeProc()
    r1.proc, r2.proc = p1, p2
    a.rows = [r1, r2]
    a._clear_rows()
    check("_clear_rows kills every row's playback", p1.killed and p2.killed,
          f"p1={p1.killed} p2={p2.killed}")
    check("rows list emptied", a.rows == [])


# ----------------------------------------------------------------------
def main():
    try:
        test_engine_tag_uniqueness()
        test_all_clis_have_knob_tag()
        test_hist_row_collision_guard()
        test_from_history_stops_old_rows()
        test_clear_rows_stops()
    finally:
        shutil.rmtree(SANDBOX, ignore_errors=True)
    print()
    if fails:
        print(f"{len(fails)} CHECK(S) FAILED: {fails}")
        return 1
    print("ALL TESTS PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())