#!/usr/bin/env python3
"""Prompt-truncation regression test (2026-12-05 bug fix).

The bug: selecting/PLAY-ing a clip in the HISTORY card surfaced a CUT-OFF
prompt. Four truncation points lost the tail permanently:

  1. hist_row():  DB prompt column was saved as prompt[:80] — the tail of
     every long prompt was gone before it ever reached the UI.
  2. render_history(): the row label used raw_prompt[:48] with NO ellipsis
     (looked like the prompt itself ended mid-word), and the closures
     (PLAY restore, timeline tap, drag payload) all carried that 48-char
     fragment instead of the full prompt. The tooltip only showed the
     full prompt when a title existed.
  3. _tl_add(): timeline chips stored prompt[:40].
  4. _tl_save(): the TIMELINE history desc stored first_prompt[:48].

Fix: truncation is DISPLAY-ONLY now — DB/chips/closures carry the FULL
prompt; labels ellipsize honestly ("…" when cut); tooltips and chip
tooltips carry the full text.

Stub-page harness (test_history_collision pattern): real App class,
inline run_thread, sandboxed config, fake Popen recorder (never spawns
afplay). No engine, no audio, no network.

Run: .venv/bin/python scripts/test_prompt_truncation.py
"""
import os
import shutil
import sys
import tempfile

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

# --- sandbox: keep the real repo's .cache/.data/.projects untouched ---
SANDBOX = tempfile.mkdtemp(prefix="vrsfx_prompt_trunc_")
for sub in (".cache", ".data", ".projects"):
    os.makedirs(os.path.join(SANDBOX, sub), exist_ok=True)

import config  # noqa: E402
config.CACHE_DIR = os.path.join(SANDBOX, ".cache")
config.DB_PATH = os.path.join(SANDBOX, ".data", "history.db")
config.PROJECTS_DIR = os.path.join(SANDBOX, ".projects")

import audio_utils as au  # noqa: E402
import history_store  # noqa: E402

SR = 44100
# a >200-char prompt: long enough to blow past EVERY old truncation cap
LONG = ("TrackType: SFX cinematic intro, light melody 0s-10s with a "
        "dramatic buildup, orchestral hits at the transitions, wide "
        "stereo image, tape saturation on the tails, the whole thing "
        "resolving into a deep sub-bass hum that fades out slowly over "
        "the last four seconds with a long reverb decay")
assert len(LONG) > 200, f"test prompt too short: {len(LONG)}"

fails = []


def check(name, cond, detail=""):
    if cond:
        print(f"  ok  {name}")
    else:
        print(f"  FAIL {name} {detail}")
        fails.append(name)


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
        self.enqueued = []

    def set_sink(self, sink):
        pass

    def start_worker(self):
        pass

    def stop(self):
        pass

    def enqueue(self, job):
        self.enqueued.append(job)


def build_app(db_name="history.db"):
    # per-test DB: the sandbox is shared, and recent() would otherwise
    # leak rows from earlier tests in the same run
    config.DB_PATH = os.path.join(SANDBOX, ".data", db_name)
    import app as app_mod
    app_mod.engine_client.EngineClient = StubEngine
    app_mod.titles.title_for = lambda p: ""
    page = StubPage()
    a = app_mod.App(page)
    return a, app_mod


def find_all(root, pred, out=None):
    if out is None:
        out = []
    if pred(root):
        out.append(root)
    for attr in ("controls", "content"):
        child = getattr(root, attr, None)
        if child is None:
            continue
        if isinstance(child, (list, tuple)):
            for c in child:
                if c is not None:
                    find_all(c, pred, out)
        else:
            find_all(child, pred, out)
    return out


def make_wav(seconds=1.0):
    d = os.path.join(SANDBOX, "wavs")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"clip_{int(seconds * 1000)}.wav")
    n = int(SR * seconds)
    t = np.linspace(0.0, seconds, n, endpoint=False)
    au.save_wav(p, 0.3 * np.sin(2 * np.pi * 220.0 * t), SR)
    return p


# ----------------------------------------------------------------------
def test_db_stores_full_prompt():
    print("\ntest_db_stores_full_prompt:")
    a, app_mod = build_app("db_store.db")
    w = make_wav(1.0)
    a._backend = "sa3"
    a._job = {"prompt": LONG, "seeds": [7], "mode": "mode-a",
              "steps": 8, "cfg": 1.0, "dur": 1.0}
    a.hist_row(w, 0.3)
    rows = history_store.recent(a.hist, limit=5)
    check("DB prompt column == FULL prompt (no [:80] cap)",
          rows and rows[0][2] == LONG,
          f"len={len(rows[0][2]) if rows else None}")


def test_render_and_play_keep_full_prompt():
    print("\ntest_render_and_play_keep_full_prompt:")
    a, app_mod = build_app("db_render.db")
    w = make_wav(2.0)
    a._backend = "sa3"
    a._job = {"prompt": LONG, "seeds": [7], "mode": "mode-a",
              "steps": 8, "cfg": 1.0, "dur": 2.0}
    a.hist_row(w, 0.3)
    a.reload_history()

    import flet as ft
    gestures = find_all(a.hist_list,
                        lambda c: isinstance(c, ft.GestureDetector)
                        and c.on_tap is not None)
    assert len(gestures) == 1, f"gestures {len(gestures)}"
    g = gestures[0]
    check("row tooltip carries the FULL prompt",
          bool(g.tooltip) and g.tooltip.startswith(LONG),
          f"tooltip={str(g.tooltip)[:60]!r}...")
    label_text = find_all(g, lambda c: isinstance(c, ft.Text))[0].value
    check("row label ellipsizes honestly (48 chars + …)",
          label_text == LONG[:48] + "…", f"label={label_text!r}")

    drag = find_all(a.hist_list, lambda c: isinstance(c, ft.Draggable))
    check("drag payload carries the FULL prompt",
          drag and drag[0]._payload["prompt"] == LONG,
          f"payload={drag[0]._payload['prompt'][:40]!r}..." if drag else None)

    # PLAY button -> from_history must restore the FULL prompt into the
    # workbench input (fake Popen: never spawn afplay)
    real_popen = app_mod.subprocess.Popen
    calls = []

    class Recorder:
        def __call__(self, cmd, **kw):
            calls.append(list(cmd))

            class P:
                def poll(self):
                    return None

                def kill(self):
                    pass

                def wait(self):
                    return 0
            return P()

    app_mod.subprocess.Popen = Recorder()
    try:
        plays = find_all(a.hist_list,
                         lambda c: isinstance(c, ft.FilledTonalButton)
                         and c.on_click is not None
                         and getattr(c.content, "value", "") == "PLAY")
        assert len(plays) == 1, f"play buttons {len(plays)}"
        plays[0].on_click(None)
    finally:
        app_mod.subprocess.Popen = real_popen
    check("PLAY restores the FULL prompt into the workbench field",
          a.prompt.value == LONG, f"field len={len(a.prompt.value)}")
    check("PLAY restored the full prompt AND played the history wav "
          "(library copy)",
          any(os.path.basename(c[-1]) == os.path.basename(w)
              for c in calls),
          f"calls={calls}")

    # timeline tap carries the FULL prompt into the chip dict
    a._tl_add(w, LONG)
    check("timeline chip dict stores the FULL prompt",
          a.lanes[0][0]["prompt"] == LONG,
          f"chip len={len(a.lanes[0][0]['prompt'])}")

    # chip label truncates for display but the chip TOOLTIP is full
    chips = find_all(a.lane_rows, lambda c: isinstance(c, ft.Container)
                     and c.tooltip == LONG)
    check("timeline chip tooltip carries the FULL prompt",
          len(chips) == 1, f"chips with full tooltip: {len(chips)}")
    chip_texts = find_all(a.lane_rows, lambda c: isinstance(c, ft.Text)
                          and str(c.value or "").startswith("1. "))
    check("chip label ellipsizes (24 chars + …)",
          chip_texts and chip_texts[0].value == ("1. " + LONG)[:24] + "…",
          f"chip label={chip_texts[0].value if chip_texts else None!r}")


def test_timeline_save_desc_full():
    print("\ntest_timeline_save_desc_full:")
    a, app_mod = build_app("db_save.db")
    w = make_wav(0.5)
    a._tl_add(w, LONG)
    # _tl_save ends with `open -R` (Finder reveal) — record, never spawn
    real_popen = app_mod.subprocess.Popen
    calls = []

    class Recorder:
        def __call__(self, cmd, **kw):
            calls.append(list(cmd))

    app_mod.subprocess.Popen = Recorder()
    try:
        a._tl_save()
    finally:
        app_mod.subprocess.Popen = real_popen
    rows = history_store.recent(a.hist, limit=5)
    check("TIMELINE desc carries the FULL first prompt",
          rows and rows[0][2] == f"TIMELINE (1): {LONG}",
          f"desc len={len(rows[0][2]) if rows else None}")


def main():
    try:
        test_db_stores_full_prompt()
        test_render_and_play_keep_full_prompt()
        test_timeline_save_desc_full()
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