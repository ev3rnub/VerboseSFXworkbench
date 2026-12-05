#!/usr/bin/env python3
"""t7 UI test: multilane timeline UI — lane rows, per-lane DragTargets,
+LANE / lane-x controls, apply_scale on the new controls.

Stub-page harness (test_kokoro_ui / test_multilane_combine pattern):
real App class, StubPage with inline run_thread, StubEngine, sandboxed
config paths. Acceptance list from the t7 task body:

  1. boot: 1 lane rendered, lane header text correct.
  2. +LANE -> 2 lanes; chips dropped on lane 2 land in lanes[1]
     (simulate _tl_on_drop with a fake event carrying src._payload).
  3. click-to-add (history tap path) -> lanes[0].
  4. lane remove -> lanes shrink; last lane cannot be removed (it is
     cleared instead, with a toast).
  5. SAVE with 2 populated lanes -> combined wav written, history
     params lanes==2 (temp DB + real wavs).
  6. scripts/test_ui_regressions.py still passes UNCHANGED (it scans
     app.py source) — run separately in the battery.
  7. apply_scale: after a scale change, new lane buttons/headers carry
     scaled sizes.

Run: .venv/bin/python scripts/test_timeline_ui.py
"""
import json
import os
import shutil
import sys
import tempfile

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

# --- sandbox: keep the real repo's .cache/.data/.projects untouched ---
SANDBOX = tempfile.mkdtemp(prefix="vrsfx_t7_test_")
for sub in (".cache", ".data", ".projects"):
    os.makedirs(os.path.join(SANDBOX, sub), exist_ok=True)

import config  # noqa: E402
config.CACHE_DIR = os.path.join(SANDBOX, ".cache")
config.DB_PATH = os.path.join(SANDBOX, ".data", "history.db")
config.PROJECTS_DIR = os.path.join(SANDBOX, ".projects")

import audio_utils as au  # noqa: E402
import history_store  # noqa: E402

SR = 44100

_WAV_SEQ = [0]


def _unique_wav_path(prefix):
    _WAV_SEQ[0] += 1
    return os.path.join(SANDBOX, f"{prefix}_{_WAV_SEQ[0]}.wav")


def make_wav_mono(sr=24000, seconds=1.0, freq=220.0, amp=0.4):
    n = int(sr * seconds)
    t = np.linspace(0.0, seconds, n, endpoint=False)
    x = amp * np.sin(2 * np.pi * freq * t)
    path = _unique_wav_path("mono")
    au.save_wav(path, x, sr)
    return path


def make_wav_stereo(sr=44100, seconds=2.0, amp=0.4):
    n = int(sr * seconds)
    t = np.linspace(0.0, seconds, n, endpoint=False)
    xl = amp * np.sin(2 * np.pi * 440.0 * t)
    xr = amp * np.sin(2 * np.pi * 441.0 * t)
    path = _unique_wav_path("stereo")
    au.save_wav(path, np.stack([xl, xr], axis=1), sr)
    return path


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


# ----------------------------------------------------------------------
# control-tree walk helpers (real flet controls; no stub controls here)
# ----------------------------------------------------------------------
def find_all(root, pred, out=None):
    """Depth-first walk of a flet control tree collecting every node
    matching pred."""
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


def texts_of(root):
    """Every ft.Text value under root (the node itself included)."""
    import flet as ft
    return [t.value for t in find_all(root, lambda c: isinstance(c, ft.Text))]


def find_drag_targets(root):
    import flet as ft
    return find_all(root, lambda c: isinstance(c, ft.DragTarget))


def lane_header_text(a, i):
    """The 'LANE n · …' Text control of lane row i."""
    import flet as ft
    rows = a.lane_rows.controls
    hdr_texts = texts_of(rows[i])
    return next(t for t in hdr_texts if str(t).startswith("LANE "))


class FakeDropEvent:
    """Stand-in for the flet DragTarget on_accept event: .src carries
    the Draggable, whose _payload rides on the control object."""

    def __init__(self, payload):
        class Src:
            pass
        self.src = Src()
        self.src._payload = payload


# ----------------------------------------------------------------------
# tests
# ----------------------------------------------------------------------
def test_boot(a, app_mod):
    """1. boot: 1 lane rendered, lane header text correct."""
    print("test_boot:")
    assert len(a.lanes) == 1, f"boot lanes {a.lanes}"
    assert len(a.lane_rows.controls) == 1, \
        f"lane rows {len(a.lane_rows.controls)}"
    hdr = lane_header_text(a, 0)
    assert hdr == "LANE 1 · 0 clips · 0.0s", f"header {hdr!r}"
    # empty lane shows the visible placeholder card (t7 spec wording)
    row_texts = texts_of(a.lane_rows.controls[0])
    assert any("Drop clips here" in t and "lands in lane 1" in t
               for t in row_texts), f"placeholder missing: {row_texts}"
    # total label reflects lanes
    assert a.tl_total_lbl.value == "1 lane · 0 clips · 0.0s", \
        f"total label {a.tl_total_lbl.value!r}"
    # +LANE button exists in the header row and is wired to _lane_add
    import flet as ft
    add_btns = find_all(a.timeline_card,
                        lambda c: isinstance(c, ft.FilledTonalButton)
                        and c.content is not None
                        and isinstance(c.content, ft.Text)
                        and c.content.value == "+ LANE")
    assert len(add_btns) == 1, f"+LANE buttons {len(add_btns)}"
    assert add_btns[0].on_click is not None, "+LANE not wired"
    # the button's on_click lambda closes over _lane_add — fire it
    before = len(a.lanes)
    add_btns[0].on_click(None)
    assert len(a.lanes) == before + 1, "+LANE click did not add a lane"
    # undo for the next test
    a._lane_remove(1)
    assert len(a.lanes) == 1
    print("  boot: 1 lane, header 'LANE 1 · 0 clips · 0.0s', "
          "placeholder, +LANE wired  ✓")


def test_add_lane_and_drop(a, app_mod):
    """2. +LANE -> 2 lanes; chips dropped on lane 2 land in lanes[1]."""
    print("\ntest_add_lane_and_drop:")
    import flet as ft
    w1 = make_wav_mono(sr=44100, seconds=0.5, amp=0.3)
    w2 = make_wav_stereo(sr=44100, seconds=1.0, amp=0.3)

    idx = a._lane_add()
    assert idx == 1 and len(a.lanes) == 2
    assert len(a.lane_rows.controls) == 2, "2 lane rows not rendered"
    assert lane_header_text(a, 0) == "LANE 1 · 0 clips · 0.0s"
    assert lane_header_text(a, 1) == "LANE 2 · 0 clips · 0.0s"
    print("  +LANE -> 2 lanes rendered  ✓")

    # per-lane DragTargets: one per lane row, group "sfx-clip"
    targets = find_drag_targets(a.lane_rows)
    assert len(targets) == 2, f"drag targets {len(targets)}"
    assert all(t.group == "sfx-clip" for t in targets), \
        f"groups {[t.group for t in targets]}"
    print("  per-lane DragTargets (group sfx-clip)  ✓")

    # simulate a drop ON LANE 2 via its own on_accept closure:
    # fake event carrying src._payload (the payload-on-control pattern)
    t2 = targets[1]
    ev = FakeDropEvent({"path": w2, "prompt": "dropped on lane 2"})
    t2.on_accept(ev)
    assert len(a.lanes[1]) == 1, f"lane 2 chips {a.lanes[1]}"
    assert a.lanes[1][0]["path"] == w2
    assert len(a.lanes[0]) == 0, "drop must not leak into lane 1"
    assert lane_header_text(a, 1) == "LANE 2 · 1 clip · 1.0s", \
        f"lane 2 header {lane_header_text(a, 1)!r}"
    print("  drop on lane 2 lands in lanes[1], header updates  ✓")

    # a drop on LANE 1's target lands in lanes[0]
    targets[0].on_accept(FakeDropEvent({"path": w1, "prompt": "lane one"}))
    assert len(a.lanes[0]) == 1 and a.lanes[0][0]["path"] == w1
    assert len(a.lanes[1]) == 1, "lane 2 untouched"
    assert lane_header_text(a, 0) == "LANE 1 · 1 clip · 0.5s"
    print("  drop on lane 1 lands in lanes[0]  ✓")

    # chip < > / x act on THEIR OWN lane. Chip icons live in the lane's
    # chip strip = the DragTarget's content Row (row.controls[1].content),
    # NOT the lane header (which has its own CLOSE "x" for lane removal).
    # Lane 2 already holds the w2 drop from above, so it has 3 chips here
    # (w2 + two-a + two-b) — assert against the live count, not a guess.
    wa = make_wav_mono(sr=44100, seconds=0.6, amp=0.3)
    wb = make_wav_stereo(sr=44100, seconds=0.8, amp=0.3)
    a._tl_add(wa, "two-a", lane=1)
    a._tl_add(wb, "two-b", lane=1)
    before0 = [it["prompt"] for it in a.lanes[0]]
    n_lane2 = len(a.lanes[1])
    row2 = a.lane_rows.controls[1]
    chip_strip = row2.controls[1].content      # DragTarget -> chip Row
    chev_right = [b for b in find_all(chip_strip,
                                      lambda c: isinstance(c, ft.IconButton)
                                      and c.icon == ft.Icons.CHEVRON_RIGHT)]
    assert len(chev_right) == n_lane2, \
        f"chip chevrons {len(chev_right)} != chips {n_lane2}"
    before1 = [it["prompt"] for it in a.lanes[1]]
    chev_right[0].on_click(None)          # move chip 0 right in lane 2
    after1 = [it["prompt"] for it in a.lanes[1]]
    # _tl_move(0, +1) swaps positions 0<->1; the rest stay put
    assert after1 == [before1[1], before1[0]] + before1[2:], \
        f"lane 2 after move {after1} (was {before1})"
    assert [it["prompt"] for it in a.lanes[0]] == before0, \
        "lane 1 must be untouched by a lane-2 chip move"
    # chip x removes from its own lane only
    chip_strip = row2.controls[1].content      # re-read after re-render
    chip_close = [b for b in find_all(chip_strip,
                                      lambda c: isinstance(c, ft.IconButton)
                                      and c.icon == ft.Icons.CLOSE)]
    assert len(chip_close) == len(after1)
    chip_close[0].on_click(None)
    # chip x pops index 0 of the CURRENT (post-swap) lane 2 order
    assert [it["prompt"] for it in a.lanes[1]] == after1[1:], \
        f"lane 2 after chip x {[it['prompt'] for it in a.lanes[1]]}"
    assert [it["prompt"] for it in a.lanes[0]] == before0
    print("  chip < > and x are lane-scoped (lane 2 ops, lane 1 intact)  ✓")

    # the generic handler still defaults to lane 0 (pre-t7 callers)
    n0 = len(a.lanes[0])
    a._tl_on_drop(FakeDropEvent({"path": w1, "prompt": "default lane"}))
    assert len(a.lanes[0]) == n0 + 1 and len(a.lanes[1]) == len(after1) - 1
    print("  _tl_on_drop(e) default lane=0  ✓")


def test_click_to_add(a, app_mod):
    """3. click-to-add (history tap path) -> lanes[0]."""
    print("\ntest_click_to_add:")
    a2, _ = build_app()
    a2._lane_add()                      # 2 lanes so leakage is visible
    w = make_wav_mono(sr=44100, seconds=0.7, amp=0.3)

    # the history row label is a GestureDetector whose on_tap calls
    # _tl_add(path, prompt) with NO lane arg -> default lane 1 (index 0)
    import flet as ft
    a2._hist_rows = [(1, "2026-12-04", "click me", None, w, 0.1, 1, None)]
    a2.render_history()
    taps = find_all(a2.hist_list,
                    lambda c: isinstance(c, ft.GestureDetector)
                    and c.on_tap is not None)
    assert len(taps) == 1, f"tappable labels {len(taps)}"
    taps[0].on_tap(None)
    assert len(a2.lanes[0]) == 1, f"lane 1 {a2.lanes[0]}"
    assert a2.lanes[0][0]["path"] == w
    assert len(a2.lanes[1]) == 0, "click-to-add must never touch lane 2"
    print("  history tap -> lanes[0] (lane 1), lane 2 untouched  ✓")

    # the same row is a Draggable for drag-to-any-lane, payload on control
    drag = find_all(a2.hist_list, lambda c: isinstance(c, ft.Draggable))
    assert len(drag) == 1 and drag[0].group == "sfx-clip"
    assert drag[0]._payload == {"path": w, "prompt": "click me"}
    print("  history row Draggable group sfx-clip, _payload rides  ✓")


def test_lane_remove(a, app_mod):
    """4. lane remove -> lanes shrink; last lane cannot be removed."""
    print("\ntest_lane_remove:")
    a2, _ = build_app()
    w = make_wav_mono(sr=44100, seconds=0.3, amp=0.2)
    a2._lane_add()
    a2._lane_add()
    assert len(a2.lanes) == 3
    # fill lane 2 so the removal count is observable
    a2._tl_add(w, "lane two chip", lane=1)
    # lane headers carry a small "x" (IconButton, CLOSE icon) wired to
    # _lane_remove. Chip CLOSE icons are also ft.Icons.CLOSE, so scope the
    # search to each lane HEADER row (first child of the lane Column).
    import flet as ft
    lane_xs = []
    for row in a2.lane_rows.controls:
        hdr = row.controls[0]
        lane_xs += [b for b in find_all(hdr,
                                        lambda c: isinstance(c, ft.IconButton)
                                        and c.on_click is not None
                                        and c.icon == ft.Icons.CLOSE)]
    xs = lane_xs
    assert len(xs) == 3, f"lane x buttons {len(xs)}"
    xs[1].on_click(None)               # remove lane 2 (index 1)
    assert len(a2.lanes) == 2, f"lanes {len(a2.lanes)}"
    assert any("lane removed" in t and "1 clip" in t
               for t in a2._tl_toasts[-2:]), f"toasts {a2._tl_toasts}"
    assert os.path.isfile(w), "files must survive lane removal"
    assert len(a2.lane_rows.controls) == 2, "rows re-rendered"
    print("  lane x -> lane dropped, chips gone, files stay, toast  ✓")

    # removing the ONLY lane clears it instead of dropping below 1
    a3, _ = build_app()
    a3._tl_add(w, "only chip")
    a3._lane_remove(0)
    assert len(a3.lanes) == 1 and a3.lanes[0] == []
    assert any("primary lane cleared" in t for t in a3._tl_toasts[-1:]), \
        f"clear toast {a3._tl_toasts[-1:]}"
    assert os.path.isfile(w)
    print("  last lane: cleared (not removed) + toast, files stay  ✓")


def test_save_two_lanes(a, app_mod):
    """5. SAVE with 2 populated lanes -> combined wav, params lanes==2."""
    print("\ntest_save_two_lanes:")
    a2, _ = build_app()
    voice = make_wav_mono(sr=24000, seconds=1.0, freq=220.0, amp=0.5)
    sfx = make_wav_stereo(sr=44100, seconds=2.0, amp=0.5)
    a2._tl_add(voice, "voice line")           # lane 1 via default
    a2._lane_add()
    a2._tl_add(sfx, "sfx bed", lane=1)        # lane 2
    assert a2._tl_chip_count() == 2

    a2._tl_save()

    renders = os.path.join(config.PROJECTS_DIR, "renders")
    wavs = sorted(f for f in os.listdir(renders)
                  if f.startswith("timeline_") and f.endswith(".wav"))
    assert len(wavs) == 1, f"renders: {wavs}"
    dest = os.path.join(renders, wavs[0])

    with a2._db_lock:
        rows = history_store.recent(a2.hist, limit=5)
        pr = a2.hist.execute(
            "SELECT params FROM clips ORDER BY id DESC LIMIT 1").fetchone()
    assert rows and "TIMELINE (2)" in rows[0][2], \
        f"desc {rows[0][2] if rows else None!r}"
    params = json.loads(pr[0])
    assert params.get("engine") == "timeline"
    assert params.get("lanes") == 2, f"params lanes {params.get('lanes')}"
    assert len(params.get("clips", [])) == 2
    assert abs(params.get("total_s") - 2.0) < 0.01, \
        f"total_s {params.get('total_s')}"
    chans, dur = au.read_wav_channels(dest)
    assert len(chans) == 2 and abs(dur - 2.0) < 0.01, \
        f"read-back {len(chans)} ch {dur:.2f}s"
    assert any("2 lanes" in t for t in a2._tl_toasts), \
        f"save toast {a2._tl_toasts}"
    print(f"  SAVE 2 lanes: wav {dur:.2f}s stereo, params lanes=2, "
          "desc TIMELINE (2), toast '2 lanes'  ✓")

    # PREVIEW toast accounts for lanes too (chip count + total)
    a3, _ = build_app()
    w = make_wav_mono(sr=44100, seconds=0.5, amp=0.3)
    a3._tl_add(w, "p")
    a3._lane_add()
    a3._tl_add(w, "p2", lane=1)
    import app as app_mod2
    real_popen = app_mod2.subprocess.Popen
    app_mod2.subprocess.Popen = lambda *a, **k: None
    try:
        a3._tl_preview()
    finally:
        app_mod2.subprocess.Popen = real_popen
    assert any("2 clip" in t or "2 clips" in t for t in a3._tl_toasts[-2:]), \
        f"preview toast {a3._tl_toasts}"
    print("  PREVIEW toast counts all lanes' chips  ✓")


def test_apply_scale(a, app_mod):
    """7. apply_scale: new lane controls carry scaled sizes."""
    print("\ntest_apply_scale:")
    a2, _ = build_app()
    w = make_wav_mono(sr=44100, seconds=0.4, amp=0.3)
    a2._tl_add(w, "scale me")
    a2._lane_add()
    a2._tl_add(w, "scale me too", lane=1)
    # baseline at 1280x800 -> s = 1.0
    import flet as ft
    assert abs(a2._scale - 1.0) < 0.02, f"base scale {a2._scale}"

    # widen the page -> bigger scale factor, re-render timeline
    a2.page.width = 1280.0 * 1.5
    a2.page.height = 800.0 * 1.5
    a2.apply_scale()
    s = a2._scale
    assert abs(s - 1.5) < 0.02, f"scaled factor {s}"

    # +LANE button joined apply_scale's timeline loop (width/height/content)
    btn = a2.tl_add_lane_btn
    assert abs(btn.width - 70 * s) < 0.5, f"+LANE width {btn.width}"
    assert abs(btn.height - 30 * s) < 0.5, f"+LANE height {btn.height}"
    assert abs(btn.content.size - 10 * s) < 0.01, \
        f"+LANE content size {btn.content.size}"
    print(f"  +LANE scaled at s={s}: {btn.width:.0f}x{btn.height:.0f}, "
          f"label {btn.content.size:.1f}  ✓")

    # lane headers + lane-x buttons + chips re-rendered scaled:
    # header texts carry 9*s, lane-x IconButtons 11*s icon_size / 26s
    # wide, chip widths 170*s, chip icons 13*s
    row0 = a2.lane_rows.controls[0]
    hdr = next(t for t in find_all(row0, lambda c: isinstance(c, ft.Text)
                                   and str(c.value).startswith("LANE ")))
    assert abs(hdr.size - 9 * s) < 0.01, f"header size {hdr.size}"
    xbtn = next(b for b in find_all(row0.controls[0],
                                    lambda c: isinstance(c, ft.IconButton)
                                    and c.icon == ft.Icons.CLOSE
                                    and c.on_click is not None))
    assert abs(xbtn.width - 26 * s) < 0.5, f"lane-x width {xbtn.width}"
    assert abs(xbtn.icon_size - 11 * s) < 0.01, \
        f"lane-x icon {xbtn.icon_size}"
    chip = next(c for c in find_all(row0, lambda c: isinstance(c, ft.Container)
                                    and c.width is not None
                                    and abs(c.width - 170 * s) < 0.5))
    print(f"  lane header {hdr.size:.1f}, lane-x icon {xbtn.icon_size:.1f}/"
          f"{xbtn.width:.0f}px, chip {chip.width:.0f}px @ s={s}  ✓")

    # chip icon buttons (move/remove) carry 13*s icon_size — rebuilt
    # scaled by _render_timeline on every scale change. (The lane-x CLOSE
    # is 11*s, so filter the CLOSE ones by size class.)
    chip_icons = [c for c in find_all(row0, lambda c: isinstance(c, ft.IconButton))
                  if abs(c.icon_size - 13 * s) < 0.01]
    assert chip_icons, "no chip icon buttons at 13*s"
    for ib in chip_icons:
        assert abs(ib.icon_size - 13 * s) < 0.01, \
            f"chip icon {ib.icon_size} != {13 * s}"
    print(f"  chip < > x icons {chip_icons[0].icon_size:.1f} (= 13*s)  ✓")


def main():
    fails = []

    def check(name, fn):
        try:
            fn()
        except AssertionError as e:
            print(f"  FAIL {name}: {e}")
            fails.append(name)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"  ERROR {name}: {type(e).__name__}: {e}")
            fails.append(name)

    a, app_mod = build_app()
    check("boot", lambda: test_boot(a, app_mod))
    check("add_lane_and_drop", lambda: test_add_lane_and_drop(a, app_mod))
    check("click_to_add", lambda: test_click_to_add(a, app_mod))
    check("lane_remove", lambda: test_lane_remove(a, app_mod))
    check("save_two_lanes", lambda: test_save_two_lanes(a, app_mod))
    check("apply_scale", lambda: test_apply_scale(a, app_mod))

    print()
    if fails:
        print(f"{len(fails)} TEST(S) FAILED: {fails}")
        rc = 1
    else:
        print("ALL TESTS PASS")
        rc = 0
    shutil.rmtree(SANDBOX, ignore_errors=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())