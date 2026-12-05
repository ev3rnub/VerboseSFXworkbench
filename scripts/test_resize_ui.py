#!/usr/bin/env python3
"""t9 UI test: three drag-resize handles — timeline card height, prompt
box height, INPUT panel width.

Stub-page harness (test_kokoro_ui / test_timeline_ui pattern): real App
class, StubPage with inline run_thread, StubEngine, sandboxed config
paths. Synthetic pan events are simple objects carrying global_position
(x/y) — the same attribute shape flet's DragStartEvent/DragUpdateEvent
expose on FLET_APP_WEB (probe-verified 2026-12-04).

Acceptance list from the t9 task body:

  1. timeline handle: synthetic pan (start 150, dy=-100) -> height 250;
     dy beyond max clamps; dy beyond min clamps at 52; double-tap
     resets to 150.
  2. prompt handle: dy=+48 at scale 1 -> max_lines grows by 2 (48/24);
     min_lines follows; clamps [2,30]; sign check (drag DOWN grows).
  3. width splitter: dx=+100 -> left width +100; clamps [280,720];
     boot width = clamp(2/7 of page width); apply_scale re-clamps when
     the window shrinks below left_w/0.55.
  4. handlers survive exceptions (update() raising must not propagate).
  5. scripts/test_ui_regressions.py passes UNCHANGED (run in battery).

Run: .venv/bin/python scripts/test_resize_ui.py
"""
import os
import shutil
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

# --- sandbox: keep the real repo's .cache/.data/.projects untouched ---
SANDBOX = tempfile.mkdtemp(prefix="vrsfx_t9_test_")
for sub in (".cache", ".data", ".projects"):
    os.makedirs(os.path.join(SANDBOX, sub), exist_ok=True)

import config  # noqa: E402
config.CACHE_DIR = os.path.join(SANDBOX, ".cache")
config.DB_PATH = os.path.join(SANDBOX, ".data", "history.db")
config.PROJECTS_DIR = os.path.join(SANDBOX, ".projects")

import app as app_mod  # noqa: E402


# ----------------------------------------------------------------------
# stub page / engine (test_kokoro_ui pattern — inline run_thread)
# ----------------------------------------------------------------------
class StubPage:
    def __init__(self, width=1280.0, height=800.0):
        self.controls = []
        self.width = width
        self.height = height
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


def build_app(width=1280.0, height=800.0):
    app_mod.engine_client.EngineClient = StubEngine
    page = StubPage(width=width, height=height)
    a = app_mod.App(page)
    return a, app_mod


# ----------------------------------------------------------------------
# synthetic pan events — the attribute shape flet delivers on web
# ----------------------------------------------------------------------
class Pt:
    def __init__(self, x, y):
        self.x = x
        self.y = y


class PanEvent:
    """Stand-in for flet DragStart/DragUpdate events: global_position
    is the EXACT CSS-px pointer position (probe-verified)."""

    def __init__(self, x, y):
        self.global_position = Pt(x, y)


def pan(handle, x0, y0, x1, y1):
    """Full gesture on a handle strip: pan_start at (x0,y0) then
    pan_update to (x1,y1). Fires the real wired handlers."""
    gd = handle._gd
    gd.on_pan_start(PanEvent(x0, y0))
    gd.on_pan_update(PanEvent(x1, y1))
    gd.on_pan_end(PanEvent(x1, y1))


# ----------------------------------------------------------------------
# 1. timeline card height handle
# ----------------------------------------------------------------------
def test_timeline_handle():
    print("test_timeline_handle:")
    a, m = build_app()
    card = a.timeline_card
    handle = a.timeline_resize_handle

    # boot state: fixed 150, handle is the card's FIRST Column child
    # (inside the card so the clamp includes it)
    assert card.height == m.TL_DEFAULT_H == 150, card.height
    assert card.content.controls[0] is handle
    # handle geometry: 8px tall strip, RESIZE_DOWN cursor, tooltip
    inner = handle._inner
    assert inner.height == m.HANDLE_H == 8, inner.height
    gd = handle._gd
    assert gd.mouse_cursor == ft_mouse_cursor("RESIZE_DOWN")
    assert gd.on_double_tap is not None
    assert "double-click to reset" in (gd.tooltip or "")

    # pull UP 100px (dy = -100): 150 -> 250 (probe semantics)
    pan(handle, 400.0, 200.0, 400.0, 100.0)
    assert card.height == 250.0, f"after dy=-100: {card.height}"
    print("  dy=-100 (pull up) -> 250  ✓")

    # pull DOWN past the floor: clamps at TL_MIN_H=52
    pan(handle, 400.0, 200.0, 400.0, 900.0)   # dy=+700 from start 250
    assert card.height == m.TL_MIN_H == 52.0, f"min clamp: {card.height}"
    print("  dy beyond min -> clamps at 52  ✓")

    # pull UP past the ceiling: clamps at max(240, page.height-300)=500
    pan(handle, 400.0, 200.0, 400.0, 100.0)   # from start 52, dy=-100
    assert card.height == 152.0, f"mid drag: {card.height}"
    pan(handle, 400.0, 1000.0, 400.0, 0.0)    # huge dy=-1000
    assert card.height == 500.0, f"max clamp: {card.height}"
    print("  dy beyond max -> clamps at page.height-300 (500)  ✓")

    # double-tap resets to 150
    handle._gd.on_double_tap(None)
    assert card.height == 150.0, f"reset: {card.height}"
    print("  double-tap -> reset 150  ✓")

    # lane_rows (expand, scroll) still the card's last child — at
    # MIN_H the lane column scrolls inside, never overflows the card
    assert card.content.controls[-1] is a.lane_rows
    assert a.lane_rows.expand is True and a.lane_rows.scroll is not None


def ft_mouse_cursor(name):
    import flet as ft
    return getattr(ft.MouseCursor, name)


# ----------------------------------------------------------------------
# 2. prompt box height handle
# ----------------------------------------------------------------------
def test_prompt_handle():
    print("\ntest_prompt_handle:")
    a, m = build_app()
    prompt = a.prompt
    handle = a.prompt_resize_handle

    # boot state untouched: min2/max6 until the first drag
    assert prompt.min_lines == 2 and prompt.max_lines == 6

    # the handle sits directly BELOW the prompt in the left Column,
    # above the GENERATE/STOP button row
    col = a.left.content
    i_prompt = col.controls.index(prompt)
    assert col.controls[i_prompt + 1] is handle
    # 8px strip, RESIZE_DOWN cursor, tooltip mentions the 2-30 range
    assert handle._inner.height == m.HANDLE_H
    assert handle._gd.mouse_cursor == ft_mouse_cursor("RESIZE_DOWN")
    assert "2-30 lines" in (handle._gd.tooltip or "")

    # dy=+48 at scale 1 -> 48/24 = +2 lines, drag DOWN grows
    a._scale = 1.0
    pan(handle, 100.0, 100.0, 100.0, 148.0)
    assert prompt.max_lines == 8, f"max_lines {prompt.max_lines}"
    assert prompt.min_lines == 8, f"min_lines {prompt.min_lines}"
    print("  dy=+48 (drag down) -> 6+2=8 lines, min follows  ✓")

    # sign check: drag UP shrinks (from 8, dy=-48 -> 6)
    pan(handle, 100.0, 100.0, 100.0, 52.0)
    assert prompt.max_lines == 6, f"shrink: {prompt.max_lines}"
    print("  dy=-48 (drag up) -> back to 6  ✓")

    # floor clamp: dragging up hard cannot go below 2
    pan(handle, 100.0, 500.0, 100.0, 0.0)     # dy=-500
    assert prompt.min_lines == 2 and prompt.max_lines == 2, \
        f"floor: {prompt.min_lines}/{prompt.max_lines}"
    print("  drag up hard -> clamps at 2  ✓")

    # ceiling clamp: dragging down hard cannot exceed 30
    pan(handle, 100.0, 0.0, 100.0, 5000.0)    # dy=+5000
    assert prompt.min_lines == 30 and prompt.max_lines == 30, \
        f"ceiling: {prompt.min_lines}/{prompt.max_lines}"
    print("  drag down hard -> clamps at 30  ✓")

    # scale-awareness: at scale 2 one line is 48px, so dy=+96 = +2 lines
    a._scale = 2.0
    prompt.min_lines = prompt.max_lines = 6
    pan(handle, 100.0, 100.0, 100.0, 196.0)   # dy=+96 at scale 2
    assert prompt.max_lines == 8, f"scale 2: {prompt.max_lines}"
    print("  scale 2: dy=+96 -> +2 lines (24px*scale per line)  ✓")


# ----------------------------------------------------------------------
# 3. INPUT panel width splitter
# ----------------------------------------------------------------------
def test_width_splitter():
    print("\ntest_width_splitter:")
    a, m = build_app()
    left = a.left
    handle = a.width_splitter

    # boot width = clamp(2/7 of page width) — identical to the old
    # expand=2 proportion at 1280px (365.7 -> 366), left no longer expands
    assert left.expand is None
    assert left.width == 366, f"boot width {left.width}"
    # a different boot page width scales the 2/7 proportion
    a2, _ = build_app(width=1400.0)
    assert a2.left.width == round(1400 * 2 / 7), a2.left.width
    # tiny/huge page widths clamp to [280, 720]
    a3, _ = build_app(width=800.0)
    assert a3.left.width == m.LEFT_MIN_W, a3.left.width   # 228 -> 280
    a4, _ = build_app(width=3000.0)
    assert a4.left.width == m.LEFT_MAX_W, a4.left.width   # 857 -> 720
    print("  boot width = clamp(2/7 of page width) at 3 page sizes  ✓")

    # splitter sits between left and mid in the band Row; mid/right keep
    # expand and absorb the remainder
    band = a.band
    assert band.controls[0] is left
    assert band.controls[1] is handle
    assert band.controls[2] is a.mid and a.mid.expand == 3
    assert band.controls[3] is a.right and a.right.expand == 2
    # vertical strip: 6px wide, RESIZE_LEFT_RIGHT cursor, tooltip
    assert handle._inner.width == m.HANDLE_W
    assert handle._gd.mouse_cursor == ft_mouse_cursor("RESIZE_LEFT_RIGHT")
    assert "INPUT panel" in (handle._gd.tooltip or "")
    print("  band order left|splitter|mid|right, mid/right expand  ✓")

    # dx=+100 -> left width +100
    pan(handle, 366.0, 300.0, 466.0, 300.0)
    assert left.width == 466.0, f"after dx=+100: {left.width}"
    print("  dx=+100 -> width +100  ✓")

    # clamp low: drag far left
    pan(handle, 466.0, 300.0, 0.0, 300.0)     # dx=-466
    assert left.width == m.LEFT_MIN_W == 280.0, f"low clamp: {left.width}"
    # clamp high: drag far right
    pan(handle, 280.0, 300.0, 2000.0, 300.0)  # dx=+1720
    assert left.width == m.LEFT_MAX_W == 720.0, f"high clamp: {left.width}"
    print("  clamps [280, 720]  ✓")

    # apply_scale re-clamps when the window shrinks below left_w/0.55:
    # left=720 needs page.width >= 720/0.55 = 1309.1; shrink to 1200
    # -> cap = 660 -> left clamps to 660
    left.width = 720.0
    a.page.width = 1200.0
    a.page.height = 750.0        # force a scale change so apply_scale runs
    a.apply_scale()
    assert left.width == 660.0, f"re-clamped: {left.width}"
    assert left.width <= a.page.width * m.LEFT_MAX_RATIO + 0.001
    print("  apply_scale re-clamps left to <=55% of page width  ✓")

    # a page WIDER than the cap leaves the boot width untouched
    a.page.width = 1600.0
    a.page.height = 900.0
    a.apply_scale()
    assert left.width == 660.0, f"untouched: {left.width}"
    print("  wide page: width preserved  ✓")


# ----------------------------------------------------------------------
# 4. handlers survive exceptions (update() raising must not propagate)
# ----------------------------------------------------------------------
def test_exception_safety():
    print("\ntest_exception_safety:")
    a, m = build_app()

    class Boom:
        def update(self):
            raise RuntimeError("detached control")

    # timeline: card.update() raises mid-pan
    a.timeline_card.update = Boom().update
    pan(a.timeline_resize_handle, 400.0, 200.0, 400.0, 100.0)
    # the height still changed (property set before update); no raise
    assert a.timeline_card.height == 250.0

    # prompt: update() raises mid-pan
    a.prompt.update = Boom().update
    pan(a.prompt_resize_handle, 100.0, 100.0, 100.0, 148.0)
    assert a.prompt.max_lines == 8

    # width splitter: update() raises mid-pan
    a.left.update = Boom().update
    pan(a.width_splitter, 366.0, 300.0, 466.0, 300.0)
    assert a.left.width == 466.0

    # double-tap reset with a raising update too
    a.timeline_card.update = Boom().update
    a.timeline_resize_handle._gd.on_double_tap(None)
    assert a.timeline_card.height == 150.0
    print("  update() RuntimeError swallowed by all three handlers  ✓")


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

    check("timeline_handle", test_timeline_handle)
    check("prompt_handle", test_prompt_handle)
    check("width_splitter", test_width_splitter)
    check("exception_safety", test_exception_safety)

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