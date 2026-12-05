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

t11 additions (layout persistence):
  6. round-trip: drag -> sidecar holds the values; FRESH stub App boots
     with them applied to the controls (LAYOUT_LOADED event).
  7. corrupt JSON -> defaults, no crash; next save rewrites cleanly.
  8. out-of-range values clamp on load (tl_h 5 -> 52; left_w 9999 -> 720;
     lines 99 -> 30) + window rule left_w <= 55% page.width at boot.
  9. missing keys -> per-field defaults; unknown keys ignored.
 10. double-click reset writes the defaults.
 11. VRSFX_UI_LAYOUT env override redirects read AND write.
 12. unwritable sidecar path -> swallowed (toast), app keeps running.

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

import json  # noqa: E402  (t11: layout sidecar round-trip)

import config  # noqa: E402
config.CACHE_DIR = os.path.join(SANDBOX, ".cache")
config.DB_PATH = os.path.join(SANDBOX, ".data", "history.db")
config.PROJECTS_DIR = os.path.join(SANDBOX, ".projects")
# t11: layout sidecar lives in the sandbox too — tests NEVER write the
# real repo .data (and the env override redirects it regardless).
LAYOUT_PATH = os.path.join(SANDBOX, ".data", "ui_layout.json")
os.environ["VRSFX_UI_LAYOUT"] = LAYOUT_PATH
os.environ["VRSFX_RESIZE_LOG"] = os.path.join(SANDBOX, "resize_events.log")
config.UI_LAYOUT_PATH = LAYOUT_PATH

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


def layout_state(path=LAYOUT_PATH):
    """Read the layout sidecar -> dict ({} when missing)."""
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return json.load(f)


def reset_layout_env():
    """Remove the sidecar + event log so each t11 test starts clean."""
    for p in (LAYOUT_PATH,
              os.path.join(SANDBOX, "resize_events.log")):
        try:
            os.remove(p)
        except OSError:
            pass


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
    reset_layout_env()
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
    reset_layout_env()
    a, m = build_app()
    prompt = a.prompt
    handle = a.prompt_resize_handle

    # boot state: min2/max6 until the first drag (t11: with no sidecar
    # the prompt boots at its historical min2/max6; _layout_load's
    # default is max_lines=6 and min stays PROMPT_MIN_LINES=2)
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
    reset_layout_env()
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
    reset_layout_env()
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


# ----------------------------------------------------------------------
# t11: layout persistence (.data/ui_layout.json sidecar)
# ----------------------------------------------------------------------
def test_round_trip():
    print("\ntest_round_trip (save at pan_end -> fresh boot restores):")
    reset_layout_env()
    a, m = build_app()
    # drag all three handles; each gesture ends with pan_end -> ONE save
    pan(a.timeline_resize_handle, 400.0, 200.0, 400.0, 60.0)   # 150->290
    pan(a.prompt_resize_handle, 100.0, 100.0, 100.0, 244.0)    # 6->12 lines
    pan(a.width_splitter, 366.0, 300.0, 500.0, 300.0)          # 366->500
    st = layout_state()
    assert st == {"timeline_h": 290.0, "prompt_lines": 12,
                  "left_w": 500.0}, f"sidecar: {st}"
    # one write per gesture, not per pan_update tick
    ev = read_events()
    saves = [e for e in ev if e.get("kind") == "LAYOUT_SAVED"]
    assert len(saves) == 3, f"expected 3 saves (one per gesture): {saves}"
    assert saves[-1]["left_w"] == 500.0 and saves[-1]["timeline_h"] == 290.0

    # FRESH stub App boots with them applied to the controls
    reset_layout_env_keep_file()
    b, m2 = build_app()
    assert b.timeline_card.height == 290.0, b.timeline_card.height
    assert b.prompt.min_lines == 12 and b.prompt.max_lines == 12, \
        (b.prompt.min_lines, b.prompt.max_lines)
    assert b.left.width == 500, b.left.width
    assert b.left.expand is None
    ev2 = read_events()
    loaded = [e for e in ev2 if e.get("kind") == "LAYOUT_LOADED"]
    assert loaded and loaded[-1]["timeline_h"] == 290.0 \
        and loaded[-1]["prompt_lines"] == 12 and loaded[-1]["left_w"] == 500
    print("  drag -> sidecar {290, 12, 500}; fresh boot restores all 3  ✓")
    print("  LAYOUT_SAVED x3 (one per gesture) + LAYOUT_LOADED on boot  ✓")


def reset_layout_env_keep_file():
    """Clear only the event log — the sidecar must survive."""
    try:
        os.remove(os.path.join(SANDBOX, "resize_events.log"))
    except OSError:
        pass


def read_events():
    """Parse the sandbox $VRSFX_RESIZE_LOG -> list of dicts."""
    path = os.path.join(SANDBOX, "resize_events.log")
    out = []
    if not os.path.isfile(path):
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def test_corrupt_json():
    print("\ntest_corrupt_json (defaults, no crash; next save rewrites):")
    reset_layout_env()
    with open(LAYOUT_PATH, "w") as f:
        f.write("{not valid json !!!")
    a, m = build_app()          # must NOT raise
    assert a.timeline_card.height == 150.0
    assert a.prompt.max_lines == 6 and a.prompt.min_lines == 2
    assert a.left.width == 366          # 2/7 default of 1280
    # next save rewrites the corrupt file cleanly
    pan(a.width_splitter, 366.0, 300.0, 400.0, 300.0)
    st = layout_state()
    assert st.get("left_w") == 400.0 and st.get("timeline_h") == 150.0, st
    print("  corrupt sidecar -> defaults; save rewrites cleanly  ✓")


def test_out_of_range_clamp():
    print("\ntest_out_of_range_clamp (values clamp on load):")
    reset_layout_env()
    with open(LAYOUT_PATH, "w") as f:
        json.dump({"timeline_h": 5, "prompt_lines": 99, "left_w": 9999}, f)
    a, m = build_app()
    assert a.timeline_card.height == 52.0, a.timeline_card.height
    assert a.prompt.min_lines == 30 and a.prompt.max_lines == 30
    assert a.left.width == 704, a.left.width   # min(720, 55% of 1280)
    print("  tl_h 5 -> 52, lines 99 -> 30, left_w 9999 -> 704 (window "
          "rule 55% of 1280)  ✓")
    # window rule at boot: left_w > 55% of page.width clamps further
    reset_layout_env()
    with open(LAYOUT_PATH, "w") as f:
        json.dump({"timeline_h": 300.0, "prompt_lines": 5,
                   "left_w": 900.0}, f)
    b, _ = build_app(width=1200.0)     # cap = 660
    assert b.left.width == 660, b.left.width
    assert b.left.width <= b.page.width * 0.55 + 0.001
    print("  window rule: left_w 900 @ page 1200 -> 660 (<=55%)  ✓")


def test_missing_keys():
    print("\ntest_missing_keys (per-field defaults, forward compatible):")
    reset_layout_env()
    with open(LAYOUT_PATH, "w") as f:
        json.dump({"timeline_h": 200.0, "unknown_future_key": [1, 2, 3]}, f)
    a, m = build_app()
    assert a.timeline_card.height == 200.0          # stored
    assert a.prompt.min_lines == 2 and a.prompt.max_lines == 6, \
        (a.prompt.min_lines, a.prompt.max_lines)    # field defaults
    assert a.left.width == 366                       # 2/7 boot default
    print("  partial file: timeline stored, lines/left default, extra key "
          "ignored  ✓")
    # totally empty JSON object -> all per-field defaults
    reset_layout_env()
    with open(LAYOUT_PATH, "w") as f:
        json.dump({}, f)
    b, _ = build_app()
    assert b.timeline_card.height == 150.0 and b.prompt.max_lines == 6 \
        and b.left.width == 366
    print("  empty object -> all defaults  ✓")


def test_double_click_reset_writes():
    print("\ntest_double_click_reset (reset writes defaults):")
    reset_layout_env()
    a, m = build_app()
    pan(a.timeline_resize_handle, 400.0, 200.0, 400.0, 60.0)   # 150->290
    assert layout_state().get("timeline_h") == 290.0
    a.timeline_resize_handle._gd.on_double_tap(None)           # reset 150
    st = layout_state()
    assert a.timeline_card.height == 150.0
    assert st["timeline_h"] == 150.0, st
    print("  drag to 290 -> reset -> sidecar holds timeline_h=150  ✓")


def test_env_override():
    print("\ntest_env_override (VRSFX_UI_LAYOUT redirects the path):")
    reset_layout_env()
    alt = os.path.join(SANDBOX, ".data", "ui_layout_alt.json")
    os.environ["VRSFX_UI_LAYOUT"] = alt
    try:
        with open(alt, "w") as f:
            json.dump({"timeline_h": 260.0, "prompt_lines": 7,
                       "left_w": 420.0}, f)
        a, m = build_app()
        assert a.timeline_card.height == 260.0, a.timeline_card.height
        assert a.prompt.max_lines == 7 and a.left.width == 420
        assert not os.path.exists(LAYOUT_PATH), \
            "default path must NOT be touched while the env is set"
        # a save at pan_end writes the REDIRECTED path
        pan(a.width_splitter, 420.0, 300.0, 480.0, 300.0)
        assert os.path.isfile(alt) and not os.path.exists(LAYOUT_PATH)
        assert layout_state(alt)["left_w"] == 480.0
    finally:
        os.environ["VRSFX_UI_LAYOUT"] = LAYOUT_PATH
        try:
            os.remove(alt)
        except OSError:
            pass
    print("  env override redirects read AND write; default path untouched  ✓")


def test_save_error_swallowed():
    print("\ntest_save_error_swallowed (write failure never crashes):")
    reset_layout_env()
    a, m = build_app()
    # point the sidecar at an un-writable path (a FILE as the dir)
    bad = os.path.join(SANDBOX, "notadir")
    with open(bad, "w") as f:
        f.write("x")
    os.environ["VRSFX_UI_LAYOUT"] = os.path.join(bad, "ui_layout.json")
    try:
        pan(a.timeline_resize_handle, 400.0, 200.0, 400.0, 60.0)
        # no exception: height changed, app survived, toast recorded
        assert a.timeline_card.height == 290.0
        assert any("layout" in t for t in a._tl_toasts), a._tl_toasts
    finally:
        os.environ["VRSFX_UI_LAYOUT"] = LAYOUT_PATH
    print("  unwritable path -> swallowed, toast, app keeps running  ✓")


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
    # t11: layout persistence (.data/ui_layout.json sidecar)
    check("round_trip", test_round_trip)
    check("corrupt_json", test_corrupt_json)
    check("out_of_range_clamp", test_out_of_range_clamp)
    check("missing_keys", test_missing_keys)
    check("double_click_reset_writes", test_double_click_reset_writes)
    check("env_override", test_env_override)
    check("save_error_swallowed", test_save_error_swallowed)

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