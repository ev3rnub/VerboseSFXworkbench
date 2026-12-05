#!/usr/bin/env python3
"""t9 LIVE oracle: boot the real app headless, CDP mouse-drag each of
the three resize handles, and measure the rendered result.

Proof chain per handle:
  1. timeline: drag the top-edge strip UP -> the timeline card grows
     (screenshot before/after differ; the card region repaints).
  2. prompt: drag the strip below the prompt DOWN -> the prompt field
     grows (screenshot before/after differ).
  3. splitter: drag the INPUT|WORKBENCH border RIGHT -> the INPUT
     column widens (screenshot before/after differ).

Handle y/x positions are derived from the KNOWN layout at 1280x800:
  - timeline handle: card top edge, y ~= 800 - 150 - a few px of page
    padding; the strip is 8px tall so we sweep a small y band.
  - prompt handle: left panel, below the prompt field (field is ~2
    lines tall at boot); we sweep a y band under the INPUT header.
  - splitter: x ~= left width (366 at 1280), full band height; sweep x.

A drag "works" if the after-shot differs from the before-shot AND the
server stayed alive (no crash). Pixel-exact measurement is hard on a
canvas; the screenshot diff + server-alive check is the honest verdict.

Run: .venv/bin/python scripts/ui_oracle_resize.py
"""
import base64
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib

import websocket

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = 8917
CDP_PORT = 9237
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
OUT_DIR = os.path.join(REPO, ".cache")


def http_json(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return json.loads(r.read())


def md5_of(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def _read_png(path):
    """Minimal PNG decoder -> list of rows, each a list of (r,g,b).
    8-bit RGB/RGBA only (what CDP screenshots are)."""
    data = open(path, "rb").read()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    idat = b""
    width = height = bit_depth = color_type = None
    while pos < len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        ctype = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + length]
        if ctype == b"IHDR":
            width, height, bit_depth, color_type = struct.unpack(
                ">IIBB", chunk[:10])
        elif ctype == b"IDAT":
            idat += chunk
        elif ctype == b"IEND":
            break
        pos += 12 + length
    assert bit_depth == 8 and color_type in (2, 6), (bit_depth, color_type)
    nch = 3 if color_type == 2 else 4
    raw = zlib.decompress(idat)
    stride = width * nch
    rows = []
    prev = bytearray(stride)
    p = 0
    for _y in range(height):
        f = raw[p]
        p += 1
        line = bytearray(raw[p:p + stride])
        p += stride
        if f == 1:
            for i in range(nch, stride):
                line[i] = (line[i] + line[i - nch]) & 0xFF
        elif f == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 0xFF
        elif f == 3:
            for i in range(stride):
                a = line[i - nch] if i >= nch else 0
                line[i] = (line[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif f == 4:
            for i in range(stride):
                a = line[i - nch] if i >= nch else 0
                b = prev[i]
                c = prev[i - nch] if i >= nch else 0
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (line[i] + pr) & 0xFF
        rows.append([tuple(line[i * nch:i * nch + 3])
                     for i in range(width)])
        prev = line
    return rows


def border_ys(rows, x, y0=0, y1=None):
    """y positions of BORDER-colored (#4A4538 = 74,69,56) pixels in a
    vertical scan line — the prompt field's top/bottom borders and the
    timeline card's top border are the measurable landmarks."""
    y1 = y1 if y1 is not None else len(rows)
    out = []
    for y in range(y0, min(y1, len(rows))):
        c = rows[y][x]
        if (abs(c[0] - 74) < 14 and abs(c[1] - 69) < 14
                and abs(c[2] - 56) < 14):
            out.append(y)
    return out


def prompt_field_bottom(rows):
    """The prompt field (2 lines at boot) is the first bordered box in
    the left panel: top border ~y=42, bottom border ~y=99. The field is
    the ONLY bordered box in the top region (knob rows start lower), so
    the SECOND border y in the scan is the field's bottom."""
    ys = border_ys(rows, 180, 0, 160)
    return ys[1] if len(ys) >= 2 else (ys[0] if ys else None)


def timeline_top(rows, y0=400):
    """The timeline card's top border near the bottom of the page.

    t11: y0 is a tunable scan start — the DEFAULT layout puts the card
    top at ~563, but a seeded layout can move it higher (a 320px card
    tops at ~393), so the persist check scans from y0=350."""
    ys = border_ys(rows, 640, y0, len(rows))
    return ys[0] if ys else None


def splitter_gold_x(rows, y=400):
    """The x of the gold splitter strip (HANDLE_BG #C6A43C) in a row —
    the INPUT|WORKBENCH border. None if not found.

    t11: the horizontal timeline handle strip is ALSO gold (#C6A43C) and
    spans most of the page width, so a vertical scan at y=400 can hit
    it before the real splitter. Restrict to the left 60% of the row
    (the splitter lives at <= 55% of page width by construction)."""
    x_max = int(len(rows[0]) * 0.60)
    for x in range(x_max):
        c = rows[y][x]
        if (abs(c[0] - 198) < 25 and abs(c[1] - 164) < 25
                and abs(c[2] - 60) < 25):
            return x
    return None


def _read_layout_file(path):
    """Parse a layout sidecar -> dict ({} when missing/corrupt)."""
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def boot(port, cdp_port, resize_log=None, layout_file=None):
    env = os.environ.copy()
    env["FLET_FORCE_WEB_SERVER"] = "1"
    env["FLET_SERVER_PORT"] = str(port)
    env.pop("VRSFX_BOOT_ENGINE", None)
    if resize_log:
        env["VRSFX_RESIZE_LOG"] = resize_log
    # t11: the app process has NO test sandbox — without an explicit
    # VRSFX_UI_LAYOUT every drag would write the REAL .data/ui_layout.json
    # and leak layout state between oracle boots. Default: a per-run
    # sandbox path under .cache (cleaned in main's finally).
    if layout_file:
        env["VRSFX_UI_LAYOUT"] = layout_file
    else:
        env["VRSFX_UI_LAYOUT"] = os.path.join(
            OUT_DIR, f"ui_layout_oracle_{port}.json")
    flet_proc = subprocess.Popen(
        [os.path.join(REPO, ".venv/bin/python"), "app.py"],
        cwd=REPO, env=env, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, text=True)
    up = False
    for _ in range(40):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2)
            up = True
            break
        except Exception:
            time.sleep(0.5)
    if not up:
        flet_proc.kill()
        raise RuntimeError("flet server down")
    user_data = tempfile.mkdtemp(prefix="vrsfx_resize_")
    chrome_proc = subprocess.Popen(
        [CHROME, "--headless=new", f"--remote-debugging-port={cdp_port}",
         f"--user-data-dir={user_data}", "--no-first-run",
         "--no-default-browser-check", "--window-size=1280,800",
         "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return flet_proc, chrome_proc, user_data


class CDP:
    def __init__(self, port):
        for _ in range(20):
            try:
                http_json(f"http://127.0.0.1:{port}/json/version")
                break
            except Exception:
                time.sleep(0.5)
        targets = http_json(f"http://127.0.0.1:{port}/json/list")
        page = next(t for t in targets if t["type"] == "page")
        self.ws = websocket.create_connection(
            page["webSocketDebuggerUrl"], timeout=20)
        self.mid = 0

    def call(self, method, params=None):
        self.mid += 1
        self.ws.send(json.dumps({"id": self.mid, "method": method,
                                 "params": params or {}}))
        while True:
            resp = json.loads(self.ws.recv())
            if resp.get("id") == self.mid:
                return resp

    def navigate(self, url):
        self.call("Page.enable")
        self.call("Page.navigate", {"url": url})

    def evaluate(self, expr):
        r = self.call("Runtime.evaluate",
                      {"expression": expr, "returnByValue": True})
        try:
            return r["result"]["result"]["value"]
        except Exception:
            return None

    def screenshot(self, path):
        shot = self.call("Page.captureScreenshot", {"format": "png"})
        with open(path, "wb") as f:
            f.write(base64.b64decode(shot["result"]["data"]))
        return os.path.getsize(path)

    def mouse(self, typ, x, y):
        if typ == "mousePressed":
            p = {"type": typ, "x": x, "y": y, "button": "left",
                 "buttons": 1, "clickCount": 1}
        elif typ == "mouseMoved":
            p = {"type": typ, "x": x, "y": y, "button": "none",
                 "buttons": 1}
        else:
            p = {"type": typ, "x": x, "y": y, "button": "left",
                 "buttons": 0, "clickCount": 1}
        self.call("Input.dispatchMouseEvent", p)

    def drag(self, x0, y0, x1, y1, steps=6):
        self.mouse("mousePressed", x0, y0)
        time.sleep(0.12)
        for i in range(1, steps + 1):
            t = i / steps
            self.mouse("mouseMoved", x0 + (x1 - x0) * t,
                       y0 + (y1 - y0) * t)
            time.sleep(0.06)
        self.mouse("mouseReleased", x1, y1)
        time.sleep(0.4)

    def close(self):
        try:
            self.ws.close()
        except Exception:
            pass


def _wait_mounted(cdp, port):
    cdp.navigate(f"http://127.0.0.1:{port}/")
    for _ in range(30):
        time.sleep(1)
        if cdp.evaluate("!!document.querySelector('flutter-view')"):
            return True
    time.sleep(5)
    return bool(cdp.evaluate("!!document.querySelector('flutter-view')"))


def _probe_handle(flet_proc, chrome_proc, user_data, kind, port, cdp_port):
    """One handle on a FRESH boot: boot the app, drag the handle,
    measure the rendered landmark, return (ok, detail). Each handle
    gets its own process pair so one handle's drag can never interfere
    with another's measurement."""
    try:
        cdp = CDP(cdp_port)
    except Exception as e:
        return False, f"CDP connect failed: {e}"
    try:
        if not _wait_mounted(cdp, port):
            return False, "flutter-view never mounted"
        cdp.mouse("mouseMoved", 900, 300)     # park: no tooltip overlay
        time.sleep(0.5)
        before_path = os.path.join(OUT_DIR, f"resize_{kind}_before.png")
        cdp.screenshot(before_path)
        rows_before = _read_png(before_path)

        if kind == "timeline":
            # card top border ~y=563; 8px gold handle strip y~=574..581.
            # Drag UP; verdict = top border moves UP by ~dy.
            # t11: a seeded layout can move the card (and its handle), so
            # sweep a y band around the MEASURED top border instead of a
            # fixed 574..581 guess.
            top_0 = timeline_top(rows_before)
            if top_0 is None:
                return False, "no timeline top border found"
            y_candidates = [top_0 + d for d in (14, 12, 16, 10, 18, 8, 20)]
            for y0 in y_candidates:
                cdp.mouse("mouseMoved", 900, 300)
                time.sleep(0.3)
                after = os.path.join(OUT_DIR, "resize_tl.png")
                cdp.drag(640, y0, 640, y0 - 120)
                time.sleep(0.5)
                cdp.screenshot(after)
                top_1 = timeline_top(_read_png(after))
                if top_0 is not None and top_1 is not None \
                        and top_0 - top_1 >= 60:
                    return True, (f"y0={y0}: top border {top_0}->{top_1} "
                                  f"(grew {top_0 - top_1}px)")
            return False, f"NO GROWTH (top stayed {top_0})"

        if kind == "prompt":
            # 2-line field: top border ~y=42, bottom border ~y=99 (the
            # field is the FIRST bordered box in the left panel; knob
            # rows start lower). 8px gold handle strip y~=112..119.
            # Drag DOWN; verdict = the field's bottom border moves DOWN.
            # The drag FIUSES the prompt (gold focus ring replaces the
            # gray border) and fires its tooltip (a light-gray band),
            # so: accept BOTH border colors, and park the mouse before
            # the measurement shot.
            # t11: a seeded layout can change the field height (and the
            # handle's y), so sweep a band around the MEASURED field
            # bottom instead of a fixed 104..132 guess.
            def field_box(rows):
                ys = []
                for y in range(30, 300):
                    c = rows[y][180]
                    gray = (abs(c[0] - 74) < 14 and abs(c[1] - 69) < 14
                            and abs(c[2] - 56) < 14)
                    gold = (abs(c[0] - 198) < 25 and abs(c[1] - 164) < 25
                            and abs(c[2] - 60) < 25)
                    if gray or gold:
                        ys.append(y)
                if len(ys) < 2:
                    return None
                # first border = top; the next border >30px below = bottom
                top = ys[0]
                for y in ys[1:]:
                    if y - top > 30:
                        return (top, y)
                return (top, ys[-1])

            box_0 = field_box(rows_before)
            if box_0 is None:
                return False, "no prompt field box found"
            handle_y = box_0[1] + 13     # strip sits ~13px below the field
            y_candidates = [handle_y + d for d in (0, -6, 6, -12, 12, -18, 18)]
            for y0 in y_candidates:
                cdp.mouse("mouseMoved", 900, 300)
                time.sleep(0.3)
                after = os.path.join(OUT_DIR, "resize_pr.png")
                cdp.drag(180, y0, 180, y0 + 120)
                time.sleep(0.5)
                # park the mouse so the tooltip band disappears before
                # the measurement shot
                cdp.mouse("mouseMoved", 900, 300)
                time.sleep(0.4)
                cdp.screenshot(after)
                box_1 = field_box(_read_png(after))
                if box_0 and box_1 and box_1[1] - box_0[1] >= 40:
                    return True, (f"y0={y0}: field bottom "
                                  f"{box_0[1]}->{box_1[1]} "
                                  f"(grew {box_1[1] - box_0[1]}px)")
            return False, f"NO GROWTH (field box stayed {box_0})"

        # splitter
        sp_x_0 = splitter_gold_x(rows_before)
        for x0 in (366, 364, 368, 362, 370, 360):
            cdp.mouse("mouseMoved", 900, 300)
            time.sleep(0.3)
            after = os.path.join(OUT_DIR, "resize_sp.png")
            cdp.drag(x0, 400, x0 + 120, 400)
            time.sleep(0.5)
            cdp.screenshot(after)
            sp_x_1 = splitter_gold_x(_read_png(after))
            if sp_x_0 is not None and sp_x_1 is not None \
                    and sp_x_1 - sp_x_0 >= 60:
                return True, (f"x0={x0}: splitter x {sp_x_0}->{sp_x_1} "
                              f"(grew {sp_x_1 - sp_x_0}px)")
        return False, f"NO GROWTH (splitter stayed {sp_x_0})"
    finally:
        try:
            cdp.close()
        except Exception:
            pass


def _read_resize_log(path):
    """Parse $VRSFX_RESIZE_LOG lines -> list of dicts (bad lines skipped)."""
    out = []
    if not path or not os.path.isfile(path):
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


def main():
    if not os.path.isfile(CHROME):
        print(f"FAIL: Chrome not found at {CHROME}")
        return 1
    os.makedirs(OUT_DIR, exist_ok=True)
    # t11: every oracle boot gets a SANDBOX layout path (boot() defaults
    # VRSFX_UI_LAYOUT to .cache/ui_layout_oracle_<port>.json) so drags
    # never write the real .data/ui_layout.json. Collect them for cleanup.
    oracle_layouts = []
    results = {}
    log_results = {}
    alive = http_ok = False

    # ---- t10 step 1b: fresh-boot baseline (no drags) — pre-change UI ----
    port = PORT
    cdp_port = CDP_PORT
    base_log = os.path.join(OUT_DIR, "resize_boot.log")
    if os.path.exists(base_log):
        os.remove(base_log)
    flet_proc, chrome_proc, user_data = boot(port, cdp_port, base_log)
    try:
        cdp = CDP(cdp_port)
        try:
            if not _wait_mounted(cdp, port):
                results["baseline"] = "FAIL  flutter-view never mounted"
            else:
                cdp.mouse("mouseMoved", 900, 300)
                time.sleep(0.5)
                base_path = os.path.join(OUT_DIR, "ui_oracle_resize_boot.png")
                size = cdp.screenshot(base_path)
                rows = _read_png(base_path)
                # pre-change geometry at 1280x800: timeline card 150
                # (top border ~563), prompt field 2-6 lines (bottom
                # border ~99), left panel ~2/7 (366 px, gold splitter).
                tl_top = timeline_top(rows)
                pr_bot = prompt_field_bottom(rows)
                sp_x = splitter_gold_x(rows)
                ok_size = size > 30 * 1024
                ok_tl = tl_top is not None and 520 <= tl_top <= 620
                ok_pr = pr_bot is not None and 60 <= pr_bot <= 170
                ok_sp = sp_x is not None and 320 <= sp_x <= 420
                log_lines = _read_resize_log(base_log)
                # t11: a LAYOUT_LOADED line is EXPECTED at boot now (the
                # app reads the sidecar during __init__); drag events are
                # what must NOT be there without drags.
                drag_lines = [e for e in log_lines
                              if e.get("kind") != "LAYOUT_LOADED"]
                ok_log = len(drag_lines) == 0   # no drags -> no resize events
                results["baseline"] = (
                    "PASS " if (ok_size and ok_tl and ok_pr and ok_sp
                                and ok_log) else "FAIL ") + (
                    f"boot: tl_top={tl_top} pr_bottom={pr_bot} "
                    f"splitter_x={sp_x} png={size}B resize_events="
                    f"{len(drag_lines)} layout_loaded="
                    f"{len(log_lines) - len(drag_lines)}")
                print(f"  baseline: {results['baseline']}")
        finally:
            try:
                cdp.close()
            except Exception:
                pass
    finally:
        try:
            chrome_proc.terminate()
            chrome_proc.wait(timeout=5)
        except Exception:
            chrome_proc.kill()
        flet_proc.terminate()
        try:
            flet_proc.wait(timeout=5)
        except Exception:
            flet_proc.kill()
        shutil.rmtree(user_data, ignore_errors=True)

    for i, kind in enumerate(("timeline", "prompt", "splitter")):
        port = PORT + (i + 1) * 2
        cdp_port = CDP_PORT + (i + 1) * 2
        rlog = os.path.join(OUT_DIR, f"resize_{kind}_events.log")
        if os.path.exists(rlog):
            os.remove(rlog)
        ol = os.path.join(OUT_DIR, f"ui_layout_oracle_{port}.json")
        oracle_layouts.append(ol)
        flet_proc, chrome_proc, user_data = boot(port, cdp_port, rlog)
        try:
            ok, detail = _probe_handle(flet_proc, chrome_proc, user_data,
                                       kind, port, cdp_port)
            results[kind] = ("PASS " if ok else "FAIL ") + detail
            print(f"  {kind}: {results[kind]}")
            # t10: app-side event log must record the resize state change
            evs = _read_resize_log(rlog)
            want = {"timeline": ("timeline_height", "height"),
                    "prompt": ("prompt_lines", "lines"),
                    "splitter": ("left_width", "width")}[kind]
            ev_ok = any(e.get("kind") == want[0]
                        and isinstance(e.get(want[1]), (int, float))
                        for e in evs)
            log_results[kind] = ("PASS " if ev_ok else "FAIL ") + (
                f"{len(evs)} event(s): "
                + "; ".join(f"{e.get('kind')}={e.get(want[1])}"
                            for e in evs[-3:]))
            print(f"  {kind} log: {log_results[kind]}")
            alive = flet_proc.poll() is None
            try:
                urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/", timeout=3)
                http_ok = True
            except Exception:
                http_ok = False
        finally:
            try:
                chrome_proc.terminate()
                chrome_proc.wait(timeout=5)
            except Exception:
                chrome_proc.kill()
            flet_proc.terminate()
            try:
                flet_proc.wait(timeout=5)
            except Exception:
                flet_proc.kill()
            shutil.rmtree(user_data, ignore_errors=True)

    # ---- t11: persistence round-trip — seed a layout file, boot, and
    # assert via the event log (LAYOUT_LOADED) + the screenshot geometry
    # that the seeded values restored. No drags: the app must boot with
    # the seeded layout. Clean up the seed + log after.
    seed_path = os.path.join(OUT_DIR, "ui_layout_seed.json")
    seed_log = os.path.join(OUT_DIR, "resize_persist_events.log")
    for p in (seed_path, seed_log):
        if os.path.exists(p):
            os.remove(p)
    seeded = {"timeline_h": 320.0, "prompt_lines": 9, "left_w": 500.0}
    with open(seed_path, "w") as f:
        json.dump(seeded, f)
    port = PORT + 20
    cdp_port = CDP_PORT + 20
    flet_proc, chrome_proc, user_data = boot(port, cdp_port, seed_log,
                                             layout_file=seed_path)
    try:
        cdp = CDP(cdp_port)
        try:
            if not _wait_mounted(cdp, port):
                results["persist"] = "FAIL  flutter-view never mounted"
            else:
                cdp.mouse("mouseMoved", 900, 300)
                time.sleep(0.5)
                shot = os.path.join(OUT_DIR, "ui_oracle_resize_persist.png")
                size = cdp.screenshot(shot)
                rows = _read_png(shot)
                # seeded timeline 320 at 1280x800 -> top border ~393
                # (563 - (320-150) = 393); seeded left 500 -> splitter
                # gold x ~500 (was 366 default). Scan ranges: timeline
                # top border from y=350 (seeded card is taller, its top
                # border is higher); splitter gold from y=380 (the gold
                # strip runs the full band height, but the seeded layout
                # can shift where the horizontal timeline handle sits).
                tl_top = timeline_top(rows, y0=350)
                sp_x = splitter_gold_x(rows, y=380)
                ok_size = size > 30 * 1024
                ok_tl = tl_top is not None and 350 <= tl_top <= 440
                ok_sp = sp_x is not None and 460 <= sp_x <= 545
                evs = _read_resize_log(seed_log)
                loaded = next((e for e in evs if e.get("kind") == "LAYOUT_LOADED"), None)
                ok_log = (loaded is not None
                          and loaded.get("timeline_h") == 320.0
                          and loaded.get("prompt_lines") == 9
                          and loaded.get("left_w") == 500)
                # file must be untouched (boot only reads; no save at boot)
                ok_unchanged = _read_layout_file(seed_path) == seeded
                results["persist"] = (
                    "PASS " if (ok_size and ok_tl and ok_sp and ok_log
                                and ok_unchanged) else "FAIL ") + (
                    f"seed tl_h=320 lines=9 left_w=500 -> "
                    f"tl_top={tl_top} splitter_x={sp_x} png={size}B "
                    f"LOADED={loaded is not None} file_unchanged={ok_unchanged}")
                print(f"  persist: {results['persist']}")
        finally:
            try:
                cdp.close()
            except Exception:
                pass
    finally:
        try:
            chrome_proc.terminate()
            chrome_proc.wait(timeout=5)
        except Exception:
            chrome_proc.kill()
        flet_proc.terminate()
        try:
            flet_proc.wait(timeout=5)
        except Exception:
            flet_proc.kill()
        shutil.rmtree(user_data, ignore_errors=True)
        for p in (seed_path, seed_log):     # t11: clean up the seed
            try:
                os.remove(p)
            except OSError:
                pass

    # t11: clean up every sandbox layout file the oracle boots wrote
    for p in oracle_layouts:
        try:
            os.remove(p)
        except OSError:
            pass

    print(f"  server alive: {alive}, http: {http_ok}")
    ok = (all(v.startswith("PASS") for v in results.values())
          and all(v.startswith("PASS") for v in log_results.values())
          and alive and http_ok)
    if ok:
        print("RESIZE-ORACLE PASS — all three handles resized the "
              "rendered UI live (screenshot geometry + $VRSFX_RESIZE_LOG "
              "event log), fresh boot matches the pre-change layout, and "
              "the server survived")
        return 0
    print("RESIZE-ORACLE FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())