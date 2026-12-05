#!/usr/bin/env python3
"""t8 headless UI oracle: DEFAULT (SFX-mode) UI with the t7 TIMELINE
lane band rendered.

Pattern: scripts/ui_oracle_kokoro_mode.py — FLET_FORCE_WEB_SERVER +
headless Chrome CDP + screenshot. There is no boot hook for lanes (and
canvas clicks are fragile), so this oracle boots the app at its DEFAULT
state and verifies the timeline band RENDERS (not a gray box):

  - screenshot size > 30 KB (uniform-gray 1280x800 is ~4.2 KB)
  - determinism: the app is booted TWICE and both shots must be
    byte-identical (a flaky/partial render would differ run-to-run).
    NOTE: the shot is EXPECTED to match the older SA3 boot shot
    (.cache/ui_oracle_kokoro.png) byte-for-byte — the default UI has not
    changed since t7 rendered it (fe07a74 oracle, 45036 bytes), so
    'MD5 differs from old shots' is the WRONG verdict here; it would
    only catch a REGRESSION if the default UI changed again.
  - logic-level lane behavior is covered by scripts/test_timeline_ui.py
    (stub-page harness); this oracle only proves the pixels render.

Verdict is recorded to stdout; the PNG path is printed for vision review.
Run: .venv/bin/python scripts/ui_oracle_timeline.py
"""
import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

import websocket

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = 8906
CDP_PORT = 9226
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
OUT_PNG = os.path.join(REPO, ".cache", "ui_oracle_timeline.png")


def http_json(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return json.loads(r.read())


def md5_of(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def boot_and_shot(port, cdp_port, out_png):
    """Boot the app (FLET_FORCE_WEB_SERVER) + headless Chrome, screenshot
    once, return (size_bytes, md5, png_path). Raises on hard failure."""
    env = os.environ.copy()
    env["FLET_FORCE_WEB_SERVER"] = "1"
    env["FLET_SERVER_PORT"] = str(port)
    # DEFAULT boot (no VRSFX_BOOT_ENGINE): SFX mode + the t7 lane band.
    env.pop("VRSFX_BOOT_ENGINE", None)
    flet_proc = subprocess.Popen(
        [os.path.join(REPO, ".venv/bin/python"), "app.py"],
        cwd=REPO, env=env, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True)
    print(f"  Flet PID {flet_proc.pid}, port {port}")

    up = False
    for _ in range(40):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2)
            up = True
            break
        except Exception:
            time.sleep(0.5)
    if not up:
        print("FAIL: Flet server never came up")
        try:
            print(flet_proc.stdout.read() if flet_proc.stdout else "")
        except Exception:
            pass
        flet_proc.kill()
        raise RuntimeError("flet server down")

    user_data = tempfile.mkdtemp(prefix="vrsfx_oracle_tl_")
    chrome_proc = subprocess.Popen(
        [CHROME, "--headless=new", f"--remote-debugging-port={cdp_port}",
         f"--user-data-dir={user_data}", "--no-first-run",
         "--no-default-browser-check", "--window-size=1280,800",
         "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(20):
            try:
                http_json(f"http://127.0.0.1:{cdp_port}/json/version")
                break
            except Exception:
                time.sleep(0.5)

        targets = http_json(f"http://127.0.0.1:{cdp_port}/json/list")
        page = next(t for t in targets if t["type"] == "page")
        ws = websocket.create_connection(page["webSocketDebuggerUrl"],
                                         timeout=20)

        msg_id = 0

        def cdp(method, params=None):
            nonlocal msg_id
            msg_id += 1
            ws.send(json.dumps({"id": msg_id, "method": method,
                                "params": params or {}}))
            while True:
                resp = json.loads(ws.recv())
                if resp.get("id") == msg_id:
                    return resp

        def evaluate(expr):
            r = cdp("Runtime.evaluate",
                    {"expression": expr, "returnByValue": True})
            try:
                return r["result"]["result"]["value"]
            except Exception:
                return None

        cdp("Page.enable")
        cdp("Page.navigate", {"url": f"http://127.0.0.1:{port}/"})

        for _ in range(30):
            time.sleep(1)
            if evaluate("!!document.querySelector('flutter-view')"):
                break
        time.sleep(5)  # REAL-time wait — virtual-time-budget stalls wasm

        state = evaluate("""
        (() => {
          const fv = document.querySelector('flutter-view');
          return {
            flutterView: !!fv,
            canvases: document.querySelectorAll('canvas').length,
            domText: document.body.innerText.length
          };
        })()
        """)
        print("  render state:", state)
        if not state or not state.get("flutterView"):
            raise RuntimeError("flutter-view never mounted")

        shot = cdp("Page.captureScreenshot", {"format": "png"})
        data = shot["result"]["data"]
        os.makedirs(os.path.dirname(out_png), exist_ok=True)
        with open(out_png, "wb") as f:
            f.write(base64.b64decode(data))
        ws.close()
        size = os.path.getsize(out_png)
        return size, md5_of(out_png), out_png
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


def main():
    if not os.path.isfile(CHROME):
        print(f"FAIL: Chrome not found at {CHROME}")
        return 1

    print("boot 1/2:")
    try:
        size1, md5_1, png1 = boot_and_shot(
            PORT, CDP_PORT, OUT_PNG)
    except Exception as e:
        print(f"FAIL: {e}")
        return 1
    print(f"boot 2/2:")
    png2 = OUT_PNG.replace(".png", "_2.png")
    try:
        size2, md5_2, _ = boot_and_shot(
            PORT + 1, CDP_PORT + 1, png2)
    except Exception as e:
        print(f"FAIL: {e}")
        return 1

    print(f"shot 1: {png1}")
    print(f"  size: {size1} bytes  md5: {md5_1}")
    print(f"shot 2: {png2}")
    print(f"  size: {size2} bytes  md5: {md5_2}")

    ok = True
    if size1 <= 30000:
        print(f"FAIL: {size1} bytes <= 30 KB threshold "
              "(uniform-gray band renders ~4.2 KB)")
        ok = False
    else:
        print(f"size check PASS: {size1} > 30000 bytes")

    # determinism: two independent boots must produce byte-identical
    # frames — a flaky/partial render (the gray-box failure shape) would
    # differ run-to-run.
    if md5_1 == md5_2:
        print("determinism check PASS: boot-2 shot byte-identical to "
              "boot-1")
    else:
        print("FAIL: two boots produced DIFFERENT frames — render is "
              "flaky/partial")
        ok = False

    # informational: match against the older SA3 boot shot. Identical is
    # EXPECTED (default UI unchanged since t7 rendered it at the same
    # 45036 bytes) — a DIFF means the default UI changed since, which is
    # not a failure of this oracle but worth knowing.
    sa3_png = os.path.join(REPO, ".cache", "ui_oracle_kokoro.png")
    if os.path.isfile(sa3_png):
        same = md5_1 == md5_of(sa3_png)
        print(f"info vs ui_oracle_kokoro.png: "
              f"{'IDENTICAL (expected — default UI unchanged since t7)' if same else 'DIFFERS (default UI changed since t7 — re-vision-review)'}")

    try:
        os.remove(png2)
    except OSError:
        pass

    if ok:
        print("TIMELINE-RENDER CHECK PASS — PNG ready for vision review")
        print(f"PNG: {png1}")
        return 0
    print("TIMELINE-RENDER CHECK FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())