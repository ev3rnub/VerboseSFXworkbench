#!/usr/bin/env python3
"""t4 headless UI oracle: Flet app + headless Chrome CDP screenshot.

Verifies KOKORO mode renders (not gray/blank box) per skill's
windowless-UI-test pattern: FLET_FORCE_WEB_SERVER=1 serves the web client,
headless Chrome + CDP drives it, REAL-time wait (no virtual-time-budget),
verdict by screenshot content (structured render vs uniform blank).
"""
import base64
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
PORT = 8904
CDP_PORT = 9224
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
OUT_PNG = os.path.join(REPO, ".cache", "ui_oracle_kokoro.png")


def http_json(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return json.loads(r.read())


def main():
    if not os.path.isfile(CHROME):
        print(f"FAIL: Chrome not found at {CHROME}")
        return 1

    env = os.environ.copy()
    env["FLET_FORCE_WEB_SERVER"] = "1"
    env["FLET_SERVER_PORT"] = str(PORT)
    flet_proc = subprocess.Popen(
        [os.path.join(REPO, ".venv/bin/python"), "app.py"],
        cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(f"Flet PID {flet_proc.pid}, port {PORT}")

    up = False
    for _ in range(40):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/", timeout=2)
            up = True
            break
        except Exception:
            time.sleep(0.5)
    if not up:
        print("FAIL: Flet server never came up")
        flet_proc.kill()
        return 1
    print("Flet server up")

    user_data = tempfile.mkdtemp(prefix="vrsfx_oracle_")
    chrome_proc = subprocess.Popen(
        [CHROME, "--headless=new", f"--remote-debugging-port={CDP_PORT}",
         f"--user-data-dir={user_data}", "--no-first-run", "--no-default-browser-check",
         "--window-size=1280,800", "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"Chrome PID {chrome_proc.pid}, CDP {CDP_PORT}")

    rc = 1
    try:
        for _ in range(20):
            try:
                http_json(f"http://127.0.0.1:{CDP_PORT}/json/version")
                break
            except Exception:
                time.sleep(0.5)
        else:
            print("FAIL: Chrome CDP never came up")
            return 1

        targets = http_json(f"http://127.0.0.1:{CDP_PORT}/json/list")
        page = next(t for t in targets if t["type"] == "page")
        ws = websocket.create_connection(page["webSocketDebuggerUrl"], timeout=20)

        msg_id = 0
        def cdp(method, params=None):
            nonlocal msg_id
            msg_id += 1
            ws.send(json.dumps({"id": msg_id, "method": method, "params": params or {}}))
            while True:
                resp = json.loads(ws.recv())
                if resp.get("id") == msg_id:
                    return resp

        cdp("Page.enable")
        cdp("Page.navigate", {"url": f"http://127.0.0.1:{PORT}/"})

        # REAL-time wait for wasm boot + paint (skill: virtual-time-budget stalls)
        boot = False
        for _ in range(30):
            time.sleep(1)
            ev = cdp("Runtime.evaluate", {"expression":
                "document.querySelector('flutter-view') ? "
                "document.querySelector('flutter-view').shadowRoot.querySelector('flt-scene-host,flt-glass-pane,catalog-canvas,canvas') !== null : false"})
            try:
                boot = ev["result"]["result"]["value"] is True
            except Exception:
                boot = False
            if boot:
                break
        # extra settle for first real frame
        time.sleep(3)
        print(f"wasm canvas present: {boot}")

        shot = cdp("Page.captureScreenshot", {"format": "png"})
        data = shot["result"]["data"]
        os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
        with open(OUT_PNG, "wb") as f:
            f.write(base64.b64decode(data))
        size = os.path.getsize(OUT_PNG)
        print(f"screenshot: {OUT_PNG} ({size} bytes)")

        ws.close()

        # Verdict: rendered UI has structure (>30 KB per skill heuristic)
        if size > 30000:
            print(f"UI ORACLE PASS: {size} bytes > 30 KB — rendered, not a gray box")
            rc = 0
        else:
            print(f"UI ORACLE FAIL: {size} bytes — likely blank/gray")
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

    return rc


if __name__ == "__main__":
    sys.exit(main())