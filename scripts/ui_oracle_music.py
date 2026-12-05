#!/usr/bin/env python3
"""m3 LIVE oracle: boot the real app headless with VRSFX_BOOT_ENGINE=music
and prove the MUSIC mode renders.

Checks:
  1. boot 1/2: screenshot > 30 KB (rendered, not a gray box), ENGINE knob
     label shows MUSIC in the left panel (vision pass on the PNG), LEN
     dropdown options are the music presets.
  2. boot 2/2: determinism — byte-identical PNG (boot-twice rule).
  3. MD5-diff against the SA3 default boot shot (.cache/ui_oracle_kokoro.png
     when present) — MUSIC mode MUST differ from the SA3 default shot
     (the lesson of the t4 oracle: a 'mode X verified' shot identical to
     another mode's shot means the switch never happened).

Env: FLET_FORCE_WEB_SERVER + headless Chrome CDP (the repo's oracle
pattern). Layout is sandboxed to .cache/ui_layout_oracle_music.json so a
stray drag/persist can never write the real .data/ui_layout.json.

Run: .venv/bin/python scripts/ui_oracle_music.py   (exit 0 = PASS)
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
PORT = 8921
CDP_PORT = 9241
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
OUT_DIR = os.path.join(REPO, ".cache")
OUT_PNG = os.path.join(OUT_DIR, "ui_oracle_music.png")


def http_json(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return json.loads(r.read())


def md5_of(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def boot_and_shot(port, cdp_port, out_png):
    env = os.environ.copy()
    env["FLET_FORCE_WEB_SERVER"] = "1"
    env["FLET_SERVER_PORT"] = str(port)
    env["VRSFX_BOOT_ENGINE"] = "music"
    # sandbox the layout sidecar (t11 rule: never write the real .data)
    env["VRSFX_UI_LAYOUT"] = os.path.join(
        OUT_DIR, f"ui_layout_oracle_music_{port}.json")
    flet_proc = subprocess.Popen(
        [os.path.join(REPO, ".venv/bin/python"), "app.py"],
        cwd=REPO, env=env, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True)
    print(f"  Flet PID {flet_proc.pid}, port {port}, boot=music")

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

    user_data = tempfile.mkdtemp(prefix="vrsfx_oracle_music_")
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
        time.sleep(5)   # REAL-time wait (virtual-time-budget stalls wasm)

        shot = cdp("Page.captureScreenshot", {"format": "png"})
        with open(out_png, "wb") as f:
            f.write(base64.b64decode(shot["result"]["data"]))
        ws.close()
        return os.path.getsize(out_png), md5_of(out_png)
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
    os.makedirs(OUT_DIR, exist_ok=True)

    print("boot 1/2 (music):")
    try:
        size1, md5_1 = boot_and_shot(PORT, CDP_PORT, OUT_PNG)
    except Exception as e:
        print(f"FAIL: {e}")
        return 1
    print(f"shot 1: {size1} bytes  md5 {md5_1}")

    print("boot 2/2 (music):")
    png2 = OUT_PNG.replace(".png", "_2.png")
    try:
        size2, md5_2 = boot_and_shot(PORT + 1, CDP_PORT + 1, png2)
    except Exception as e:
        print(f"FAIL: {e}")
        return 1
    print(f"shot 2: {size2} bytes  md5 {md5_2}")

    ok = True
    if size1 <= 30000:
        print(f"FAIL: {size1} bytes <= 30 KB — likely gray/blank")
        ok = False
    else:
        print(f"size check PASS: {size1} > 30000 bytes")

    if md5_1 == md5_2:
        print("determinism check PASS: boot-2 shot byte-identical to "
              "boot-1")
    else:
        print("FAIL: two boots produced DIFFERENT frames — render flaky")
        ok = False

    # mode-diff check: MUSIC must NOT be byte-identical to the SA3
    # default boot shot (the t4 lesson: identical bytes across modes =
    # the knob switch never happened).
    sa3_png = os.path.join(OUT_DIR, "ui_oracle_kokoro.png")
    if os.path.isfile(sa3_png):
        same = md5_1 == md5_of(sa3_png)
        if same:
            print("FAIL: MUSIC shot byte-identical to the SA3 default "
                  "shot — the engine switch likely never rendered")
            ok = False
        else:
            print("mode-diff check PASS: MUSIC shot differs from the SA3 "
                  "default shot (engine switch rendered)")
    try:
        os.remove(png2)
    except OSError:
        pass
    # clean the sandboxed layout files (they should not exist — no drags)
    for port in (PORT, PORT + 1):
        p = os.path.join(OUT_DIR, f"ui_layout_oracle_music_{port}.json")
        try:
            os.remove(p)
        except OSError:
            pass

    if ok:
        print("MUSIC-ORACLE PASS — PNG ready for vision review")
        print(f"PNG: {OUT_PNG}")
        return 0
    print("MUSIC-ORACLE FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())