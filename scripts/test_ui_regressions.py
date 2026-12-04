#!/usr/bin/env python3
"""Headless source-scan regression guards for flet 1.1.4 UI landmines.

Each guard maps to a failure actually measured in this repo (2026-12-04):

  1. Tuple-literal padding `padding=(h, v)` — flet's PaddingValue is
     Number | Padding ONLY. Python accepts a tuple silently, the web
     client cannot apply it and discards the whole scene: uniform gray
     window, zero JS errors, clean server console. (The gray-box
     regression: three tuple paddings in the timeline UI.)
  2. `.on_change = ...` — no such event exists in flet 1.1.4; assigning
     it is a silent no-op attribute (the ENGINE-knob bug: knob moved
     client-side, switch_engine never fired). Events are on_select /
     on_submit / on_click.
  3. `flet.canvas` / CanvasKit drawing — leaves dead gray slabs on
     FLET_APP_WEB even when generation succeeded. Meters are Rows of
     Containers (envelope_bars).
  4. `ft.border.*` module functions — do not exist (ft.border.only was
     a hallucinated API). Use ft.Border.all / ft.Border(side=...).

Pure source scan: no torch, no Flet runtime, no engine, no windows.
Exit 0 = all guards pass.
"""
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP = os.path.join(REPO, "app.py")


def scan(name, pattern, src, desc):
    hits = []
    for i, line in enumerate(src.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith("#"):
            continue  # comments may legitimately mention the pattern
        if re.search(pattern, line):
            hits.append((i, stripped))
    if hits:
        print(f"FAIL {name}: {desc}")
        for i, t in hits[:5]:
            print(f"  app.py:{i}: {t[:90]}")
        return False
    print(f"guard: {name} ok  \u2713")
    return True


def main():
    with open(APP) as f:
        src = f.read()
    results = [
        # padding= must be a Number or ft.Padding(...) — never a tuple
        scan("no-tuple-padding",
             r"\bpadding\s*=\s*\(",
             src,
             "tuple padding kills the web-client scene (gray window); "
             "use ft.Padding.symmetric/all/only or a number"),
        scan("no-on-change",
             r"\.on_change\s*=",
             src,
             "on_change does not exist in flet 1.1.4 (silent no-op); "
             "use on_select/on_submit/on_click"),
        scan("no-canvas",
             r"\bflet\.canvas\b|\bfc\.[A-Z]",
             src,
             "CanvasKit drawing greys out FLET_APP_WEB; meters are "
             "Rows of Containers (envelope_bars)"),
        scan("no-ft-border-fns",
             r"\bft\.border\.",
             src,
             "ft.border.* module functions do not exist; use ft.Border.*"),
    ]
    print()
    failed = results.count(False)
    if not failed:
        print("ALL TESTS PASS")
        return 0
    print(f"{failed} guard(s) FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())