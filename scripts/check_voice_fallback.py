#!/usr/bin/env python3
"""Review guard (2026-12-04): app.VOICE_FALLBACK must equal the live
Kokoro server's voice set.

The t2 worker shipped a 51-entry fallback with one bogus id (`zf_yunjian`;
the real id is `zm_yunjian`) while the comment claimed "same set as
GET /v1/voices". This check fails on any missing, bogus, or duplicated id.

Offline-safe: when the Kokoro server is unreachable it prints SKIP and
exits 0 (the fallback exists precisely for that case — parity can only be
checked while the server is up).
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import voice_client  # noqa: E402


def main():
    try:
        live = voice_client.voices()
    except Exception as e:
        print(f"SKIP: kokoro server unreachable ({type(e).__name__}: {e})")
        return 0
    import app  # imports flet — headless-safe, no server started
    fb = list(app.VOICE_FALLBACK)
    expected = app.english_voices(live)   # the app shows English only
    missing = sorted(set(expected) - set(fb))
    bogus = sorted(set(fb) - set(expected))   # incl. non-English ids
    dupes = len(fb) != len(set(fb))
    if missing or bogus or dupes:
        print("FAIL: VOICE_FALLBACK drifted from the live English set")
        if missing:
            print(f"  missing (server has, fallback lacks): {missing}")
        if bogus:
            print(f"  bogus/non-english (fallback has, live English set lacks): {bogus}")
        if dupes:
            print("  duplicates present in fallback list")
        return 1
    print(f"OK: VOICE_FALLBACK == live English voices ({len(fb)} ids)")
    return 0


if __name__ == "__main__":
    sys.exit(main())