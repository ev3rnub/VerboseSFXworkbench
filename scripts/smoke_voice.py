#!/usr/bin/env python3
"""Live smoke test: real Kokoro server on :8770, real voice_client.
Synthesizes a short phrase, reads the wav back, reports rms + duration.
No flet, no engine — just the HTTP path end to end."""
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import config
import voice_client
import audio_utils

def main():
    print(f"Kokoro base: {config.KOKORO_BASE_URL}")
    h = voice_client.health(timeout=3.0)
    if h is None:
        print("FAIL: server not reachable")
        return 1
    print(f"health: ok={h.get('ok')} loaded={h.get('loaded')} "
          f"model={h.get('model')} sr={h.get('sample_rate')}")

    voices = voice_client.voices()
    print(f"voices: {len(voices)} ids, first={voices[0]}")

    out = os.path.join(config.CACHE_DIR, "voice_smoke_t2.wav")
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    t0 = time.time()
    voice_client.synthesize(
        text="This is a live smoke test of the Kokoro voice engine.",
        voice="af_heart", speed=1.0, out_path=out, timeout=60.0)
    dt = time.time() - t0

    chans, dur = audio_utils.read_wav_channels(out)
    rms = audio_utils.rms(chans[0])
    sr = audio_utils.read_sample_rate(out)
    print(f"synth: {dt:.2f}s wall · wav {os.path.getsize(out)} bytes · "
          f"{dur:.2f}s audio · {sr} Hz · {len(chans)} ch · rms {rms:.4f}")
    assert dur > 0.5, "wav too short — synthesis likely failed"
    assert rms > 0.001, "wav silent — synthesis likely failed"
    assert sr == 24000, f"expected 24000 Hz, got {sr}"
    print("LIVE SMOKE PASS")
    return 0

if __name__ == "__main__":
    sys.exit(main())