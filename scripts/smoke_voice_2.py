#!/usr/bin/env python3
"""Voice 2 smoke test: bm_george (British English male, different timbre from af_heart)."""
import sys, os, time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import config
import voice_client
import audio_utils

def main():
    out = os.path.join(config.CACHE_DIR, "voice_smoke_t4_bm_george.wav")
    os.makedirs(config.CACHE_DIR, exist_ok=True)

    t0 = time.time()
    voice_client.synthesize(
        text="This is the second voice for testing different timbres.",
        voice="bm_george", speed=1.0, out_path=out, timeout=60.0)
    dt = time.time() - t0

    chans, dur = audio_utils.read_wav_channels(out)
    rms = audio_utils.rms(chans[0])
    sr = audio_utils.read_sample_rate(out)
    print(f"synth: {dt:.2f}s wall · wav {os.path.getsize(out)} bytes · "
          f"{dur:.2f}s audio · {sr} Hz · {len(chans)} ch · rms {rms:.4f}")
    assert dur > 0.5, "wav too short"
    assert rms > 0.001, "wav silent"
    assert sr == 24000, f"expected 24000 Hz, got {sr}"
    print("VOICE 2 SMOKE PASS")
    return 0

if __name__ == "__main__":
    sys.exit(main())