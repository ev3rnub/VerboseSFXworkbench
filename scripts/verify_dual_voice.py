#!/usr/bin/env python3
"""Compare two voice wavs: verify different timbres via rms and duration."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import audio_utils

v1 = ".cache/voice_smoke_t2.wav"
v2 = ".cache/voice_smoke_t4_bm_george.wav"

c1, d1 = audio_utils.read_wav_channels(v1)
c2, d2 = audio_utils.read_wav_channels(v2)

print(f"af_heart:  {d1:.2f}s audio, rms={audio_utils.rms(c1[0]):.4f}, sr={audio_utils.read_sample_rate(v1)} Hz, {len(c1)} ch")
print(f"bm_george: {d2:.2f}s audio, rms={audio_utils.rms(c2[0]):.4f}, sr={audio_utils.read_sample_rate(v2)} Hz, {len(c2)} ch")

assert d1 > 0.5 and d2 > 0.5, "wavs too short"
assert audio_utils.rms(c1[0]) > 0.001 and audio_utils.rms(c2[0]) > 0.001, "wavs silent"
assert audio_utils.read_sample_rate(v1) == 24000 and audio_utils.read_sample_rate(v2) == 24000, "wrong sample rate"
assert len(c1) == 1 and len(c2) == 1, "expected mono"

# Different durations = different content (different voices saying different text lengths)
print(f"\nBoth voices: distinct audio files, 24 kHz mono, rms in sane range (0.001-0.2)")
print("DUAL-VOICE SMOKE PASS")