#!/usr/bin/env python3
"""t4 verification: voice clip + real SA3 clip → 44.1 kHz stereo timeline render.

Reuses the app.py _tl_combine algorithm (same read/resample/dup/concat steps)
on REAL files: a live Kokoro voice wav (24 kHz mono) + an SA3 wav (44.1 kHz
stereo). This is the task-t4 timeline requirement — the existing
test_timeline_combine.py covers synthetic SA3+MOSS; this adds the voice leg.
"""
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import audio_utils as au
import config

TARGET_SR = 44100  # config.SAMPLE_RATE per skill


def tl_combine(items):
    """Verbatim-shape copy of app.py App._tl_combine (standalone so this runs
    without flet). Reads each wav, resamples to TARGET_SR, mono->stereo dup,
    truncates >2 ch, concatenates in chip order."""
    chunks = []
    for it in items:
        chans, dur = au.read_wav_channels(it["path"])
        sr = au.read_sample_rate(it["path"])
        chans = au.resample_array(chans, sr, TARGET_SR)
        if not chans:
            continue
        if len(chans) == 1:
            chans = [chans[0], chans[0]]
        elif len(chans) > 2:
            chans = chans[:2]
        chunks.append(np.stack([np.asarray(c, dtype=np.float32) for c in chans], axis=1))
    if not chunks:
        raise ValueError("no readable clips in timeline")
    return np.concatenate(chunks, axis=0)


def main():
    voice_wav = os.path.join(config.CACHE_DIR, "voice_smoke_t2.wav")
    sa3_wav = os.path.join(config.CACHE_DIR, "sfx_42_00_0a0302729e58.wav")

    for p in (voice_wav, sa3_wav):
        if not os.path.isfile(p):
            print(f"FAIL: missing input {p}")
            return 1

    # source facts
    v_ch, v_dur = au.read_wav_channels(voice_wav)
    s_ch, s_dur = au.read_wav_channels(sa3_wav)
    print(f"voice src: {au.read_sample_rate(voice_wav)} Hz, {len(v_ch)} ch, {v_dur:.2f}s")
    print(f"sa3 src:   {au.read_sample_rate(sa3_wav)} Hz, {len(s_ch)} ch, {s_dur:.2f}s")

    items = [
        {"path": voice_wav, "prompt": "voice", "dur": v_dur},
        {"path": sa3_wav, "prompt": "ocean waves", "dur": s_dur},
    ]

    t0 = time.time()
    combined = tl_combine(items)
    dt = time.time() - t0

    assert combined.ndim == 2 and combined.shape[1] == 2, f"expected stereo, got {combined.shape}"
    expected_samples = int(round(v_dur * TARGET_SR)) + int(round(s_dur * TARGET_SR))
    assert abs(combined.shape[0] - expected_samples) <= int(0.05 * TARGET_SR), \
        f"sample count drift: {combined.shape[0]} vs ~{expected_samples}"

    # write render like _tl_save does
    renders = os.path.join(REPO, ".projects", "renders")
    os.makedirs(renders, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    dest = os.path.join(renders, f"timeline_{stamp}.wav")
    au.save_wav(dest, combined, TARGET_SR)

    # read back to prove it's a real 44.1 kHz stereo file
    rb_ch, rb_dur = au.read_wav_channels(dest)
    rb_sr = au.read_sample_rate(dest)
    rms = au.rms(rb_ch)

    print(f"combine: {dt*1000:.1f} ms · {combined.shape[0]} samples")
    print(f"render:  {dest}")
    print(f"render:  {rb_sr} Hz, {len(rb_ch)} ch, {rb_dur:.2f}s, rms={rms:.4f}")

    assert rb_sr == 44100, f"render rate {rb_sr} != 44100"
    assert len(rb_ch) == 2, f"render channels {len(rb_ch)} != 2"
    assert abs(rb_dur - (v_dur + s_dur)) < 0.05, "duration drift > 50 ms"
    assert 0.001 < rms < 0.3, f"rms out of sane range: {rms}"

    print("TIMELINE VOICE+SA3 RENDER PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())