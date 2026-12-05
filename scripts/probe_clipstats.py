#!/usr/bin/env python3
"""m1 addendum: quantify sample-level clipping in the music probe wavs.

Every generated clip's peak pins at 1.0 (the library clamps to [-1,1] in
generate()). The small-sfx precedent says post-trained ckpts CLIP at
cfg_scale>1.0 — this measures HOW MUCH of the waveform actually sits at
the clamp, per file, so the findings doc can report it instead of
assuming. Pure numpy readback of the 32-bit float wavs; no model load.

Usage (from repo root):
  .venv/bin/python scripts/probe_clipstats.py
"""
import os
import sys

import numpy as np
import soundfile as sf

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", ".cache", "music_probe")
OUT = os.path.abspath(OUT)

AT_CLAMP = 0.999


def main():
    if not os.path.isdir(OUT):
        print("ABORT: no probe dir", OUT)
        return 2
    print(f"{'file':32s} {'dur':>6s} {'rms':>8s} {'peak':>7s} "
          f"{'crest':>7s} {'@1.0%':>7s} {'>=0.99%':>8s}")
    for fn in sorted(os.listdir(OUT)):
        if not fn.endswith(".wav"):
            continue
        x, sr = sf.read(os.path.join(OUT, fn), dtype="float32")
        if x.ndim == 1:
            x = x[:, None]
        dur = x.shape[0] / sr
        rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
        peak = float(np.abs(x).max())
        crest = 20.0 * np.log10(peak / rms) if rms > 0 else float("inf")
        at = float(np.mean(np.abs(x) >= AT_CLAMP)) * 100
        near = float(np.mean(np.abs(x) >= 0.99)) * 100
        print(f"{fn:32s} {dur:6.2f} {rms:8.4f} {peak:7.4f} "
              f"{crest:7.2f} {at:7.3f} {near:8.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())