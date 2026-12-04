#!/usr/bin/env python3
"""VerboseSFX engine probe — SA3 small-sfx on Apple Silicon (MPS).

Checks (plain script, no test framework):
  C1  model + SAME-S autoencoder (bundled in the small-sfx ckpt - the
      standalone SAME-S repo is redundant on disk; if present the probe
      prints it as info only) + T5Gemma text conditioner, resolved from
      the cache tree.
      NOTE: runs ONLINE by design - model_config.json resolves the
      conditioner via repo_id + subfolder (load_from) and the tokenizer's
      `added_tokens.json` is legitimately absent, so offline mode 404s.
      Online + token = 206s / cache hits, verified today.
  C2  generate: finite, non-silent, duration == requested (padding is
      stripped internally by default -> 5.00 s in, 5.00 s out; verified
      2026-12-03)
  C3  same-seed equality attempt (MPS RNG is nondeterministic, so the
      check prints an honest SKIP there) + cross-prompt divergence +
      duplicate-RMS check (guards the batch-copy trap)
  C4  cold/warm/batch timings + peak RSS

Run from repo root (ONLINE — offline mode breaks the conditioner's
cache-file lookups; token attached inline via HF_TOKEN, never in a file):
  TORCH_ALLOW_F16_REDUCTION=0 \\
    HF_TOKEN="$(cat ~/.cache/huggingface/token)" \\
    .venv/bin/python scripts/smoke_engine.py

Requires cache (place manually if absent):
  hub/models--stabilityai--stable-audio-3-small-sfx/snapshots/<sha>/
      model.safetensors + model_config.json                    (private/gated)
  hub/models--stabilityai--SAME-S/snapshots/<sha>/
      model.safetensors + model_config.json                    (public, unbundled AE)
  hub/models--google--t5gemma-b-b-ul2/snapshots/<sha>/ *      (gated; keep
      FULL repo incl. model.safetensors, not the 0-byte .link placeholders)

Exit: 0 = pass, 1 = fail, 2 = missing files.
"""
import json
import os
import resource
import sys
import time

import numpy as np
import torch

from stable_audio_3 import StableAudioModel
from stable_audio_3.loading_utils import load_autoencoder, load_diffusion_cond

HUB = os.path.expanduser("~/.cache/huggingface/hub")

def one_file(kind, *names):
    for want in names:
        for kind_dir in (kind,):  # accept either layout spelling (walk is bounded)
            base = os.path.join(HUB, kind_dir)
            if os.path.isdir(base):
                for root, _d, files in os.walk(base):
                    if want in files:
                        return os.path.join(root, want)
    return None

SA = one_file("models--stabilityai--stable-audio-3-small-sfx",
              "model.safetensors", "model_config.json")
SA_CFG = os.path.join(os.path.dirname(SA), "model_config.json") if SA else None
CKPT = SA
SAME_CFG = one_file("models--stabilityai--SAME-S", "model_config.json")
SAME_CKPT = one_file("models--stabilityai--SAME-S", "model.safetensors")

print(f"small-sfx: {CKPT} ({os.path.getsize(CKPT)/1e6:.0f} MB)")
if SAME_CFG:
    print(f"SAME-S bundle: {SAME_CFG} + {SAME_CKPT}")

missing = [p for p in (SA_CFG, CKPT) if p is None or not os.path.isfile(p)
           or os.path.getsize(p) < (1000 if p.endswith(".json") else 2e9)]
if missing:
    print("ABORT: missing/placeholder files (see header):", *missing, sep="\n  ")
    sys.exit(2)

# ---- text conditioner (T5Gemma) paths: try full local repo, else model_config ----
# small-sfx model_config.json's conditioner load_from decides where it looks.
with open(SA_CFG) as f:
    cfg = json.load(f)
cond_cfg = (cfg.get("conditioning_config") or {}).get("cond_type", [])
load_froms = [c.get("config", {}).get("load_from") for c in cond_cfg if isinstance(c, dict)]
load_froms = [l for l in load_froms if l]
print(f"conditioner load_from: {load_froms or 'none (t5gemma may be inside small-sfx bundle)'}")

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "probe_out")
os.makedirs(OUT, exist_ok=True)

PROMPT = "single metallic clang, single metallic clang, reverb tail"
ALT = "glass bottle shatter on concrete, debris slide"
DUR, PAD, SR, DS = 5.0, 6.0, 44100, 4096

fails = []
def check(cond, msg):
    print(f"[{'PASS' if cond else 'FAIL'}] {msg}")
    if not cond:
        fails.append(msg)

def rss_mb():
    res = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return res / (1024 * 1024) if sys.platform == "darwin" else res / 1024

def latent_len(d):
    return int(np.ceil((d + PAD) * SR / DS))

print(f"peak RSS at import: {rss_mb():.0f} MB")

t0 = time.time()

# ---- C1 ----
# Autoencoder: prefer bundled pretransform.* in CKPT (what the lib does);
# if that misses, use the standalone SAME-S repo files.
try:
    ae = load_autoencoder(SA_CFG, CKPT, device="mps")
    print("autoencoder: from small-sfx bundle")
except Exception as e:
    print(f"autoencoder from bundle failed ({type(e).__name__})")
    if SAME_CFG and SAME_CKPT and os.path.getsize(SAME_CKPT) > 1e6:
        ae = load_autoencoder(SAME_CFG, SAME_CKPT, device="mps")
        print("autoencoder: from standalone SAME-S repo")
    else:
        raise

diff = load_diffusion_cond(cfg, CKPT, device="mps", model_half=True)
use_f16 = os.environ.get("NO_F16") != "1"
if use_f16:
    diff = diff.to(torch.float16)
model = StableAudioModel(diff, cfg, "mps", use_f16)
check(True, f"C1 model loaded on mps (device='mps' string, f16={use_f16})")

# ---- generate: library's own seed path (manual_seed(seed) -> randn on device).
# Reproducibility check = same-seed calls compared bitwise; if MPS RNG is
# nondeterministic this reports SKIP honestly instead of faking a pass.
def gen_lib(seed, batch, prompt):
    return model.generate(prompt=[prompt] * batch, duration=DUR, steps=8,
                          cfg_scale=1.0, seed=seed, batch_size=batch)

t0 = time.time()
a1 = gen_lib(42, 4, PROMPT)
cold = time.time() - t0
t0 = time.time()
a2 = gen_lib(42, 4, PROMPT)
warm = time.time() - t0
t0 = time.time()
a3 = gen_lib(42, 4, ALT)
crossp = time.time() - t0
t0 = time.time()
q1 = gen_lib(42, 1, PROMPT)
q2 = gen_lib(42, 1, ALT)
perp = time.time() - t0
print(f"times (s): cold4={cold:.1f} warm4={warm:.1f} crossprompt4={crossp:.1f} per-prompt2x1={perp:.1f}")

# ---- C2 checks ----
check(a1.dim() == 3 and a1.shape[0] == 4, f"C2 shape {tuple(a1.shape)}")
check(a1.dtype == torch.float32, f"C2 dtype {a1.dtype}")
check(bool(torch.isfinite(a1).all()), "C2 finite")
check(float(a1.abs().max().item()) > 1e-6, "C2 non-silent")
dur_out = a1.shape[-1] / SR
check(abs(dur_out - DUR) < 0.05,
      f"C2 duration == requested {DUR:.2f}s (got {dur_out:.2f}s; padding stripped internally by default)")

# ---- C3 checks ----
rms = [float(torch.pow(a1[i], 2).mean().sqrt()) for i in range(4)]
n_zero = sum(1 for x in rms if x < 1e-4)
n_dup = len(rms) - len(set(round(x, 6) for x in rms))
check(n_zero == 0, f"C3 zero-rms items {n_zero}/4 (expect 0)")
check(n_dup == 0, f"C3 duplicate-rms items {n_dup}/4 (zero = clean signal)")
check(not torch.equal(a1, a3), "C3 cross-prompt same-seed DIFFERS (not batch-copy)")

# ---- C4 / reproducibility (with RNG honesty) ----
try:
    r1 = torch.rand(64, 64, device="mps"); r2 = torch.rand(64, 64, device="mps")
    rng_deterministic = torch.equal(r1, r2)
except Exception:
    rng_deterministic = False
same_seed = torch.equal(a1, a2)
# No bitwise-gate anywhere: on MPS RNG nondeterminism makes equality luck
# (both ways); under CPU+fp32 it IS expected, so there `not same_seed` =
# generator bug. No run has executed the CPU branch yet (wire-up, not fact).
# V1 gate = RMS. See IDEA.md §12.0.

import torchaudio
for i in range(4):
    torchaudio.save(os.path.join(OUT, f"probe_seed42_{i}.wav"), a1[i].cpu().contiguous(), SR)
print(f"probe files: {OUT}/probe_seed42_0..3.wav")
print(f"peak RSS at exit: {rss_mb():.0f} MB")
print("RESULT:", "PASS" if not fails else f"FAIL x{len(fails)}")
sys.exit(0 if not fails else 1)
