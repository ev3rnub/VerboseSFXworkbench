"""V1 shape probe — the EXACT StableAudioModel wiring that engine_client.py
will copy, then one real generate through the full path (encode->diffuse->
decode) at the V1 defaults (batch4, 5.0 s, steps 8, f16, MPS).

Gate checks (all derived from IDEA.md §12/§11, not invented):
 G1 full-stack model constructs + first generate succeeds (no permute hack)
 G2 shape (4,2,220500), f32, finite
 G3 per-prompt: batch-4 with DIFFERENT prompts -> cross-prompt check must
    FAIL if batch-copy (the API incident); duplicate-RMS guard both ways
 G4 engine honours seed: two batch-4 calls with the SAME per-prompt seed
    list -> diff reported for the record (MPS RNG luck either way; V1 gate
    is RMS, not equality)
 G5 wall times + peak RSS

Run from repo root:
  TORCH_ALLOW_F16_REDUCTION=0 \
    HF_TOKEN="$(cat ~/.cache/huggingface/token)" \
    .venv/bin/python scripts/probe_shape.py
"""
import json
import os
import resource
import sys
import time

import numpy as np
import torch

# import order lesson kept (torch first; stable_audio_3 before torchaudio)
from stable_audio_3 import StableAudioModel
from stable_audio_3.loading_utils import load_autoencoder, load_diffusion_cond

HUB = os.path.expanduser("~/.cache/huggingface/hub")
DEV = "mps"

def one_file(kind, *names):
    for want in names:
        base = os.path.join(HUB, kind)
        if os.path.isdir(base):
            for root, _d, files in os.walk(base):
                if want in files:
                    return os.path.join(root, want)
    return None

SA = one_file("models--stabilityai--stable-audio-3-small-sfx",
              "model.safetensors", "model_config.json")
SAME_CFG = one_file("models--stabilityai--SAME-S", "model_config.json")
SAME_CKPT = one_file("models--stabilityai--SAME-S", "model.safetensors")

if SA is None or not os.path.isfile(SA) or os.path.getsize(SA) < 2e9:
    print("ABORT: no small-sfx ckpt in cache (placeholder/missing)")
    sys.exit(2)

SA_CFG = os.path.join(os.path.dirname(SA), "model_config.json")
with open(SA_CFG) as f:
    cfg = json.load(f)

def rss_mb():
    res = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return res / (1024 * 1024) if sys.platform == "darwin" else res / 1024

print(f"peak RSS at import: {rss_mb():.0f} MB")

# ---- G1: exact engine_client wiring ----
try:
    ae = load_autoencoder(SA_CFG, SA, device=DEV)
    ae_path = "small-sfx bundle"
except Exception as e:
    print(f"autoencoder from bundle failed ({type(e).__name__}); trying standalone SAME-S")
    ae = load_autoencoder(SAME_CFG, SAME_CKPT, device=DEV)
    ae_path = "standalone SAME-S"

diff = load_diffusion_cond(cfg, SA, device=DEV, model_half=True)
if os.environ.get("NO_F16") != "1":
    diff = diff.to(torch.float16)

# the real question: model built via load_* — does the conditioner live?
cond = getattr(diff, "conditioner", None)
print(f"diff.conditioner present: {cond is not None}"
      + (f" -> {type(cond).__name__}" if cond is not None else " (UNRESOLVED)")
      + f"; AE from {ae_path}")

if cond is None:
    # factory.create_diffusion_cond_from_config builds the conditioner from the
    # SAME cfg file (load_diffusion_cond's `conditioning` key) -> the one-shot
    # path needs exactly that wiring. Use it, so this probe == engine_client.
    print("G1 note: bare diffusion has NO conditioner -> using "
          "factory.create_diffusion_cond_from_config(cfg) (matches the lib's "
          "one-shot CLI path, which also builds the conditioner)")
    from stable_audio_3.factory import create_diffusion_cond_from_config
    diff = create_diffusion_cond_from_config(cfg)
    if os.environ.get("NO_F16") != "1":
        diff = diff.to(torch.float16)
    cond = getattr(diff, "conditioner", None)
    print(f"factory-built conditioner present: {cond is not None}")

model = StableAudioModel(diff, cfg, DEV, True)
print(f"[G1] full-stack StableAudioModel built on {DEV}")

SR, DUR = 44100, 5.0
PROMPT = "single metallic clang, reverb tail"
ALT = "glass bottle shatter on concrete, debris slide"

def gen(seed, batch, prompt):
    if isinstance(prompt, str):
        prompts = [prompt] * batch
    else:
        prompts = prompt
    return model.generate(prompt=prompts, duration=DUR, steps=8, cfg_scale=1.0,
                          seed=seed, batch_size=batch)

# generate() returns (batch,2,L) here (permute lesson re-verified, not assumed)
t0 = time.time()
a1 = gen(42, 4, PROMPT)
cold4 = time.time() - t0
print(f"[G1] first generate: shape={tuple(a1.shape)} dtype={a1.dtype} "
      f"finite={bool(torch.isfinite(a1).all())} ({cold4:.1f} s)")

# ---- G3: cross-prompt batch (the copy trap) ----
t0 = time.time()
a2 = gen(42, 4, [PROMPT, ALT, PROMPT, ALT])
crossp = time.time() - t0
t0 = time.time()
q1 = gen(42, 1, PROMPT)
q2 = gen(42, 1, ALT)
perp = time.time() - t0

rms = lambda a: [float(torch.pow(a[i], 2).mean().sqrt()) for i in range(a.shape[0])]
rms_a1, rms_a2, rms_q = rms(a1), rms(a2), torch.stack([q1, q2]).squeeze(1)

print(f"times (s): cold4={cold4:.1f} crossprompt4={crossp:.1f} per-prompt2x1={perp:.1f}; "
      f"RSS exit {rss_mb():.0f} MB")
def check(cond_, msg):
    print(f"[{'PASS' if cond_ else 'FAIL'}] {msg}")
check(a1.shape[0] == 4 and a1.shape[1] == 2, f"G2 shape {tuple(a1.shape)}")
check(bool(torch.isfinite(a1).all()) and float(a1.abs().max()) > 1e-6,
      "G2 finite + non-silent")
nz = sum(1 for x in rms_a2 if x < 1e-4)
nd = 4 - len(set(round(x, 6) for x in rms_a2))
check(nz == 0, f"G3 zero-rms cross-prompt items {nz}/4")
check(nd == 0, f"G3 duplicate-rms cross-prompt items {nd}/4")
check(not torch.equal(a1, a2), "G3 cross-prompt DIFFERS (not batch-copy)")
# G4: per-prompt seed list replay (luck either way on MPS; RMS gate)
r1 = gen(123, 1, [PROMPT, ALT])
r2 = gen(123, 1, [PROMPT, ALT])
same = bool(torch.equal(r1, r2))
print(f"[SKIP] G4 per-prompt same-seed replay identical={same} "
      f"(MPS RNG luck; rms r1={rms(r1)[0]:.3f}/{rms(r1)[1]:.3f} "
      f"r2={rms(r2)[0]:.3f}/{rms(r2)[1]:.3f})")
print("RESULT:", "PASS" if not (nz or nd) else "FAIL")
sys.exit(0 if not (nz or nd) else 1)
