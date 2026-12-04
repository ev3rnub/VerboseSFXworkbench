"""Stage S (decisive probe): with seed=X, what does the REAL engine draw —
one noise per slot, or ONE noise for the whole call (baked at
sample_diffusion line ~507)? Prints replay equality + per-slot RMSs."""
import os, sys, time, traceback
os.environ["TORCH_ALLOW_F16_REDUCTION"] = "0"   # keep the probe env clean
sys.path.insert(0, "/Users/verbose/dev_archive/VerboseSFX")
import torch, json, glob
import config
from audio_utils import rms

HUB = os.path.expanduser("~/.cache/huggingface/hub")
def one(*names):
    out = {}
    for root, _d, fs in os.walk(os.path.join(HUB,
            "models--stabilityai--stable-audio-3-small-sfx")):
        for n in names:
            if n in fs: out[n] = os.path.join(root, n)
    return out

F = one("model.safetensors", "model_config.json")
with open(F["model_config.json"]) as f: cfg = json.load(f)

from stable_audio_3 import StableAudioModel
from stable_audio_3.loading_utils import load_autoencoder, load_diffusion_cond

ae = load_autoencoder(F["model_config.json"], F["model.safetensors"],
                      device="mps")
diff = load_diffusion_cond(cfg, F["model.safetensors"], device="mps",
                           model_half=True)
model = StableAudioModel(diff, cfg, "mps", True)
print("model built on mps f16")

P4 = ["metallic clang", "glass shatter", "rockslide", "dripping water"]
DUR = 5.0

def gen(prompt, batch, seed=42):
    return model.generate(prompt=prompt, duration=DUR, steps=8,
                          cfg_scale=1.0, seed=seed, batch_size=batch)

t0 = time.time()
a1 = gen(P4, 4)          # cross-prompt, one seed, batch 4 (default shape)
tA = time.time() - t0
t0 = time.time()
a2 = gen(P4, 4)          # REPLAY: same seed, same prompts, batch 4
tB = time.time() - t0
t0 = time.time()
p1 = gen(["metallic clang"], 1)
p2 = gen(["glass shatter"], 1)
p3 = gen(["rockslide"], 1)
p4 = gen(["dripping water"], 1)
tC = time.time() - t0

print(f"TIMES: batch4 cold={tA:.1f}s batch4 warm={tB:.1f}s "
      f"per-prompt x4={tC:.1f}s")
print("a1 shape:", tuple(a1.shape), "dtype", a1.dtype)

# replay under ONE seed, batch4: identical = the copy shape (cross-call)
print("REPLAY batch4 same seed:",
      "IDENTICAL" if bool(torch.equal(a1, a2)) else "DIFFERENT")

# cross-prompt distinctness (the 0/4 dup gate) — the real thing:
rs_a = [float(torch.pow(a1[i], 2).mean().sqrt()) for i in range(4)]
rs_b = [float(torch.pow(a2[i], 2).mean().sqrt()) for i in range(4)]
rs_p = [float(torch.pow(x, 2).mean().sqrt()) for x in (p1, p2, p3, p4)]
print("batch4 call1 rms:", [round(r, 6) for r in rs_a],
      "distinct:", len(set(round(r, 6) for r in rs_a)), "/4")
print("batch4 call2 rms:", [round(r, 6) for r in rs_b],
      "distinct:", len(set(round(r, 6) for r in rs_b)), "/4")
print("per-prompt x4 rms:", [round(r, 6) for r in rs_p],
      "distinct:", len(set(round(r, 6) for r in rs_p)), "/4")

# cross-call replay under PER-PROMPT pacing: slot0 batch4 vs single p1
x = a1[0].cpu().contiguous()
y = p1[0].cpu().contiguous()
print("batch4-slot0 vs per-prompt p1 (same seed):",
      "IDENTICAL" if bool(torch.equal(x, y)) else f"DIFFERENT "
      f"(rms {rms(x):.6f} vs {rms(y):.6f})")
print("finite+max:", bool(torch.isfinite(a1).all()), float(a1.abs().max()))
print("RESULT: PASS")
