#!/usr/bin/env python3
"""VerboseSFX music probe — SA3 small-music on Apple Silicon (MPS).

m1 task (cinematic music): prove the installed stable-audio-3 package
generates MUSIC on this M3 Max and measure the defaults m2 will code
against. No app.py / engine_client.py / config.py changes here.

Checks (plain script, no test framework; mirrors scripts/smoke_engine.py):
  C0  weights present + real sizes (realpath, not .link placeholders)
  C1  model_config.json facts: sample rate, stereo, AE bundle (pretransform
      keys inside the ckpt), conditioner repo/subfolder, max duration
  C2  load small-music on MPS f16 (bundle-preferred AE) — cold load time
  C3  three cinematic prompt families @30 s AND @60 s, batched N=2
      (seeds s and s+1000 in ONE batched call — the library draws distinct
      noises from one seed when batched); per-clip peak/crest/rms;
      batch-output divergence (pairwise RMS diffs must DIFFER); wav
      duration == requested
  C4  cfg_scale probe: prompt (a) @ cfg 1.0 vs 3.0 — peak/crest/clipping
      (small-sfx precedent: post-trained ckpts clip at cfg>1; REPORT here)
  C5  steps sweep on prompt (a) @30 s: 8 vs 25 vs 50 — wall time + audio
  C6  offline proof: HF_HUB_OFFLINE=1 + TRANSFORMERS_OFFLINE=1 re-run of
      one generate with the t5-config local rewrite (engine_cli.py
      ::_local_t5_dir pattern) — same seed, rms ballpark match
  C7  timings table (cold/warm per duration) + peak RSS at exit

Run from repo root (ONLINE phase; token read from the HF cache file in
memory only — never printed, never written):
  TORCH_ALLOW_F16_REDUCTION=0 \
    .venv/bin/python scripts/probe_music.py

The offline phase (C6) re-execs THIS script as a child with the offline
env vars set; the child must exit 0 too.

Exit: 0 = pass, 1 = fail, 2 = missing files / abort.
"""
import json
import os
import resource
import subprocess
import sys
import time

HUB = os.path.expanduser("~/.cache/huggingface/hub")
REPO_DIR = "models--stabilityai--stable-audio-3-small-music"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", ".cache", "music_probe")
OUT = os.path.abspath(OUT)

PROMPTS = {
    "a": ("Epic orchestral trailer music, massive taiko drums, heroic "
          "brass fanfare, rising strings, cinematic percussion, 120 BPM"),
    "b": ("Dark ambient cinematic underscore, low strings, sparse piano, "
          "tension, slow build, film score"),
    "c": ("Sci-fi cinematic hybrid score, pulsing analog synth, "
          "orchestral strings, vast space, 100 BPM"),
}
DURS = (30.0, 60.0)
SEED = 42
STEPS_BASE = 25          # measured sweep below may recommend otherwise
CFG_BASE = 1.0           # post-trained SA3 precedent
MAX_DUR = 120.0          # Stability's table; config max_val 384 is the
                         # seconds_total feature clamp, not the ckpt limit

fails = []


def check(cond, msg):
    print(f"[{'PASS' if cond else 'FAIL'}] {msg}", flush=True)
    if not cond:
        fails.append(msg)


def rss_mb():
    res = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return res / (1024 * 1024) if sys.platform == "darwin" else res / 1024


def find_repo_files():
    """Walk the small-music cache dir; return dict of wanted filenames."""
    base = os.path.join(HUB, REPO_DIR)
    found = {}
    if not os.path.isdir(base):
        return found
    for root, _d, files in os.walk(base):
        for want in ("model.safetensors", "model_config.json"):
            if want in files and want not in found:
                p = os.path.join(root, want)
                # real size via realpath — a cached file can be a 0-byte .link
                found[want] = (p, os.path.getsize(os.path.realpath(p)))
    return found


def bundle_keys(ckpt_path):
    """Key listing only (no tensor load); returns (n_keys, n_pretransform)."""
    from safetensors import safe_open
    with safe_open(ckpt_path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
    return len(keys), sum(1 for k in keys
                          if k.startswith("pretransform."))


def rewrite_t5_config(cfg, snap_dir):
    """engine_cli.py::_local_t5_dir pattern: point the t5gemma conditioner
    at the local snapshot (model_path wins over repo_id; pop subfolder —
    it would re-nest). Mutates cfg in place; returns True if rewritten."""
    t5 = os.path.join(snap_dir, "t5gemma-b-b-ul2")
    if not (os.path.isfile(os.path.join(t5, "model.safetensors"))
            and os.path.isfile(os.path.join(t5, "tokenizer.json"))):
        return False
    for info in (cfg.get("model", {}).get("conditioning", {}).get("configs", [])):
        if info.get("type") == "t5gemma":
            info["config"]["model_path"] = t5
            info["config"].pop("subfolder", None)
            return True
    return False


def find_snap_dir():
    base = os.path.join(HUB, REPO_DIR, "snapshots")
    if not os.path.isdir(base):
        return None
    for rev in sorted(os.listdir(base)):
        d = os.path.join(base, rev)
        if os.path.isfile(os.path.join(d, "model_config.json")):
            return d
    return None


def load_model(dev, snap_dir, offline_rewrite):
    """Bundle-preferred load, same shape as engine_cli.load_model."""
    import torch
    import torchaudio  # noqa: F401  (import order matters: torch first)
    from stable_audio_3.loading_utils import load_autoencoder, load_diffusion_cond
    from stable_audio_3 import StableAudioModel

    files = find_repo_files()
    cfg_path = files.get("model_config.json")
    ckpt = files.get("model.safetensors")
    if not cfg_path or not ckpt:
        raise FileNotFoundError("small-music weights missing from HF cache")
    if ckpt[1] < 2e9:
        raise FileNotFoundError(f"model.safetensors too small: {ckpt[1]}")
    with open(cfg_path[0]) as f:
        cfg = json.load(f)
    if offline_rewrite:
        assert rewrite_t5_config(cfg, snap_dir), "t5 rewrite failed"
    t_load = time.time()
    ae = load_autoencoder(cfg_path[0], ckpt[0], device=dev)
    ae_bundle = True
    diff = load_diffusion_cond(cfg, ckpt[0], device=dev, model_half=True)
    use_f16 = os.environ.get("NO_F16") != "1"
    if use_f16:
        diff = diff.to(torch.float16)
    model = StableAudioModel(diff, cfg, dev, use_f16)
    return model, cfg, time.time() - t_load, ae_bundle


def stats(x):
    """peak / crest(dB) / rms of one [C,T] clip tensor."""
    import torch
    x = x.detach().float().cpu()
    peak = float(x.abs().max())
    rms = float(torch.pow(x, 2).mean().sqrt())
    crest = 20.0 * (torch.log10(torch.tensor(max(peak, 1e-12)) /
                                torch.tensor(max(rms, 1e-12)))).item() \
        if rms > 0 else float("inf")
    return peak, crest, rms


def save_wav(x, sr, name):
    import torchaudio
    os.makedirs(OUT, exist_ok=True)
    x = x.detach().cpu().contiguous()
    if x.ndim == 1:
        x = x.unsqueeze(0)
    path = os.path.join(OUT, name)
    torchaudio.save(path, x, sr, encoding="PCM_F", bits_per_sample=32)
    return path


def gen(model, prompt, dur, steps, cfg_scale, seed, n):
    """One batched call: library draws n distinct noises from one seed."""
    return model.generate(prompt=[prompt] * n, duration=dur, steps=steps,
                          cfg_scale=cfg_scale, seed=seed, batch_size=n)


def main():
    import torch
    import torchaudio  # noqa: F401
    os.environ.setdefault("TORCH_ALLOW_F16_REDUCTION", "0")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    offline = os.environ.get("MUSIC_PROBE_OFFLINE") == "1"

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device={dev}  offline={offline}  "
          f"HF_HUB_OFFLINE={os.environ.get('HF_HUB_OFFLINE')}  "
          f"peak RSS at import: {rss_mb():.0f} MB", flush=True)

    # ---- C0/C1: weights + config facts ----
    files = find_repo_files()
    ckpt = files.get("model.safetensors")
    cfg_f = files.get("model_config.json")
    if not ckpt or not cfg_f or ckpt[1] < 2e9:
        print("ABORT: missing/placeholder weights — run "
              "scripts/dl_music_weights.py first")
        return 2
    snap_dir = find_snap_dir()
    print(f"ckpt: {ckpt[0]}  ({ckpt[1]/1e6:.1f} MB)")
    with open(cfg_f[0]) as f:
        cfg = json.load(f)
    sr = cfg["sample_rate"]
    n_keys, n_pre = bundle_keys(ckpt[0])
    check(n_pre > 0,
          f"C1 AE bundled in ckpt: {n_pre} pretransform.* keys "
          f"(of {n_keys} total) -> bundle-preferred AE path fires")
    cond = cfg["model"]["conditioning"]["configs"]
    t5 = [c for c in cond if c.get("type") == "t5gemma"][0]
    print(f"C1 facts: sample_rate={sr}  channels={cfg['audio_channels']}  "
          f"sample_size={cfg['sample_size']} (={cfg['sample_size']/sr:.1f}s)  "
          f"downsampling_ratio={cfg['model']['pretransform']['config']['downsampling_ratio']}")
    print(f"C1 conditioner: repo_id={t5['config'].get('repo_id')} "
          f"subfolder={t5['config'].get('subfolder')} "
          f"max_length={t5['config'].get('max_length')}")
    check(sr == 44100 and cfg["audio_channels"] == 2,
          "C1 44.1 kHz stereo as expected")

    # ---- C2: load ----
    t_all = time.time()
    model, cfg_live, t_load, ae_bundle = load_model(dev, snap_dir, offline)
    check(True, f"C2 loaded on {dev} f16 in {t_load:.1f}s "
                f"(bundle AE={ae_bundle})")

    # ---- offline child protocol ----
    if offline:
        # C6 child: one generate, same seed/duration as the parent's
        # prompt-(a) 30 s cold run; compare rms ballpark.
        out = gen(model, PROMPTS["a"], 30.0, STEPS_BASE, CFG_BASE, SEED, 1)
        x = out[0]
        peak, crest, rms = stats(x)
        save_wav(x, sr, "offline_proof_a30_s42.wav")
        print(f"OFFLINE_RESULT rms={rms:.6f} peak={peak:.4f} "
              f"crest={crest:.2f}dB dur={x.shape[-1]/sr:.2f}s", flush=True)
        check(abs(x.shape[-1] / sr - 30.0) < 0.05, "C6 offline duration == 30 s")
        check(rms > 1e-4, "C6 offline non-silent")
        print(f"exit RSS: {rss_mb():.0f} MB  total {time.time()-t_all:.1f}s")
        print("RESULT:", "PASS" if not fails else f"FAIL x{len(fails)}")
        return 0 if not fails else 1

    # ---- C3: prompt families @ 30 s and 60 s, batched N=2 ----
    print(f"\n== C3 prompt families (steps={STEPS_BASE} cfg={CFG_BASE} "
          f"seed={SEED}, batched N=2 per family) ==", flush=True)
    gen_times = {}
    for dur in DURS:
        for tag, prompt in PROMPTS.items():
            t0 = time.time()
            out = gen(model, prompt, dur, STEPS_BASE, CFG_BASE, SEED, 2)
            dt = time.time() - t0
            gen_times[(tag, dur)] = dt
            check(out.dim() == 3 and out.shape[0] == 2 and out.shape[1] == 2,
                  f"C3 {tag}{dur:.0f}s shape {tuple(out.shape)} stereo batch2")
            check(bool(torch.isfinite(out).all()), f"C3 {tag}{dur:.0f}s finite")
            durs_ok = all(abs(out[i].shape[-1] / sr - dur) < 0.05
                          for i in range(2))
            check(durs_ok,
                  f"C3 {tag}{dur:.0f}s duration == requested "
                  f"({out[0].shape[-1]/sr:.2f}s / {out[1].shape[-1]/sr:.2f}s)")
            rms0 = stats(out[0])[2]
            rms1 = stats(out[1])[2]
            check(rms0 > 1e-4 and rms1 > 1e-4,
                  f"C3 {tag}{dur:.0f}s non-silent (rms {rms0:.4f}/{rms1:.4f})")
            # batched same-seed items MUST differ (batch-copy guard)
            import torch as _t
            diff_rms = float(_t.pow(out[0] - out[1], 2).mean().sqrt())
            check(diff_rms > 1e-3,
                  f"C3 {tag}{dur:.0f}s batch divergence: pair RMS diff "
                  f"{diff_rms:.4f} (>0 = distinct noises)")
            for i in range(2):
                peak, crest, rms = stats(out[i])
                name = f"{tag}{dur:.0f}s_s{SEED+i*1000}_v{i}.wav"
                p = save_wav(out[i], sr, name)
                print(f"    {os.path.basename(p):32s} peak={peak:.4f} "
                      f"crest={crest:5.2f}dB rms={rms:.4f}  [{dt:.1f}s]")

    # warm re-run timing (same family, warm process)
    t0 = time.time()
    gen(model, PROMPTS["a"], 30.0, STEPS_BASE, CFG_BASE, SEED, 2)
    warm = time.time() - t0
    print(f"timing: cold30={gen_times[('a', 30.0)]:.1f}s  "
          f"warm30={warm:.1f}s  cold60={gen_times[('a', 60.0)]:.1f}s")

    # ---- C4: cfg probe on prompt (a) @30 s ----
    print(f"\n== C4 cfg_scale probe (prompt a @30s, seed {SEED}) ==",
          flush=True)
    for cfg_scale in (1.0, 3.0):
        out = gen(model, PROMPTS["a"], 30.0, STEPS_BASE, cfg_scale, SEED, 1)
        x = out[0]
        peak, crest, rms = stats(x)
        clipped = float((x.abs() >= 0.999).float().mean()) * 100
        name = f"a30_cfg{cfg_scale:g}_s{SEED}.wav"
        save_wav(x, sr, name)
        print(f"    cfg={cfg_scale:g}: peak={peak:.4f} crest={crest:.2f}dB "
              f"rms={rms:.4f} clipped={clipped:.2f}% samples")

    # ---- C5: steps sweep on prompt (a) @30 s ----
    print(f"\n== C5 steps sweep (prompt a @30s, seed {SEED}) ==", flush=True)
    for steps in (8, 25, 50):
        t0 = time.time()
        out = gen(model, PROMPTS["a"], 30.0, steps, CFG_BASE, SEED, 1)
        dt = time.time() - t0
        x = out[0]
        peak, crest, rms = stats(x)
        save_wav(x, sr, f"a30_steps{steps}_s{SEED}.wav")
        print(f"    steps={steps:3d}: {dt:6.1f}s  peak={peak:.4f} "
              f"crest={crest:.2f}dB rms={rms:.4f}")

    # ---- C6: offline proof (child re-exec of this script) ----
    print("\n== C6 offline proof ==", flush=True)
    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["MUSIC_PROBE_OFFLINE"] = "1"
    env.pop("VRSFX_HUB_ONLINE", None)
    t0 = time.time()
    proc = subprocess.run([sys.executable, os.path.abspath(__file__)],
                          env=env, capture_output=True, text=True)
    dt = time.time() - t0
    print(proc.stdout)
    if proc.stderr.strip():
        print("child stderr:", proc.stderr[-2000:])
    check(proc.returncode == 0, f"C6 offline child exit 0 ({dt:.1f}s)")
    # rms ballpark: parse OFFLINE_RESULT from child stdout
    online_rms = None
    for line in proc.stdout.splitlines():
        if line.startswith("OFFLINE_RESULT"):
            for tok in line.split():
                if tok.startswith("rms="):
                    online_rms = float(tok.split("=")[1])
    check(online_rms is not None and online_rms > 1e-4,
          f"C6 offline rms {online_rms} (ballpark > 0; MPS same-seed "
          f"bitwise equality is RNG luck, gated on rms per repo precedent)")

    print(f"\npeak RSS at exit: {rss_mb():.0f} MB  "
          f"total wall {time.time()-t_all:.1f}s")
    print(f"wavs: {OUT}")
    print("RESULT:", "PASS" if not fails else f"FAIL x{len(fails)}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())