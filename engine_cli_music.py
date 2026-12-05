"""engine_cli_music — resident MUSIC engine host (SA3 small-music, torch/MPS).

Same JSONL protocol as engine_cli.py / engine_cli_moss.py so
engine_client.py drives all backends:
  stdin  = JSONL jobs  {"prompt","duration","seed","seeds","steps",
                        "cfg_scale","n","device","out_dir","cmd"}
           cmd=quit ends the process.
  stdout = JSONL events {event: ready|state|clip|error|done}

Backend: stabilityai/stable-audio-3-small-music — the DEDICATED music
checkpoint (NOT small-sfx with tweaked defaults; that approach was
reverted 2026-12-04). Every default traces to
docs/music_probe_findings.md (m1, 2026-12-04, commit fa5b19c):
  steps 25 default (8/25/50 = 0.5/1.2/2.2 s @30 s; 25 is the
  quality/speed knee), cfg 1.0 default (3.0 optional — this ckpt does
  NOT clip like small-sfx: 0.154% vs 0.180% of samples at the clamp),
  44.1 kHz stereo (model_config.json sample_rate/audio_channels),
  hard cap 120 s (sample_size 5,292,032 / 44,100 = 120.0 s exact —
  the config's seconds_total max_val 384 is a feature clamp, not the
  ckpt limit), seed mode A (shared seed + batched N: the library draws
  N DISTINCT noises from ONE seed when batched, pair-RMS diffs
  0.19-0.42 — measured).
  AE bundle: 244 pretransform.* keys inside model.safetensors — the
  load_autoencoder bundle-preferred path fires; the standalone SAME-S
  fallback exists but should never run for this ckpt.

Import order (m1 §11, VERIFIED): torch -> torchaudio -> stable_audio_3.
Never StableAudioModel.from_pretrained on MPS: it forces model_half=False
when CUDA is absent — build via load_diffusion_cond(model_half=True) +
explicit .to(torch.float16) like engine_cli.py does.

Output: music_{seed}_{i:02d}_{tag}.wav, 44.1 kHz stereo (PCM_F 32-bit
float via torchaudio — same writer engine_cli.py uses; audio_utils'
read_wav_mono/read_wav_channels both decode tag-3 float).
"""
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config  # repo config: SEED_SPACE + MUSIC_* (pure stdlib, no torch)


def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def _repo_dir():
    """Root dir of the small-music HF cache repo, or None."""
    hub = os.path.expanduser("~/.cache/huggingface/hub")
    repo = os.path.join(hub, "models--stabilityai--stable-audio-3-small-music")
    return repo if os.path.isdir(repo) else None


def _find_files():
    """Walk the small-music cache dir; return dict of wanted filenames.

    Returns {filename: (path, size_bytes)} — realpath-resolved (the
    snapshot entries are symlinks into blobs/; 0-byte .link pointers
    are not weights). Mirrors probe_music.py::find_repo_files.
    """
    repo = _repo_dir()
    found = {}
    if repo is None:
        return found
    for root, _d, files in os.walk(repo):
        for want in ("model.safetensors", "model_config.json"):
            if want in files and want not in found:
                p = os.path.realpath(os.path.join(root, want))
                if os.path.isfile(p):
                    found[want] = (p, os.path.getsize(p))
    return found


def _local_t5_dir():
    """Local t5gemma-b-b-ul2 snapshot dir (complete = encoder weights +
    tokenizer), or None. The small-music repo bundles the conditioner
    under its snapshots dir — everything needed loads offline from
    there (m1 §8: offline load + generate proven twice, exit 0).
    Adapted from engine_cli.py::_local_t5_dir for the SMALL-MUSIC repo.
    """
    repo = _repo_dir()
    if repo is None:
        return None
    snaps = os.path.join(repo, "snapshots")
    if not os.path.isdir(snaps):
        return None
    for rev in sorted(os.listdir(snaps)):
        d = os.path.join(snaps, rev, "t5gemma-b-b-ul2")
        if (os.path.isfile(os.path.join(d, "model.safetensors"))
                and os.path.isfile(os.path.join(d, "tokenizer.json"))):
            return d
    return None


def load_model(dev):
    """Bundle-preferred load — same shape as engine_cli.load_model,
    pointed at the small-music snapshot."""
    import torch
    import torchaudio  # noqa: F401  (import order matters: torch first)
    from stable_audio_3.loading_utils import load_autoencoder, load_diffusion_cond
    from stable_audio_3 import StableAudioModel

    files = _find_files()
    if "model_config.json" not in files or "model.safetensors" not in files:
        raise FileNotFoundError(
            "small-music weights missing from HF cache — run "
            "scripts/dl_music_weights.py first (see docs/music_probe_findings.md)")
    # 0-byte .link pointers are not weights; the real ckpt is ~2.2 GB
    # (m1: 2,270,384,940 B). The t5gemma component is ~1.2 GB.
    if files["model.safetensors"][1] < 2_000_000_000:
        raise FileNotFoundError(
            f"small-music model.safetensors too small "
            f"({files['model.safetensors'][1]} B) — placeholder/.link?")
    with open(files["model_config.json"][0]) as f:
        cfg = json.load(f)
    # Offline hardening (m1 §8, VERIFIED twice): the conditioner config
    # carries the HUB identity (repo_id + subfolder) and model_path
    # WINS over repo_id (conditioners.py:180 load_from chain) — pop
    # subfolder or it re-nests under a local path. Falls back to hub
    # behavior only if the local dir is genuinely absent.
    t5 = _local_t5_dir()
    if t5:
        for info in (cfg.get("model", {}).get("conditioning", {})
                     .get("configs", [])):
            if info.get("type") == "t5gemma":
                info["config"]["model_path"] = t5
                info["config"].pop("subfolder", None)
    try:
        # AE bundle-preferred: 244 pretransform.* keys live inside the
        # ckpt itself (m1 §3) — the standalone SAME-S fallback below
        # never fires for this ckpt but mirrors engine_cli's shape.
        load_autoencoder(files["model_config.json"][0],
                         files["model.safetensors"][0], device=dev)
    except Exception:
        same = os.path.join(os.path.expanduser("~/.cache/huggingface/hub"),
                            "models--stabilityai--SAME-S")
        sf = {}
        for root, _d, fnames in os.walk(same):
            for want in ("model.safetensors", "model_config.json"):
                if want in fnames and want not in sf:
                    p = os.path.realpath(os.path.join(root, want))
                    if os.path.isfile(p):
                        sf[want] = p
        if len(sf) < 2:
            raise
        load_autoencoder(sf["model_config.json"],
                         sf["model.safetensors"], device=dev)
    diff = load_diffusion_cond(cfg, files["model.safetensors"][0],
                               device=dev, model_half=True)
    if os.environ.get("NO_F16") != "1":
        diff = diff.to(torch.float16)
    return StableAudioModel(diff, cfg, dev, True)


def run_job(model, job, ta, rms, read_wav_mono):
    prompt = (job.get("prompt") or "").strip()
    if not prompt:
        emit({"event": "error", "detail": "empty prompt"})
        return
    n = max(1, int(job.get("n", 1)))
    seeds = job.get("seeds")
    if not isinstance(seeds, list) or not seeds:
        seed0 = int(job.get("seed", 42))
        seeds = [seed0] * n
    seeds = [int(s) for s in seeds[:n]]
    while len(seeds) < n:
        # same ladder config.seed_for uses for mode B, so a short list
        # from an older client still gets the consistent seed set
        seeds.append((seeds[0] + 1000 * len(seeds)) % config.SEED_SPACE)
    # hard cap at the model's REAL max: sample_size 5,292,032 / 44,100
    # = 120.0 s (m1 §2). The config's seconds_total max_val 384 is a
    # fourier-feature clamp, NOT the ckpt limit.
    dur = min(float(job.get("duration", config.MUSIC_DEFAULT_SECONDS)),
              config.MUSIC_MAX_SECONDS)
    steps = int(job.get("steps", config.MUSIC_STEPS_DEFAULT))
    cfg_scale = float(job.get("cfg_scale", config.MUSIC_CFG_DEFAULT))
    out_dir = job.get("out_dir") or os.getcwd()
    os.makedirs(out_dir, exist_ok=True)
    emit({"event": "state", "state": "generating",
          "detail": f"{prompt!r} x{n} @ {dur:g}s steps={steps} "
                    f"seed={seeds[0]} (music)"})

    # Mode A with n>1 MUST be ONE batched call (m1 §9, VERIFIED): the
    # library draws N DISTINCT noises from a single seed when batched
    # (pair-RMS diffs 0.19-0.42, never duplicates); sequential
    # batch_size=1 calls at the same seed redraw the SAME noise
    # (small-sfx precedent: runs 2/3 torch.equal True) — that either
    # collides on disk or trips the duplicate guard for the whole batch.
    if n > 1 and len(set(seeds)) == 1:
        emit({"event": "state", "state": "generating",
              "detail": f"batch {n}x one-seed @ {dur:g}s steps={steps}"})
        out = model.generate(prompt=[prompt] * n, duration=dur, steps=steps,
                             cfg_scale=cfg_scale, seed=seeds[0],
                             batch_size=n)
        takes = [out[i] for i in range(n)]
    else:
        takes = []
        for i in range(n):
            emit({"event": "state", "state": "generating",
                  "detail": f"variant {i + 1}/{n}…"})
            o = model.generate(prompt=prompt, duration=dur, steps=steps,
                               cfg_scale=cfg_scale, seed=seeds[i],
                               batch_size=1)
            takes.append(o[0])

    clips = []
    for i, take in enumerate(takes):
        # variant index goes into BOTH the hash and the filename: mode A
        # shares one seed, so seed+prompt alone collide across variants.
        # dur/steps/cfg ride in the tag too (2026-12-05 collision fix).
        tag = hashlib.sha256(
            f"{prompt}|{seeds[i]}|{i}|{dur:g}|{steps}|{cfg_scale:g}"
            .encode()).hexdigest()[:12]
        path = os.path.join(out_dir, f"music_{seeds[i]}_{i:02d}_{tag}.wav")
        x = take.detach().cpu().contiguous()
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if x.ndim == 2 and x.shape[0] > x.shape[1] and x.shape[1] in (1, 2):
            x = x.permute(1, 0)
        # m1 §11: always os.makedirs before saving (done above);
        # 44.1 kHz stereo via config.MUSIC_SAMPLE_RATE (model_config.json)
        ta.save(path, x, sample_rate=config.MUSIC_SAMPLE_RATE,
                encoding="PCM_F", bits_per_sample=32)
        mr, _ = read_wav_mono(path)
        clips.append((path, rms(mr)))
    rms_vals = [c[1] for c in clips]
    unique = len(rms_vals) == len(set(rms_vals))
    for path, rr in clips:
        guarded = bool(rr < 1e-4 or (n > 1 and not unique))
        emit({"event": "clip", "path": path, "rms": rr, "guarded": guarded})
    emit({"event": "done"})


def main():
    if os.environ.get("TORCH_ALLOW_F16_REDUCTION") in ("", None):
        os.environ["TORCH_ALLOW_F16_REDUCTION"] = "0"
    import torch
    import torchaudio as ta
    from audio_utils import rms, read_wav_mono

    dev = "mps"
    if not torch.backends.mps.is_available():
        dev = "cpu"
    emit({"event": "state", "state": "loading",
          "detail": f"loading MUSIC engine on {dev}"})
    try:
        model = load_model(dev)
    except Exception as e:
        emit({"event": "error", "detail": f"MUSIC engine load failed: {e!r}"})
        return 2
    emit({"event": "ready", "detail": "MUSIC ready (small-music, 44.1 kHz stereo)"})

    # First job may arrive as a single JSON blob (legacy one-shot) OR JSONL.
    # After ready we read line-by-line.
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            job = json.loads(line)
        except ValueError:
            emit({"event": "error", "detail": "bad json job"})
            continue
        if job.get("cmd") == "quit":
            return 0
        try:
            run_job(model, job, ta, rms, read_wav_mono)
        except Exception as e:
            emit({"event": "error", "detail": f"generate failed: {e!r}"})
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        emit({"event": "error", "detail": f"{type(e).__name__}: {e}"})
        sys.exit(1)