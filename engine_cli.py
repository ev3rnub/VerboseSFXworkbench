"""engine_cli — resident engine host (one process, many jobs).

Protocol:
  stdin  = JSONL jobs  {"prompt","duration","seed","seeds","steps",
                        "cfg_scale","n","out_dir","cmd"}
           cmd=quit ends the process.
  stdout = JSONL events {event: ready|state|clip|error|done}

Load the checkpoint ONCE, then generate until quit/kill.
UI process never imports torch.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config  # repo config: SEED_SPACE + SAMPLE_RATE (pure stdlib, no torch)


def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def _local_t5_dir():
    """Local t5gemma-b-b-ul2 snapshot dir (complete = encoder weights +
    tokenizer), or None. The small-sfx repo bundles the conditioner's
    T5Gemma encoder under its snapshots dir — everything needed loads
    offline from there (probed 2026-12-04: offline load 7.3 s + 1 s
    generate, zero network endpoints)."""
    snaps = os.path.join(os.path.expanduser("~/.cache/huggingface/hub"),
                         "models--stabilityai--stable-audio-3-small-sfx",
                         "snapshots")
    if not os.path.isdir(snaps):
        return None
    for rev in sorted(os.listdir(snaps)):
        d = os.path.join(snaps, rev, "t5gemma-b-b-ul2")
        if (os.path.isfile(os.path.join(d, "model.safetensors"))
                and os.path.isfile(os.path.join(d, "tokenizer.json"))):
            return d
    return None


def load_model(dev):
    import torch
    import torchaudio  # noqa: F401
    from stable_audio_3.loading_utils import load_autoencoder, load_diffusion_cond
    from stable_audio_3 import StableAudioModel

    hub = os.path.expanduser("~/.cache/huggingface/hub")
    repo = os.path.join(hub, "models--stabilityai--stable-audio-3-small-sfx")
    found = {}
    for root, _d, files in os.walk(repo):
        for want in ("model.safetensors", "model_config.json"):
            if want in files and want not in found:
                found[want] = os.path.join(root, want)
    if len(found) < 2:
        raise FileNotFoundError(
            "small-sfx ckpt missing from HF cache "
            "(stabilityai/stable-audio-3-small-sfx)")
    with open(found["model_config.json"]) as f:
        cfg = json.load(f)
    # Offline hardening (2026-12-04): the conditioner config carries the
    # HUB identity (repo_id + subfolder) and T5GemmaConditioner's default
    # model_name is a hub repo id — from_pretrained then validates against
    # huggingface.co on every cold load even when fully cached (the Little
    # Snitch prompt). model_path WINS over repo_id in the conditioner, and
    # subfolder must be popped (it would re-nest under a local path).
    # Falls back to hub behavior only if the local dir is genuinely absent.
    t5 = _local_t5_dir()
    if t5:
        for info in (cfg.get("model", {}).get("conditioning", {})
                     .get("configs", [])):
            if info.get("type") == "t5gemma":
                info["config"]["model_path"] = t5
                info["config"].pop("subfolder", None)
    try:
        load_autoencoder(found["model_config.json"],
                         found["model.safetensors"], device=dev)
    except Exception:
        same = os.path.join(hub, "models--stabilityai--SAME-S")
        sf = {}
        for root, _d, files in os.walk(same):
            for want in ("model.safetensors", "model_config.json"):
                if want in files and want not in sf:
                    sf[want] = os.path.join(root, want)
        if len(sf) < 2:
            raise
        load_autoencoder(sf["model_config.json"],
                         sf["model.safetensors"], device=dev)
    diff = load_diffusion_cond(cfg, found["model.safetensors"],
                               device=dev, model_half=True)
    if os.environ.get("NO_F16") != "1":
        diff = diff.to(torch.float16)
    return StableAudioModel(diff, cfg, dev, True)


def run_job(model, job, ta, rms, read_wav_mono):
    import hashlib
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
        # same ladder config.seed_for uses for mode B, so a short list from
        # an older client still gets the consistent seed set
        seeds.append((seeds[0] + 1000 * len(seeds)) % config.SEED_SPACE)
    dur = float(job.get("duration", 5.0))
    steps = int(job.get("steps", 8))
    cfg_scale = float(job.get("cfg_scale", 1.0))
    out_dir = job.get("out_dir") or os.getcwd()
    os.makedirs(out_dir, exist_ok=True)
    emit({"event": "state", "state": "generating",
          "detail": f"{prompt!r} x{n} @ {dur:g}s steps={steps} seed={seeds[0]}"})

    # One shared seed (mode A) + n>1: ONE batched call. The engine draws n
    # DISTINCT noises from a single seed when batched (probe N14: dup-RMS
    # 0/4, and batching is the measured fast path — batch4 1.5 s vs 2x1
    # 2.7 s). Sequential batch_size=1 calls with the same seed redraw the
    # SAME noise (runs 2/3: torch.equal True) — that either collides on
    # disk or trips the duplicate guard for the whole batch.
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
        # shares one seed, so seed+prompt alone collide across variants
        # dur/steps/cfg ride in the tag: the 2026-12-05 history bug was
        # same prompt+seed at a different duration hashing to the SAME
        # filename, and the re-roll clobbered the library copy an older
        # history row pointed at.
        tag = hashlib.sha256(
            f"{prompt}|{seeds[i]}|{i}|{dur:g}|{steps}|{cfg_scale:g}"
            .encode()).hexdigest()[:12]
        path = os.path.join(out_dir, f"sfx_{seeds[i]}_{i:02d}_{tag}.wav")
        x = take.detach().cpu().contiguous()
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if x.ndim == 2 and x.shape[0] > x.shape[1] and x.shape[1] in (1, 2):
            x = x.permute(1, 0)
        ta.save(path, x, sample_rate=config.SAMPLE_RATE,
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
          "detail": f"loading engine on {dev}"})
    try:
        model = load_model(dev)
    except Exception as e:
        emit({"event": "error", "detail": f"engine load failed: {e!r}"})
        return 2
    emit({"event": "ready", "detail": f"engine ready on {dev}"})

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
