"""engine_cli_moss — resident MOSS-SoundEffect host (MLX, no torch).

Same JSONL protocol as engine_cli.py so engine_client.py drives both:
  stdin  = JSONL jobs  {"prompt","duration","steps","cfg_scale","n",
                        "seeds","seed","negative_prompt","out_dir","cmd"}
           cmd=quit ends the process.
  stdout = JSONL events {event: ready|state|clip|error|done}

MOSS-SoundEffect v2.0 (OpenMOSS, Fudan/SII/MOSI) via moss-sfx-mlx —
a GitHub-only package (NOT on PyPI), installed in .venv:
  pip install git+https://github.com/xocialize/moss-soundeffect-mlx mlx-lm ftfy

Weights resolve via config.moss_weights_dir(): the oMLX model dir
(~/.omlx/models/mlx-community/MOSS-SoundEffect-v2.0-*) is consumed
directly — oMLX 0.8.5 has NO text-to-audio runtime, it only downloads
and stores the weights. Fallback: the hub repo (downloads on first use).

Output: 48 kHz mono (num_channels=1). Real CFG guidance works here
(default 4.0, unlike post-trained SA3 where cfg>1 clips).

Seed semantics: measured 2026-12-04 — batched same-seed items DO differ
(item0 rms 0.0793 vs item1 0.0819), but a batched item does NOT reproduce
a sequential same-seed single call (0.0793 vs 0.0816): same-seed rolls are
not bitwise-reliable across call shapes. Variants therefore ALWAYS ladder
(seed0 + i*1000), even when the UI asks for mode A — every variant is an
independent, reproducible roll; mode A's "one seed" means "ladder start".
"""
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import audio_utils
import config


def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def load_pipeline():
    from moss_sfx_mlx.pipeline_mlx import MossSoundEffectPipeline
    model_dir = config.moss_weights_dir()
    if model_dir:
        return MossSoundEffectPipeline.from_pretrained(model_dir=model_dir)
    return MossSoundEffectPipeline.from_pretrained(config.MOSS_HUB_REPO)


def _to_wav_shape(arr):
    """(1,1,N)/(B,1,N)/(1,N)/(N,) mx/numpy audio -> 1-D mono float array."""
    x = np.asarray(arr, dtype=np.float32)
    while x.ndim > 1 and x.shape[0] == 1:
        x = x[0]
    if x.ndim == 2:
        # (ch, N) with ch==1 -> mono; (N, ch) ch==1 -> mono; else take ch0
        x = x[0] if x.shape[0] <= 2 else x.reshape(-1)[:: x.shape[1]]
    return np.ascontiguousarray(x.reshape(-1), dtype=np.float32)


def _noop_progress(it):
    """progress_bar_cmd is called unconditionally by the pipeline — None
    crashes ('NoneType' not callable); an identity wrapper keeps stdout
    clean for the JSONL protocol without a progress bar."""
    return it


def run_job(pipe, job):
    prompt = (job.get("prompt") or "").strip()
    if not prompt:
        emit({"event": "error", "detail": "empty prompt"})
        return
    n = max(1, int(job.get("n", 1)))
    seeds = job.get("seeds")
    seed0 = int(seeds[0]) if isinstance(seeds, list) and seeds \
        else int(job.get("seed", 42))
    dur = min(float(job.get("duration", 5.0)), config.MOSS_MAX_SECONDS)
    steps = int(job.get("steps", config.MOSS_STEPS_DEFAULT))
    cfg_scale = float(job.get("cfg_scale", config.MOSS_CFG_DEFAULT))
    negative_prompt = job.get("negative_prompt") or ""
    out_dir = job.get("out_dir") or os.getcwd()
    os.makedirs(out_dir, exist_ok=True)
    emit({"event": "state", "state": "generating",
          "detail": f"{prompt!r} x{n} @ {dur:g}s steps={steps} "
                    f"cfg={cfg_scale:g} (MOSS/MLX)"})

    clips = []
    for i in range(n):
        emit({"event": "state", "state": "generating",
              "detail": f"variant {i + 1}/{n}…"})
        # deterministic sampler: ladder the seed per variant (see module doc)
        seed = (seed0 + 1000 * i) % config.SEED_SPACE
        audio = pipe(prompt=prompt, seconds=dur,
                     num_inference_steps=steps, cfg_scale=cfg_scale,
                     seed=seed, negative_prompt=negative_prompt,
                     progress_bar_cmd=_noop_progress)
        # dur/steps/cfg ride in the tag (2026-12-05 collision fix): the
        # same prompt+seed at a different duration used to reuse the
        # filename and clobber earlier takes on disk + in library/.
        tag = hashlib.sha256(
            f"{prompt}|{seed}|{i}|{dur:g}|{steps}|{cfg_scale:g}"
            .encode()).hexdigest()[:12]
        path = os.path.join(out_dir, f"moss_{seed}_{i:02d}_{tag}.wav")
        audio_utils.save_wav(path, _to_wav_shape(audio),
                             config.MOSS_SAMPLE_RATE)
        mr, _ = audio_utils.read_wav_mono(path)
        clips.append((path, audio_utils.rms(mr)))
    rms_vals = [c[1] for c in clips]
    unique = len(rms_vals) == len(set(rms_vals))
    for path, rr in clips:
        guarded = bool(rr < 1e-4 or (n > 1 and not unique))
        emit({"event": "clip", "path": path, "rms": rr, "guarded": guarded})
    emit({"event": "done"})


def main():
    emit({"event": "state", "state": "loading",
          "detail": "loading MOSS-SoundEffect v2.0 (MLX)…"})
    try:
        pipe = load_pipeline()
    except Exception as e:
        emit({"event": "error", "detail": f"MOSS load failed: {e!r}"})
        return 2
    emit({"event": "ready", "detail": "MOSS ready (MLX, 48 kHz mono)"})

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
            run_job(pipe, job)
        except Exception as e:
            emit({"event": "error", "detail": f"generate failed: {e!r}"})
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        emit({"event": "error", "detail": f"{type(e).__name__}: {e}"})
        sys.exit(1)