#!/usr/bin/env python3
"""m3 cinematic quality pass — the three m1 prompt families at 30 s,
N=4 variants each, through the REAL CLI host (engine_cli_music.py via
EngineClient — the exact path the app uses).

Deliverables:
  - .cache/music_recipes/<family>/music_*.wav  (all variants, measured)
  - best clip per family copied to .projects/library/cinematic/ with
    descriptive names (survives a .cache wipe)
  - JSON stats on stdout (rms/peak/crest/clip% per variant) for the
    recipe doc

Selection rule for "best": highest rms that stays below the clip
threshold (clip fraction at |x| >= 0.999 < 0.5%) — trailer-style prompts
run hot by nature (m1 §5), so raw loudness alone would pick the most
compressed take. Everything printed so Chad can audition and override.

Run: .venv/bin/python scripts/probe_music_recipes.py   (exit 0 = PASS)
"""
import json
import os
import shutil
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import config  # noqa: E402
import engine_client  # noqa: E402
import audio_utils as au  # noqa: E402

OUT_BASE = os.path.join(REPO, ".cache", "music_recipes")
LIB_DEST = os.path.join(REPO, ".projects", "library", "cinematic")

FAMILIES = [
    ("trailer",
     "Epic orchestral trailer music, massive taiko drums, heroic brass "
     "fanfare, rising strings, cinematic percussion, 120 BPM"),
    ("underscore",
     "Dark ambient cinematic underscore, low strings, sparse piano, "
     "tension, slow build, film score"),
    ("scifi",
     "Sci-fi cinematic hybrid score, pulsing analog synth, orchestral "
     "strings, vast space, 100 BPM"),
]
DURATION = 30.0
STEPS = 25
CFG = 1.0
N = 4
# seed ladder start: distinct per family so the three batches never share
# a noise draw (mode A semantics: one seed -> N distinct batched noises)
SEEDS = {"trailer": 42, "underscore": 1042, "scifi": 2042}


def stats(path):
    chans, dur = au.read_wav_channels(path)
    sr = au.read_sample_rate(path)
    a = np.stack([np.asarray(c, dtype=np.float64) for c in chans], axis=1)
    rms = float(np.sqrt(np.mean(a ** 2)))
    peak = float(np.max(np.abs(a)))
    crest_db = 20.0 * np.log10(peak / rms) if rms > 0 else 99.0
    clip_frac = float(np.mean(np.abs(a) >= 0.999)) * 100.0
    near_frac = float(np.mean(np.abs(a) >= 0.99)) * 100.0
    return {"dur": dur, "sr": sr, "ch": len(chans), "rms": rms,
            "peak": peak, "crest_db": crest_db,
            "clip_pct": clip_frac, "near_pct": near_frac,
            "finite": bool(np.all(np.isfinite(a)))}


def main():
    os.makedirs(OUT_BASE, exist_ok=True)
    os.makedirs(LIB_DEST, exist_ok=True)
    results = {}
    fails = []

    client = engine_client.EngineClient(device="mps", backend="music")
    events = []

    def sink(ev):
        events.append(ev)

    client.set_sink(sink)
    client.start_worker()

    for fam, prompt in FAMILIES:
        out_dir = os.path.join(OUT_BASE, fam)
        os.makedirs(out_dir, exist_ok=True)
        print(f"\n=== family {fam!r} @ {DURATION:g}s steps={STEPS} "
              f"cfg={CFG} n={N} seed={SEEDS[fam]} ===")
        events.clear()
        t0 = time.time()
        client.enqueue({
            "item_id": 1,
            "prompt": prompt,
            "dur": DURATION,
            "steps": STEPS,
            "n": N,
            "seed": SEEDS[fam],
            "seeds": [SEEDS[fam]] * N,   # mode A: one seed, batched
            "cfg_scale": CFG,
            "out_dir": out_dir,
        })
        done = False
        clips = []
        errors = []
        while time.time() - t0 < 600:
            time.sleep(0.2)
            for ev in events:
                if ev[0] == "clip":
                    clips.append({"path": ev[2], "rms": ev[3],
                                  "guarded": ev[4]})
                elif ev[0] == "error":
                    errors.append(ev[4] if len(ev) > 4 else str(ev))
                elif ev[0] == "status" and ev[4] == "done":
                    done = True
            if done or errors:
                break
        wall = time.time() - t0
        print(f"  wall {wall:.2f}s  clips {len(clips)}  errors {errors}")
        if errors:
            fails.append(f"{fam}: engine errors {errors}")
            results[fam] = {"error": errors}
            continue
        if len(clips) != N:
            fails.append(f"{fam}: expected {N} clips, got {len(clips)}")

        fam_stats = []
        for c in clips:
            s = stats(c["path"])
            s["guarded"] = c["guarded"]
            fam_stats.append(s)
            print(f"  {os.path.basename(c['path'])}: "
                  f"dur {s['dur']:.3f}s sr {s['sr']} ch {s['ch']} "
                  f"rms {s['rms']:.4f} peak {s['peak']:.4f} "
                  f"crest {s['crest_db']:.1f} dB "
                  f"clip@0.999 {s['clip_pct']:.3f}% "
                  f"near@0.99 {s['near_pct']:.3f}% "
                  f"finite={s['finite']} guarded={s['guarded']}")
        results[fam] = {"prompt": prompt, "wall_s": wall,
                        "clips": fam_stats}

        # per-family checks
        if any(s["guarded"] for s in fam_stats):
            fails.append(f"{fam}: guarded clip in batch")
        if not all(s["finite"] for s in fam_stats):
            fails.append(f"{fam}: non-finite clip")
        if not all(abs(s["dur"] - DURATION) < 0.05 for s in fam_stats):
            fails.append(f"{fam}: duration mismatch")
        if not all(s["sr"] == 44100 and s["ch"] == 2 for s in fam_stats):
            fails.append(f"{fam}: sr/channels mismatch")
        # distinctness: every pair's rms must differ (batched mode A)
        rms_set = {round(s["rms"], 6) for s in fam_stats}
        if len(rms_set) != N:
            fails.append(f"{fam}: duplicate rms in batch — {rms_set}")

        # best = highest rms among clips with clip_pct < 0.5
        eligible = [s for s in fam_stats if s["clip_pct"] < 0.5]
        best = max(eligible or fam_stats, key=lambda s: s["rms"])
        best_path = next(c["path"] for c in clips
                         if abs(stats(c["path"])["rms"]
                                - best["rms"]) < 1e-9)
        stem = {
            "trailer": "trailer_epic_taiko_brass_120bpm",
            "underscore": "underscore_dark_ambient_tension",
            "scifi": "scifi_hybrid_synth_orchestral_100bpm",
        }[fam]
        lib_path = os.path.join(LIB_DEST, f"{stem}.wav")
        shutil.copy2(best_path, lib_path)
        print(f"  BEST -> {lib_path} "
              f"(rms {best['rms']:.4f}, crest {best['crest_db']:.1f} dB, "
              f"clip {best['clip_pct']:.3f}%)")
        results[fam]["best"] = {"path": lib_path,
                                "source": best_path, **best}

    client.stop()

    out_json = os.path.join(OUT_BASE, "recipe_stats.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nstats json: {out_json}")
    print(f"library dir: {LIB_DEST}")
    for fam in results:
        b = results[fam].get("best")
        if b:
            print(f"  {fam}: {os.path.basename(b['path'])} "
                  f"rms {b['rms']:.4f} peak {b['peak']:.4f} "
                  f"crest {b['crest_db']:.1f} dB clip {b['clip_pct']:.3f}%")

    if fails:
        print(f"\n{len(fails)} CHECK(S) FAILED: {fails}")
        return 1
    print("\nRECIPE PASS — 3 families x 4 variants, all checks green")
    return 0


if __name__ == "__main__":
    sys.exit(main())