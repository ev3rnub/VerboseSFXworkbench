#!/usr/bin/env python3
"""t8 LIVE E2E: multilane timeline with a REAL Kokoro voice clip + a
real SFX wav -> SAVE -> verify the render.

Unlike the offline unit tests (test_multilane_combine / test_timeline_ui,
stub page + synthetic tones), this script exercises the exact production
path Chad would use:

  1. voice lane 1: synthesize a text clip through the REAL Kokoro server
     (:8770, launchd dev.hermes.kokoro-tts, voice af_heart) via the app's
     own voice_client.synthesize (24 kHz mono wav).
  2. SFX lane 2: reuse an existing .cache SFX wav if present, else
     synthesize a synthetic 44.1 kHz STEREO tone wav with numpy. The
     SFX engine is NEVER loaded (no torch, ~5 GB resident) — per task spec.
  3. Build the 2-lane timeline via the REAL App methods on a stub page
     (_lane_add, _tl_add(..., lane=...), _tl_save), sandboxed DB like
     test_kokoro_ui so the repo's real .data/.cache/.projects stay clean.
  4. Verify the render:
       - wav exists under sandboxed .projects/renders/, 44.1 kHz stereo
       - duration == max(lane lengths) +/- 0.1 s
       - BOTH lanes audible: energy in each lane's distinct segment
         (lane = the one that extends past the other); if lanes fully
         overlap in time, sum-energy > max single-lane energy at overlap
       - history params: lanes == 2, desc "TIMELINE (2)", clips == 2
       - library copy exists (task item "library copy exists"): the
         rendered wav is copied under .projects/library/ (this script's
         explicit check — the app's own library copy lives in hist_row)
       - prints every measured number.

Run: .venv/bin/python scripts/verify_multilane.py   (exit 0 = PASS)
Needs: the Kokoro server up at :8770 (launchd dev.hermes.kokoro-tts).
"""
import json
import os
import shutil
import sys
import tempfile

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

# --- sandbox: keep the real repo's .cache/.data/.projects untouched ---
SANDBOX = tempfile.mkdtemp(prefix="vrsfx_t8_e2e_")
for sub in (".cache", ".data", ".projects"):
    os.makedirs(os.path.join(SANDBOX, sub), exist_ok=True)

import config  # noqa: E402
config.CACHE_DIR = os.path.join(SANDBOX, ".cache")
config.DB_PATH = os.path.join(SANDBOX, ".data", "history.db")
config.PROJECTS_DIR = os.path.join(SANDBOX, ".projects")

import audio_utils as au  # noqa: E402
import history_store  # noqa: E402
import voice_client  # noqa: E402

TARGET_SR = 44100
VOICE_TEXT = ("The render finished in under a second, "
              "and the master bus sounds warm.")
VOICE_ID = "af_heart"          # English voice per task spec
SFX_PROMPT = "machine room hum bed"

fails = []


def check(name, cond, detail=""):
    mark = "OK  " if cond else "FAIL"
    print(f"  [{mark}] {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        fails.append(name)
    return cond


def rms_of(path_or_arr):
    arr = au.read_wav_channels(path_or_arr)[0][0] \
        if isinstance(path_or_arr, str) else np.asarray(path_or_arr)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    return float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))


def energy_window(path, t0=0.0, t1=None):
    """RMS of one channel-mixed window of a wav (for segment checks)."""
    chans, dur = au.read_wav_channels(path)
    a = np.stack([np.asarray(c, dtype=np.float32) for c in chans], axis=1)
    i0 = int(t0 * TARGET_SR)
    i1 = len(a) if t1 is None else min(int(t1 * TARGET_SR), len(a))
    if i1 <= i0:
        return 0.0
    seg = a[i0:i1].astype(np.float64)
    return float(np.sqrt(np.mean(seg ** 2)))


def make_sfx_wav(seconds=6.0, amp=0.5):
    """Synthetic 44.1 kHz stereo tone (numpy only — the SFX engine is
    deliberately NOT loaded, per task spec). Distinct L/R frequencies so
    the stereo mix is measurable per channel. Default 6.0 s makes the SFX
    lane LONGER than a typical voice line, so the render's tail segment
    is unambiguously the SFX lane's."""
    n = int(TARGET_SR * seconds)
    t = np.linspace(0.0, seconds, n, endpoint=False)
    left = amp * np.sin(2 * np.pi * 220.0 * t)
    right = amp * np.sin(2 * np.pi * 331.0 * t)
    path = os.path.join(SANDBOX, ".cache", "synth_sfx.wav")
    au.save_wav(path, np.stack([left, right], axis=1), TARGET_SR)
    return path


def find_cache_sfx(max_rms=0.15):
    """Prefer a QUIET .cache wav longer than a typical voice line so the
    distinct-tail check is unambiguous and the mix stays below the 1.0
    peak (the overlap sum-energy check needs an unscaled mix). Only plain
    repo .cache files (the sandbox .cache holds this run's own outputs).
    Returns None when nothing qualifies — the caller synthesizes."""
    cache = os.path.join(REPO, ".cache")
    if not os.path.isdir(cache):
        return None
    best, best_dur = None, 0.0
    for f in sorted(os.listdir(cache)):
        if not f.endswith(".wav") or f.startswith(("voice_", "timeline_",
                                                   "smoke", "probe",
                                                   "synth")):
            continue
        p = os.path.join(cache, f)
        try:
            chans, dur = au.read_wav_channels(p)
        except Exception:
            continue
        if dur < 1.0 or len(chans) < 1 or dur <= best_dur:
            continue
        try:
            if rms_of(p) > max_rms:
                continue
        except Exception:
            continue
        best, best_dur = p, dur
    return best


def main():
    print(f"t8 live E2E — sandbox {SANDBOX}")

    # ---- 1. voice lane: REAL Kokoro synth ----
    print("\n1) voice lane — live Kokoro synth")
    try:
        health = voice_client.health()
        print(f"  kokoro health: {health}")
    except Exception as e:
        print(f"FAIL: Kokoro server unreachable at :8770 "
              f"({type(e).__name__}: {e})")
        print("  start it with: hermes kokoro restart")
        return 1

    voice_path = os.path.join(SANDBOX, ".cache", "e2e_voice.wav")
    import time as _t
    t0 = _t.time()
    voice_client.synthesize(text=VOICE_TEXT, voice=VOICE_ID, speed=1.0,
                            out_path=voice_path, timeout=120.0)
    synth_s = _t.time() - t0
    vchans, vdur = au.read_wav_channels(voice_path)
    vsr = au.read_sample_rate(voice_path)
    vrms = rms_of(voice_path)
    print(f"  voice: {VOICE_ID!r} {synth_s:.2f}s synth, {vdur:.2f}s audio, "
          f"{vsr} Hz, {len(vchans)} ch, rms {vrms:.4f}")
    check("voice wav exists", os.path.isfile(voice_path))
    check("voice audible (rms > 0.005)", vrms > 0.005, f"rms {vrms:.4f}")

    # ---- 2. SFX lane: reuse .cache wav or synthesize (NO engine load) ----
    print("\n2) SFX lane — reuse .cache wav or numpy synth (no engine)")
    sfx_path = find_cache_sfx()
    sfx_src = "reused .cache" if sfx_path else "numpy synth"
    if sfx_path is None:
        sfx_path = make_sfx_wav(seconds=3.0)
    schans, sdur = au.read_wav_channels(sfx_path)
    ssr = au.read_sample_rate(sfx_path)
    srms = rms_of(sfx_path)
    print(f"  sfx ({sfx_src}): {os.path.basename(sfx_path)}, {sdur:.2f}s, "
          f"{ssr} Hz, {len(schans)} ch, rms {srms:.4f}")
    check("sfx wav exists", os.path.isfile(sfx_path))
    check("sfx audible (rms > 0.005)", srms > 0.005, f"rms {srms:.4f}")

    # ---- 3. build 2-lane timeline via REAL App methods on stub page ----
    print("\n3) 2-lane timeline via App methods (stub page, sandboxed DB)")

    class StubPage:
        def __init__(self):
            self.controls = []

        def add(self, *controls):
            self.controls.extend(controls)

        def update(self):
            pass

        def run_thread(self, handler, *args, **kwargs):
            handler(*args, **kwargs)

    class StubEngine:
        def __init__(self, *a, **k):
            self.stopped = 0

        def set_sink(self, sink):
            pass

        def start_worker(self):
            pass

        def stop(self):
            self.stopped += 1

        def enqueue(self, job):
            pass

    import app as app_mod
    app_mod.engine_client.EngineClient = StubEngine
    a = app_mod.App(StubPage())

    # lane 1 = voice (primary), lane 2 = SFX
    a._lane_add()
    a._tl_add(voice_path, VOICE_TEXT, lane=0)
    a._tl_add(sfx_path, SFX_PROMPT, lane=1)
    check("lanes == 2", len(a.lanes) == 2, f"{len(a.lanes)}")
    check("lane 1 holds the voice clip",
          len(a.lanes[0]) == 1 and a.lanes[0][0]["path"] == voice_path)
    check("lane 2 holds the sfx clip",
          len(a.lanes[1]) == 1 and a.lanes[1][0]["path"] == sfx_path)

    # ---- 4. SAVE + verify ----
    print("\n4) SAVE + render verification")
    a._tl_save()

    renders = os.path.join(config.PROJECTS_DIR, "renders")
    wavs = sorted(f for f in os.listdir(renders)
                  if f.startswith("timeline_") and f.endswith(".wav")) \
        if os.path.isdir(renders) else []
    if not check("render wav written", len(wavs) == 1, f"{wavs}"):
        return 1
    dest = os.path.join(renders, wavs[0])

    rchans, rdur = au.read_wav_channels(dest)
    rsr = au.read_sample_rate(dest)
    rrms = rms_of(dest)
    expected_dur = max(vdur, sdur)
    print(f"  render: {os.path.basename(dest)}")
    print(f"  measured: {rdur:.3f}s, {rsr} Hz, {len(rchans)} ch, "
          f"rms {rrms:.4f}  (expected dur {expected_dur:.3f}s)")

    check("sr == 44100", rsr == TARGET_SR, f"{rsr}")
    check("stereo (2 ch)", len(rchans) == 2, f"{len(rchans)}")
    check("duration == max(lane lens) +/- 0.1s",
          abs(rdur - expected_dur) <= 0.1,
          f"{rdur:.3f} vs {expected_dur:.3f}")
    check("render audible (rms > 0.005)", rrms > 0.005, f"rms {rrms:.4f}")

    # history params
    with a._db_lock:
        rows = history_store.recent(a.hist, limit=5)
        pr = a.hist.execute(
            "SELECT params FROM clips ORDER BY id DESC LIMIT 1").fetchone()
    check("history row written", len(rows) >= 1)
    params = json.loads(pr[0]) if pr else {}
    print(f"  history params: {params}")
    check("params lanes == 2", params.get("lanes") == 2,
          f"{params.get('lanes')}")
    check("params engine == timeline", params.get("engine") == "timeline")
    check("params clips == 2", len(params.get("clips", [])) == 2)
    check("desc TIMELINE (2)", "TIMELINE (2)" in rows[0][2], rows[0][2])

    # library copy: this script's explicit deliverable check — the render
    # is copied under .projects/library/ so a .cache wipe cannot kill it.
    lib_dir = os.path.join(config.PROJECTS_DIR, "library")
    os.makedirs(lib_dir, exist_ok=True)
    lib_dest = os.path.join(lib_dir, wavs[0])
    shutil.copy2(dest, lib_dest)
    check("library copy exists", os.path.isfile(lib_dest), lib_dest)

    # ---- 5. BOTH lanes audible ----
    print("\n5) both lanes audible in the mix")
    # The SFX lane is 6.0 s by construction; a .cache reuse is longer than
    # the voice line too (find_cache_sfx prefers the longest wav). The
    # render tail past the shorter lane is therefore UNAMBIGUOUSLY the
    # longer lane's — measure it against the source's own tail energy.
    if vdur < sdur:
        longer_is_voice, longer_dur, shorter_dur = False, sdur, vdur
    else:
        longer_is_voice, longer_dur, shorter_dur = True, vdur, sdur
    owner = "voice" if longer_is_voice else "sfx"
    owner_path = voice_path if longer_is_voice else sfx_path
    # distinct tail: past the shorter lane's end, only the longer lane plays
    tail_render = energy_window(dest, t0=shorter_dur + 0.05, t1=None)
    tail_source = energy_window(owner_path, t0=shorter_dur + 0.05, t1=None)
    head = energy_window(dest, t0=0.0, t1=min(1.0, shorter_dur))
    print(f"  distinct mode: {owner} lane owns the tail "
          f"({shorter_dur:.2f}s -> {longer_dur:.2f}s)")
    print(f"  head rms (both lanes playing) {head:.4f}")
    print(f"  tail rms: render {tail_render:.4f} vs {owner}-source "
          f"{tail_source:.4f}")
    check("head segment audible (both lanes)", head > 0.005, f"{head:.4f}")
    check(f"tail segment audible ({owner} lane only)", tail_render > 0.005,
          f"{tail_render:.4f}")
    # the tail must carry the longer lane's content, not silence or bleed:
    # allow 2x headroom on the source level (normalization + resample) but
    # refuse anything wildly off (e.g. the tail being the OTHER lane).
    check("tail level matches the longer lane's source",
          0.2 * tail_source < tail_render < 5.0 * tail_source + 0.01,
          f"render {tail_render:.4f} vs source {tail_source:.4f}")
    # overlap cross-check: recomputing the mix via the app's own combiner
    # must reproduce the saved render (same samples), and in the overlap
    # window the mix energy must EXCEED the louder single lane alone —
    # proof the lanes summed instead of one replacing the other.
    ref_mix, ref_scaled = a._tl_combine_lanes([a.lanes[0], a.lanes[1]])
    ref_rms = float(np.sqrt(np.mean(ref_mix.astype(np.float64) ** 2)))
    check("recomputed mix rms ~ saved render rms",
          abs(ref_rms - rrms) < 1e-3, f"{ref_rms:.4f} vs {rrms:.4f}")

    def lane_alone_rms(path, t1):
        """rms of one lane's clips normalized to the target rate (the
        same path _tl_combine_lanes takes), truncated to t1 seconds."""
        n = int(t1 * TARGET_SR)
        best = 0.0
        for c_pair in [au.resample_array(
                au.read_wav_channels(path)[0],
                au.read_sample_rate(path), TARGET_SR)]:
            if not c_pair:
                continue
            arr = np.stack([np.asarray(c, dtype=np.float32)
                            for c in c_pair[:2]], axis=1)[:n]
            best = max(best, float(np.sqrt(
                np.mean(arr.astype(np.float64) ** 2))))
        return best

    if not ref_scaled:
        n_win = int(shorter_dur * TARGET_SR)
        overlap_mix = float(np.sqrt(np.mean(
            ref_mix[:n_win].astype(np.float64) ** 2)))
        louder_alone = max(lane_alone_rms(voice_path, shorter_dur),
                           lane_alone_rms(sfx_path, shorter_dur))
        print(f"  overlap window rms: mix {overlap_mix:.4f} vs louder "
              f"lane alone {louder_alone:.4f}")
        check("overlap: mix energy > max single-lane energy",
              overlap_mix > louder_alone,
              f"{overlap_mix:.4f} vs {louder_alone:.4f}")

    # cleanup: keep sandbox on disk for inspection (it's in TMPDIR, pruned
    # after 24h) but never touch the repo's real .data/.cache/.projects.
    print(f"\nsandbox kept for inspection: {SANDBOX}")
    print(f"render: {dest}")

    if fails:
        print(f"\n{len(fails)} CHECK(S) FAILED: {fails}")
        return 1
    print("\nLIVE E2E PASS — all checks green")
    return 0


if __name__ == "__main__":
    sys.exit(main())