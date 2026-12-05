#!/usr/bin/env python3
"""m3 LIVE E2E — drive the real App class with the real EngineClient /
engine_cli_music.py host, sandboxed state, REAL generate() calls.

This is the app-path proof the m3 task asks for:
  A. generate() 30 s cinematic prompt -> clip event -> PLAY card row ->
     history row (engine=sa3-small-music) -> auto title (best effort)
  B. timeline: lane add + SAVE -> .projects/renders/timeline_*.wav
  C. warm repeat: 15 s generate right after the 30 s one (host must stay
     resident -> warm wall time), then STOP -> cold-load shape check

Everything stateful is sandboxed (temp .cache/.data/.projects +
VRSFX_UI_LAYOUT), so the repo's real .data/.cache/.projects stay clean.
The engine host is the REAL one (engine_cli_music.py via EngineClient) —
that's the point.

Run: .venv/bin/python scripts/verify_music_e2e.py
exit 0 = all checks green.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --- sandbox BEFORE any repo import touches config ---
SANDBOX = tempfile.mkdtemp(prefix="vrsfx_m3_e2e_")
for sub in (".cache", ".data", ".projects"):
    os.makedirs(os.path.join(SANDBOX, sub), exist_ok=True)

sys.path.insert(0, REPO)
os.environ["VRSFX_UI_LAYOUT"] = os.path.join(SANDBOX, "ui_layout.json")

import config  # noqa: E402
config.CACHE_DIR = os.path.join(SANDBOX, ".cache")
config.DB_PATH = os.path.join(SANDBOX, ".data", "history.db")
config.PROJECTS_DIR = os.path.join(SANDBOX, ".projects")

import audio_utils as au  # noqa: E402
import history_store  # noqa: E402

TRAILER_PROMPT = ("Epic orchestral trailer music, massive taiko drums, "
                  "heroic brass fanfare, rising strings, cinematic "
                  "percussion, 120 BPM")
UNDERSCORE_PROMPT = ("Dark ambient cinematic underscore, low strings, "
                     "sparse piano, tension, slow build, film score")
SCIFI_PROMPT = ("Sci-fi cinematic hybrid score, pulsing analog synth, "
                "orchestral strings, vast space, 100 BPM")

fails = []


def check(name, cond, detail=""):
    mark = "OK  " if cond else "FAIL"
    print(f"  [{mark}] {name}" + (f" — {detail}" if detail else ""),
          flush=True)
    if not cond:
        fails.append(name)
    return cond


def wait_for(fn, timeout, interval=0.25):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if fn():
            return True
        time.sleep(interval)
    return False


def rms_of(path):
    chans, _ = au.read_wav_channels(path)
    a = np.stack([np.asarray(c, dtype=np.float32) for c in chans], axis=1)
    return float(np.sqrt(np.mean(a.astype(np.float64) ** 2)))


def host_pids():
    """PIDs of resident engine_cli_music.py hosts (real measurement of
    the host-kill/respawn shape)."""
    out = subprocess.run(
        ["pgrep", "-f", "engine_cli_music.py"],
        capture_output=True, text=True).stdout.split()
    return [int(p) for p in out]


def main():
    print(f"m3 live E2E — sandbox {SANDBOX}")
    print(f"repo {REPO}")

    # ---------- 0. stub page + REAL engine client ----------
    class StubPage:
        def __init__(self):
            self.controls = []
            self.width = 1280.0
            self.height = 800.0
            self.on_resize = None
            self.on_keyboard_event = None
            self.on_disconnect = None

        def add(self, *controls):
            self.controls.extend(controls)

        def update(self):
            pass

        def run_thread(self, handler, *args, **kwargs):
            handler(*args, **kwargs)

    import app as app_mod
    # NOTE: engine_client is NOT stubbed — the real resident host runs.
    a = app_mod.App(StubPage())

    # boot hook parity: the env hook path is exercised by the UI oracle;
    # here we drive the same switch function directly.
    label = next(l for l, b in app_mod.ENGINE_LABEL_TO_ID.items()
                 if b == "music")
    check("music label exists in ENGINE_LABEL_TO_ID", label is not None,
          repr(label))
    t_switch = time.time()
    a.eng_dd.value = label
    a.switch_engine()
    switch_s = time.time() - t_switch
    check("backend == music after switch", a._backend == "music")
    check("switch kept eng_dd.value in sync", a.eng_dd.value == label)
    print(f"  switch_engine wall {switch_s:.2f}s "
          "(client rebuild + drain start, no model load yet)")

    # music knob state (what the UI shows)
    len_opts = [o.key for o in a.len_dd.options]
    steps_opts = [o.key for o in a.steps_dd.options]
    cfg_opts = [o.key for o in a.cfg_dd.options]
    check("LEN options == MUSIC_LENGTHS", len_opts == config.MUSIC_LENGTHS,
          f"{len_opts}")
    check("LEN default == 45s", a.len_dd.value == "45s", a.len_dd.value)
    check("STEPS options == (8,25,50)",
          sorted(steps_opts, key=int) == ["8", "25", "50"], f"{steps_opts}")
    check("STEPS default 25", a.steps_dd.value == "25", a.steps_dd.value)
    check("CFG options == (1.0,3.0)", sorted(cfg_opts) == ["1.0", "3.0"],
          f"{cfg_opts}")
    check("CFG default 1.0", a.cfg_dd.value == "1.0", a.cfg_dd.value)

    def drive(prompt, dur_label, timeout=300.0):
        """One generate() call through the real path. Returns dict of
        measured facts."""
        a.len_dd.value = dur_label
        a.prompt.value = prompt
        t0 = time.time()
        a.generate()
        ok = wait_for(lambda: not a._busy, timeout)
        wall = time.time() - t0
        clips = list(a.rows)
        res = {"wall": wall, "clips": len(clips), "busy_cleared": ok,
               "prompt_set": prompt}
        if clips:
            r = clips[0]
            res["path"] = r.path
            res["rms"] = r.rms
            res["guarded"] = r.guarded
            res["play_button"] = r.play_btn.content
            res["dur"] = r.dur
        res["toasts"] = list(a._tl_toasts)
        return res

    # ---------- A. 30 s cinematic generate through the app ----------
    print("\nA) 30 s generate through the app (cold host)")
    hosts_before = host_pids()
    check("no music host resident before first generate",
          len(hosts_before) == 0, f"{hosts_before}")
    res_a = drive(TRAILER_PROMPT, "30s", timeout=300.0)
    print(f"  wall {res_a['wall']:.2f}s  clips {res_a['clips']}")
    check("generate not hung (busy cleared)", res_a["busy_cleared"])
    check("clip row created (PLAY card)", res_a["clips"] == 1,
          f"{res_a['clips']}")
    if res_a["clips"]:
        # NOTE: on_engine_event autoplays the first non-guarded clip on
        # 'done', so the PLAY button is expected to read STOP while the
        # afplay subprocess runs — the PLAY card itself is the ClipRow.
        check("clip card created with transport + waveform",
              res_a.get("play_button") in ("PLAY", "STOP"),
              repr(res_a.get("play_button")))
        check("clip not guarded", not res_a.get("guarded"))
        wav = res_a["path"]
        chans, wdur = au.read_wav_channels(wav)
        sr = au.read_sample_rate(wav)
        check("wav on disk", os.path.isfile(wav), wav)
        check("duration == 30s requested", abs(wdur - 30.0) < 0.05,
              f"{wdur:.3f}s")
        check("sample rate 44100", sr == 44100, f"{sr}")
        check("stereo", len(chans) == 2, f"{len(chans)} ch")
        check("audible rms > 0.01", res_a["rms"] > 0.01,
              f"rms {res_a['rms']:.4f}")
    hosts_after = host_pids()
    check("resident music host up after generate", len(hosts_after) == 1,
          f"{hosts_after}")

    # history row: engine identity + auto title (best effort)
    with a._db_lock:
        rows = history_store.recent(a.hist, limit=5)
    check("history row written", len(rows) >= 1)
    if rows:
        r0 = rows[0]
        # recent() layout: 0=id 1=created 2=prompt 3=seed 4=path 5=rms
        # 6=ok 7=title — params are NOT in recent(); query the table.
        with a._db_lock:
            pr = a.hist.execute(
                "SELECT params FROM clips ORDER BY id DESC LIMIT 1"
            ).fetchone()
        pparams = json.loads(pr[0]) if pr else {}
        print(f"  history row: title={r0[7]!r} params={pparams}")
        check("history engine == sa3-small-music",
              pparams.get("engine") == "sa3-small-music",
              f"{pparams.get('engine')}")
        check("history steps == 25", pparams.get("steps") == 25)
        check("history cfg == 1.0", pparams.get("cfg") == 1.0)
        # title is best-effort (oMLX :8000 up on this box; the check is
        # non-fatal — report it, do not fail the run on a title miss)
        if r0[7]:
            print(f"  auto-title OK: {r0[7]!r}")
        else:
            print("  auto-title: (empty — best-effort, acceptable)")
        # library copy (hist_row durability path)
        lib = os.path.join(config.PROJECTS_DIR, "library")
        copies = os.listdir(lib) if os.path.isdir(lib) else []
        check("library copy exists", len(copies) >= 1, f"{copies}")

    # ---------- B. warm repeat 15 s + 15 s ----------
    print("\nB) warm repeat — two consecutive 15 s generates")
    res_b1 = drive(UNDERSCORE_PROMPT, "15s", timeout=300.0)
    res_b2 = drive(SCIFI_PROMPT, "15s", timeout=300.0)
    print(f"  b1 (cold-ish, first 15 s): wall {res_b1['wall']:.2f}s")
    print(f"  b2 (warm, resident host):  wall {res_b2['wall']:.2f}s")
    check("b1 clip created", res_b1["clips"] == 1)
    check("b2 clip created", res_b2["clips"] == 1)
    check("warm repeat faster than cold 30 s",
          res_b2["wall"] < res_a["wall"],
          f"b2 {res_b2['wall']:.2f}s vs a {res_a['wall']:.2f}s")
    check("warm repeat faster than first 15 s",
          res_b2["wall"] < res_b1["wall"],
          f"b2 {res_b2['wall']:.2f}s vs b1 {res_b1['wall']:.2f}s")
    if res_b2["clips"]:
        chans, wdur = au.read_wav_channels(res_b2["path"])
        check("b2 duration == 15s", abs(wdur - 15.0) < 0.05,
              f"{wdur:.3f}s")
        check("b2 audible", res_b2["rms"] > 0.01, f"rms {res_b2['rms']:.4f}")
    check("still exactly one resident host", len(host_pids()) == 1,
          f"{host_pids()}")

    # ---------- C. timeline: add the 30 s music clip + SAVE ----------
    print("\nC) timeline lane + SAVE render")
    a._lane_add()
    a._tl_add(res_a["path"], TRAILER_PROMPT, lane=0)
    a._tl_add(res_b2["path"], SCIFI_PROMPT, lane=1)
    check("2 lanes with clips",
          len(a.lanes) == 2 and len(a.lanes[0]) == 1 and len(a.lanes[1]) == 1)
    t_save = time.time()
    a._tl_save()
    save_s = time.time() - t_save
    renders = os.path.join(config.PROJECTS_DIR, "renders")
    wavs = sorted(f for f in os.listdir(renders)
                  if f.startswith("timeline_") and f.endswith(".wav")) \
        if os.path.isdir(renders) else []
    if check("timeline_<stamp>.wav rendered", len(wavs) == 1, f"{wavs}"):
        dest = os.path.join(renders, wavs[0])
        chans, rdur = au.read_wav_channels(dest)
        rsr = au.read_sample_rate(dest)
        rrms = rms_of(dest)
        print(f"  render: {wavs[0]}  {rdur:.3f}s  {rsr} Hz  "
              f"{len(chans)} ch  rms {rrms:.4f}  (save wall {save_s:.2f}s)")
        check("render sr 44100", rsr == 44100, f"{rsr}")
        check("render stereo", len(chans) == 2)
        check("render duration == longest clip (30 s) +/- 0.1",
              abs(rdur - 30.0) <= 0.1, f"{rdur:.3f}")
        check("render audible", rrms > 0.005, f"rms {rrms:.4f}")
        with a._db_lock:
            pr = a.hist.execute(
                "SELECT params FROM clips ORDER BY id DESC LIMIT 1"
            ).fetchone()
        tparams = json.loads(pr[0]) if pr else {}
        check("timeline params lanes == 2", tparams.get("lanes") == 2,
              f"{tparams}")
        check("timeline params engine == timeline",
              tparams.get("engine") == "timeline")
        check("timeline params clips == 2",
              len(tparams.get("clips", [])) == 2)
        # resample path proof: music sr == 44100 == target, so the
        # combine path is a no-op resample. Verify the mix reproduces
        # via the app's own combiner (same samples) AND show the
        # resample_array branch fires for the MOSS-rate case explicitly
        # with a synthetic 48 kHz wav (proves the branch, not music).
        ref_mix, ref_scaled = a._tl_combine_lanes([a.lanes[0], a.lanes[1]])
        ref_rms = float(np.sqrt(np.mean(ref_mix.astype(np.float64) ** 2)))
        check("combiner reproduces saved render (rms)",
              abs(ref_rms - rrms) < 1e-3, f"{ref_rms:.4f} vs {rrms:.4f}")
        # explicit resample proof on a DIFFERENT sample rate (48k mono
        # like MOSS output) — proves the resample branch of the same
        # code path the music clip goes through.
        sr48 = os.path.join(SANDBOX, ".cache", "moss_like_48k.wav")
        n48 = 48000 * 2
        t = np.linspace(0, 2.0, n48, endpoint=False)
        au.save_wav(sr48, 0.4 * np.sin(2 * np.pi * 220 * t), 48000)
        r48, _ = au.read_wav_channels(sr48)
        conv = au.resample_array(r48, au.read_sample_rate(sr48), 44100)
        check("resample_array 48k->44.1k changes length",
              abs(len(conv[0]) - int(round(n48 * 44100 / 48000))) <= 1,
              f"{len(conv[0])} samples")

    # ---------- D. STOP -> cold reload shape ----------
    print("\nD) STOP -> host kill -> cold-load on next generate")
    a.stop_all()
    time.sleep(1.0)
    hosts_stopped = host_pids()
    check("STOP killed the resident host", len(hosts_stopped) == 0,
          f"{hosts_stopped}")
    t_cold = time.time()
    a.len_dd.value = "15s"
    a.prompt.value = UNDERSCORE_PROMPT
    a.generate()
    ok = wait_for(lambda: not a._busy, 300.0)
    cold_wall = time.time() - t_cold
    check("post-STOP generate completed", ok and not a._busy)
    check("post-STOP clip created", len(a.rows) >= 1, f"{len(a.rows)}")
    print(f"  cold reload wall {cold_wall:.2f}s "
          f"(vs warm b2 {res_b2['wall']:.2f}s)")
    check("cold reload slower than warm (shape intact)",
          cold_wall > res_b2["wall"],
          f"cold {cold_wall:.2f}s vs warm {res_b2['wall']:.2f}s")
    check("host respawns after STOP", len(host_pids()) == 1)

    # ---------- summary ----------
    print(f"\nsandbox kept for inspection: {SANDBOX}")
    if fails:
        print(f"\n{len(fails)} CHECK(S) FAILED: {fails}")
        return 1
    print("\nMUSIC E2E PASS — app path, timeline render, warm/cold shape")
    return 0


if __name__ == "__main__":
    sys.exit(main())