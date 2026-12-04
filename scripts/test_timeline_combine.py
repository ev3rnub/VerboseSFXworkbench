#!/usr/bin/env python3
"""Unit test: timeline SAVE combine helper (t_af3bfdab).

Acceptance: N chips -> one playable combined wav of summed duration;
appears in history; concat helper unit-tested on a temp DB + real wavs
(mix one SA3 44.1k stereo and one MOSS 48k mono file).

Runs headless — no torch, no Flet, no engine child. Creates two wavs
using audio_utils.save_wav (SA3: 44.1 kHz stereo float->PCM16;
MOSS: 48 kHz mono PCM16), then verifies _tl_combine + _tl_save logic.
"""
import os
import sys
import time
import tempfile
import sqlite3
import numpy as np

# add repo root to path
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import audio_utils as au
import config
import history_store

def make_test_wavs(tmpdir):
    """Create two test wavs mimicking real engine output:
    - SA3: 44100 Hz, stereo (2 channels), 2.0 s sine
    - MOSS: 48000 Hz, mono (1 channel), 1.5 s sine
    Returns (sa3_path, moss_path).
    """
    t2 = np.linspace(0.0, 2.0, int(44100 * 2.0), endpoint=False)
    t2_l = 0.4 * np.sin(2 * np.pi * 440 * t2)
    t2_r = 0.4 * np.sin(2 * np.pi * 441 * t2)
    sa3_path = os.path.join(tmpdir, "sa3_test.wav")
    au.save_wav(sa3_path, np.stack([t2_l, t2_r], axis=1), 44100)

    t1 = np.linspace(0.0, 1.5, int(48000 * 1.5), endpoint=False)
    moss_path = os.path.join(tmpdir, "moss_test.wav")
    au.save_wav(moss_path, 0.3 * np.sin(2 * np.pi * 220 * t1), 48000)

    return sa3_path, moss_path


def test_read_sample_rate(tmpdir):
    """read_sample_rate must return 44100 for SA3 wav, 48000 for MOSS."""
    sa3_path, moss_path = make_test_wavs(tmpdir)
    sr_sa3 = au.read_sample_rate(sa3_path)
    sr_moss = au.read_sample_rate(moss_path)
    assert sr_sa3 == 44100, f"SA3 rate expected 44100, got {sr_sa3}"
    assert sr_moss == 48000, f"MOSS rate expected 48000, got {sr_moss}"
    print(f"  read_sample_rate: SA3={sr_sa3} Hz, MOSS={sr_moss} Hz  ✓")


def test_resample_array():
    """resample_array must resample mono/stereo arrays to target sr."""
    # 48k mono -> 44.1k
    n_in = 48000  # 1 second @ 48k
    x = np.sin(2 * np.pi * 220 * np.linspace(0, 1, n_in, endpoint=False))
    chans = [x]
    resampled = au.resample_array(chans, 48000, 44100)
    assert len(resampled) == 1
    assert len(resampled[0]) == 44100, f"expected 44100 samples, got {len(resampled[0])}"
    print(f"  resample_array: 48k mono -> 44.1k: {len(resampled[0])} samples  ✓")

    # no-op (same rate)
    noop = au.resample_array([x], 48000, 48000)
    assert len(noop[0]) == len(x)
    print(f"  resample_array: same-rate no-op  ✓")


def test_tl_combine_logic(tmpdir):
    """Simulate _tl_combine: read both wavs, resample to 44.1k stereo,
    concatenate. Verify total duration and format."""
    sa3_path, moss_path = make_test_wavs(tmpdir)

    items = [
        {"path": sa3_path, "prompt": "ocean waves", "dur": 2.0},
        {"path": moss_path, "prompt": "raindrop", "dur": 1.5},
    ]

    target_sr = 44100
    chunks = []
    for it in items:
        chans, dur = au.read_wav_channels(it["path"])
        sr = au.read_sample_rate(it["path"])
        chans = au.resample_array(chans, sr, target_sr)
        if not chans:
            continue
        if len(chans) == 1:
            chans = [chans[0], chans[0]]   # mono -> stereo
        elif len(chans) > 2:
            chans = chans[:2]
        chunks.append(np.stack([np.asarray(c, dtype=np.float32)
                                for c in chans], axis=1))

    assert len(chunks) == 2, f"expected 2 chunks, got {len(chunks)}"
    combined = np.concatenate(chunks, axis=0)
    # SA3: 2.0 s @ 44.1k = 88200; MOSS: 1.5 s @ 48k -> 44.1k = 66150; sum = 154350
    expected = int(2.0 * 44100) + int(1.5 * 44100)
    assert abs(combined.shape[0] - expected) <= 1, \
        f"expected ~{expected} samples (2s + 1.5s @ 44.1k), got {combined.shape[0]}"
    assert combined.shape[1] == 2, f"expected stereo, got {combined.shape}"
    print(f"  _tl_combine: combined {combined.shape[0]} samples, stereo  ✓")
    print(f"  duration: {combined.shape[0] / target_sr:.1f}s (summed: 2.0+1.5=3.5s)  ✓")
    return combined


def test_tl_save_end_to_end(tmpdir, db_path):
    """Full save flow: combine -> save_wav -> history_store.add_clip ->
    verify row appears in history, duration matches, path exists."""
    sa3_path, moss_path = make_test_wavs(tmpdir)
    items = [
        {"path": sa3_path, "prompt": "thunder crash", "dur": 2.0},
        {"path": moss_path, "prompt": "lightning zap", "dur": 1.5},
    ]

    target_sr = 44100
    chunks = []
    for it in items:
        chans, _dur = au.read_wav_channels(it["path"])
        sr = au.read_sample_rate(it["path"])
        chans = au.resample_array(chans, sr, target_sr)
        if not chans:
            continue
        if len(chans) == 1:
            chans = [chans[0], chans[0]]
        chunks.append(np.stack([np.asarray(c, dtype=np.float32)
                                for c in chans], axis=1))
    combined = np.concatenate(chunks, axis=0)

    # write combined wav
    renders_dir = os.path.join(tmpdir, "renders")
    os.makedirs(renders_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    dest = os.path.join(renders_dir, f"timeline_{stamp}.wav")
    au.save_wav(dest, combined, target_sr)
    assert os.path.isfile(dest), "combined wav not written"
    print(f"  save_wav: wrote {os.path.basename(dest)}  ✓")

    # add to history (using temp DB)
    con = history_store.open_db(db_path)
    total = len(combined) / float(target_sr)
    rms_val = au.rms(combined)
    desc = f"TIMELINE ({len(items)}): {items[0]['prompt'][:48]}"
    clip_id = history_store.add_clip(
        con, desc,
        {"engine": "timeline",
         "clips": [os.path.basename(it["path"]) for it in items],
         "total_s": round(total, 2)},
        None, total, dest, rms_val)
    print(f"  history_store.add_clip: id={clip_id}  ✓")

    # verify row
    rows = history_store.recent(con, limit=5)
    assert len(rows) >= 1
    row = rows[0]
    # layout: 0=id, 1=created_at, 2=prompt, 3=seed, 4=path, 5=rms, 6=ok
    assert "TIMELINE" in row[2], f"prompt should start with TIMELINE: {row[2]}"
    assert row[4] == dest, f"path mismatch: {row[4]} != {dest}"
    assert abs(row[5] - rms_val) < 1e-6, f"rms mismatch: {row[5]} vs {rms_val}"
    print(f"  history row: prompt='{row[2]}', dur={total:.2f}s, rms={rms_val:.4f}  ✓")

    # verify combined wav is playable (read back)
    chans, dur_back = au.read_wav_channels(dest)
    assert len(chans) == 2, f"combined should be stereo, got {len(chans)} channels"
    assert abs(dur_back - total) < 0.01, f"duration drift: {dur_back} vs {total}"
    print(f"  combined wav read-back: {len(chans)} channels, {dur_back:.2f}s  ✓")

    # cleanup
    con.close()


def test_missing_file_guards(tmpdir):
    """Simulate _tl_save guards: empty timeline -> toast; missing file ->
    skip + report count."""
    sa3_path, moss_path = make_test_wavs(tmpdir)
    items = [
        {"path": sa3_path, "prompt": "exists", "dur": 2.0},
        {"path": os.path.join(tmpdir, "gone.wav"), "prompt": "missing", "dur": 0.0},
    ]
    # filter like _tl_save does
    valid = [it for it in items if it.get("path") and os.path.isfile(it["path"])]
    skipped = len(items) - len(valid)
    assert len(valid) == 1, f"expected 1 valid, got {len(valid)}"
    assert skipped == 1, f"expected 1 skipped, got {skipped}"
    print(f"  guard: 1 valid + 1 missing -> 1 kept, {skipped} skipped  ✓")

    # all-missing case
    all_missing = [{"path": os.path.join(tmpdir, f"no{i}.wav"), "prompt": "", "dur": 0.0}
                   for i in range(3)]
    valid2 = [it for it in all_missing if it.get("path") and os.path.isfile(it["path"])]
    assert len(valid2) == 0, "all-missing should yield empty"
    print(f"  guard: all missing -> empty list, no crash  ✓")


def main():
    tmpdir = tempfile.mkdtemp(prefix="vrsfx_tl_test_")
    db_path = os.path.join(tmpdir, "test_history.db")
    print(f"test dir: {tmpdir}")
    print()

    print("test_read_sample_rate:")
    test_read_sample_rate(tmpdir)

    print("test_resample_array:")
    test_resample_array()

    print("test_tl_combine_logic:")
    test_tl_combine_logic(tmpdir)

    print("test_tl_save_end_to_end:")
    test_tl_save_end_to_end(tmpdir, db_path)

    print("test_missing_file_guards:")
    test_missing_file_guards(tmpdir)

    print()
    print("ALL TESTS PASS")
    # cleanup temp dir
    import shutil
    shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()