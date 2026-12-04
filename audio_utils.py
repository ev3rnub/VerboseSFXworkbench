"""audio_utils — waveform rendering, RMS/peak meters, audio-save.

V1 meters (IDEA.md §12 gate shapes): mean-RMS + peak per clip. The
duplicate-RMS guard from the probe lives here too (history-save path).

Waveform rule (IDEA.md §7.3 — D2): each clip gets TWO rows, CH-Top on
top and CH-Bot below. One stroke per channel — mono = one line + one
meter; stereo = TWO rows under ONE shared width slider and ONE meter
(the meter reads the SUM, not a mixed copy of the audio).
"""
import wave

import numpy as np


def read_wav_mono(path: str):
    """Read a wav as ONE mono track + duration (meter + waveform helper).

    Mono-summing is legal HERE and nowhere else: the two-row CH-Top/
    CH-Bot rule (IDEA.md §7.3) protects the SAVED FILE from a lossy
    display path. This helper is display-only — the envelope fed to the
    canvas, and the rms guard reading it back — so summed mono loses
    nothing (two equal channels summed = one scaled by 2; rms ratios
    and exact-duplicate comparison are unaffected).

    Decodes BOTH writer paths:
      16-bit PCM   (tag 1, save_wav via stdlib wave, mono + stereo)
      32-bit float (tag 3, engine_cli via torchaudio; stdlib `wave`
      refuses tag 3 = 'unknown format: 3', and libsndfile also writes
      a PEAK chunk (24 B + pad) inside the data chunk's announced
      size, so neither a fixed data offset nor the announced size can
      be trusted.)

    Facts learned from bytes-on-disk (not guessed):
      * RIFF chunk layout is [id(4)][size(4)][size bytes][pad if odd].
        The chunk table starts at byte 12; RIFF/WAVE are the container
        header, NOT chunks (no LIST INFO before fmt — assuming one
        desyncs the whole walk). The alignment pad sits OUTSIDE.
      * The element width comes from the fmt BLOCK-ALIGN field
        (bytes 12:14 = ch*width). Torchaudio writes the CODEC id (8)
        where stdlib wave writes the bit depth — reading the bits
        field directly breaks one of the two writers."""
    with open(path, "rb") as f:
        blob = f.read()
    if blob[:4] != b"RIFF" or blob[8:12] != b"WAVE":
        raise ValueError("read_wav_mono: not a RIFF/WAVE file")
    fmt = dat = None
    i = 12
    while i + 8 <= len(blob):
        cid = blob[i:i + 4]
        sz = int.from_bytes(blob[i + 4:i + 8], "little")
        avail = len(blob) - i - 8               # bytes that really follow
        if cid == b"fmt ":
            fmt = blob[i + 8:i + 8 + min(sz, avail)]
        elif cid == b"data":
            # cap to what physically exists — the size field may lie
            dat = blob[i + 8:i + 8 + min(sz, avail)]
        i += 8 + sz + (sz & 1)
    if fmt is None or dat is None:
        raise ValueError("read_wav_mono: fmt/data chunk not found")
    if len(fmt) < 16:
        raise ValueError("read_wav_mono: fmt chunk too short")
    # fmt layout: tag(2) ch(2) rate(4) byterate(4) blockalign(2) [BITS(2)]
    #   — the last pair is 18-byte EXTENSIBLE only; standard 16-byte fmt
    #     ends after blockalign, hence the len<16 check above.
    tag = int.from_bytes(fmt[0:2], "little")       # 1=PCM int16, 3=IEEE float
    ch = int.from_bytes(fmt[2:4], "little")
    sr = int.from_bytes(fmt[4:8], "little")
    block = int.from_bytes(fmt[12:14], "little")   # ch * width (EXACT)
    bps = block // ch
    if bps not in (2, 4):
        raise ValueError(f"read_wav_mono: blockalign {block} for {ch} ch")
    if bps == 2:
        stride = ch * 2
    else:
        if tag != 3:
            raise ValueError(f"read_wav_mono: blockalign {block} with tag {tag}")
        stride = ch * 4
    if len(dat) % stride:
        raise ValueError(f"read_wav_mono: data chunk {len(dat)} not a "
                         f"multiple of frame size {stride}")
    x = (np.frombuffer(dat, dtype="<i2").astype(np.float32) / 32767.0
         if bps == 2 else np.frombuffer(dat, dtype="<f4"))
    frames = len(dat) // stride
    if ch == 1:
        return x, frames / sr
    return x.reshape(-1, ch).sum(axis=1), frames / sr


def read_wav_channels(path: str):
    """Read a wav into SPLIT channel arrays (display-only path, like
    read_wav_mono — the saved file is never touched).

    Returns (channels, duration_s) where channels is a list of 1-D
    float32 arrays, one per file channel. A flat reshape across
    channels would ALIAS them into one garbage trace (the R19-class
    display bug: two files, one rendering as garbage, one as nothing);
    summing is only licensed for the meter, never for the DRAW."""
    with open(path, "rb") as f:
        blob = f.read()
    if blob[:4] != b"RIFF" or blob[8:12] != b"WAVE":
        raise ValueError("read_wav_channels: not a RIFF/WAVE file")
    fmt = dat = None
    i = 12
    while i + 8 <= len(blob):
        cid = blob[i:i + 4]
        sz = int.from_bytes(blob[i + 4:i + 8], "little")
        avail = len(blob) - i - 8               # bytes that really follow
        if cid == b"fmt ":
            fmt = blob[i + 8:i + 8 + min(sz, avail)]
        elif cid == b"data":
            dat = blob[i + 8:i + 8 + min(sz, avail)]
        i += 8 + sz + (sz & 1)
    if fmt is None or dat is None:
        raise ValueError("read_wav_channels: fmt/data chunk not found")
    if len(fmt) < 16:
        raise ValueError("read_wav_channels: fmt chunk too short")
    tag = int.from_bytes(fmt[0:2], "little")
    ch = int.from_bytes(fmt[2:4], "little")
    block = int.from_bytes(fmt[12:14], "little")
    bps = block // ch
    if bps not in (2, 4):
        raise ValueError(f"read_wav_channels: blockalign {block} for {ch} ch")
    if bps == 2:
        stride, dt = ch * 2, "<i2"
    else:
        if tag != 3:
            raise ValueError(f"read_wav_channels: blockalign {block} tag {tag}")
        stride, dt = ch * 4, "<f4"
    if len(dat) % stride:
        raise ValueError(f"read_wav_channels: data chunk {len(dat)} not a "
                         f"multiple of frame size {stride}")
    if bps == 2:
        x = np.frombuffer(dat, dtype=dt).astype(np.float32) / 32767.0
    else:
        x = np.frombuffer(dat, dtype=dt)
    frames = len(dat) // stride
    cols = x.reshape(-1, ch)
    sr = int.from_bytes(fmt[4:8], "little")
    return [cols[:, c].copy() for c in range(ch)], frames / sr


def rms(x):
    """Mean-RMS as a float. Accepts numpy arrays AND torch tensors (the
    probe guard computes rms on torch slices — np.mean on a tensor with
    a dtype kwarg raises TypeError, so the tensor path is explicit)."""
    if hasattr(x, "detach"):                     # torch.Tensor
        x = x.detach().float().cpu().numpy()
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(np.square(x))))


def peak(x) -> float:
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return 0.0
    return float(np.max(np.abs(x)))


def save_wav(path: str, x, sr: int) -> str:
    """Save float waveform (clamped) as 16-bit PCM wav.

    Accepts torch tensors AND numpy arrays (the engine hands raw
    generate() output straight here; the tensor never passes through
    .numpy() first). Layout rules, in order:
      1-D                 -> mono
      ndim==2 and shape[1] in (1,2) -> (frames, ch), use as-is
      ndim==2 and shape[0] in (1,2) and shape[1] > shape[0] -> (ch, frames)
      otherwise -> AMBIGUOUS: raise, never guess (a blind transpose once
      flipped channels on a 2×N mono-stereo pair; a wrong guess is worse
      than an honest error at this seam)
    """
    x = np.clip(np.asarray(x.detach().cpu().numpy() if hasattr(x, "detach")
                           else x, dtype=np.float32), -1.0, 1.0)
    if x.ndim == 1:
        pcm = (x * 32767).astype("<i2")
        chans = 1
    else:
        if x.shape[1] in (1, 2):
            pass                                   # already (frames, ch)
        elif x.shape[0] in (1, 2) and x.shape[1] > x.shape[0]:
            x = x.T                                # (ch, frames) -> (frames, ch)
        else:
            raise ValueError(
                f"save_wav: ambiguous layout {x.shape}; neither axis is "
                "channel-count shaped (1/2) — refusing to guess")
        pcm = (x * 32767).astype("<i2").reshape(-1)
        chans = x.shape[1]
    with wave.open(path, "wb") as wf:
        wf.setnchannels(chans)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _envelope_1d(data, buckets: int):
    data = np.asarray(data, dtype=np.float64).reshape(-1)
    if data.size == 0:
        return []
    size = max(1, len(data) // buckets)
    pts = []
    for i in range(0, len(data), size):
        seg = data[i:i + size]
        if len(seg):
            pts.append((float(seg.min()), float(seg.max())))
    return pts


def waveform_points(x, buckets: int = 240):
    """Downsample to per-channel list of (min, max) envelope pairs.

    Always returns [channel0_pts, channel1_pts, ...]. Each pts list is
    [(min, max), ...] — never a nested extra list (that unpack crash
    killed ClipRow after a successful generate).
    """
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    if isinstance(x, (list, tuple)):
        return [_envelope_1d(c, buckets) for c in x]
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        return [_envelope_1d(x, buckets)]
    if x.shape[1] in (1, 2):
        pass
    elif x.shape[0] in (1, 2) and x.shape[1] > x.shape[0]:
        x = x.T
    else:
        raise ValueError(f"waveform_points: ambiguous layout {x.shape}")
    return [_envelope_1d(x[:, ch], buckets) for ch in range(x.shape[1])]


def resample_to(path: str, dest: str, sr_out: int = 48000) -> str:
    """Linear resample via numpy, 16-bit WAV. Export only."""
    chans, dur = read_wav_channels(path)
    if not chans:
        raise ValueError("empty wav")
    n_in = len(chans[0])
    sr_in = int(round(n_in / dur)) if dur else 44100
    if sr_in <= 0:
        sr_in = 44100
    n_out = max(1, int(round(n_in * sr_out / sr_in)))
    t_in = np.linspace(0.0, 1.0, n_in, endpoint=False)
    t_out = np.linspace(0.0, 1.0, n_out, endpoint=False)
    stacked = np.stack(
        [np.interp(t_out, t_in, np.asarray(c, dtype=np.float64)) for c in chans],
        axis=1)
    return save_wav(dest, stacked, sr_out)


def read_sample_rate(path: str) -> int:
    """Sample rate from the fmt chunk (timeline normalize helper).
    Same RIFF walk as the readers above; bytes-on-disk facts documented
    there apply here."""
    with open(path, "rb") as f:
        blob = f.read()
    if blob[:4] != b"RIFF" or blob[8:12] != b"WAVE":
        raise ValueError("read_sample_rate: not a RIFF/WAVE file")
    i = 12
    while i + 8 <= len(blob):
        cid = blob[i:i + 4]
        sz = int.from_bytes(blob[i + 4:i + 8], "little")
        avail = len(blob) - i - 8
        if cid == b"fmt ":
            fmt = blob[i + 8:i + 8 + min(sz, avail)]
            if len(fmt) < 8:
                raise ValueError("read_sample_rate: fmt chunk too short")
            return int.from_bytes(fmt[4:8], "little")
        i += 8 + sz + (sz & 1)
    raise ValueError("read_sample_rate: fmt chunk not found")


def resample_array(chans, sr_in: int, sr_out: int):
    """Linear resample of in-memory channel arrays (timeline combine).
    File-based resample_to keeps its own proven path. Returns a list of
    1-D float64 arrays; sr_in == sr_out is a no-op copy."""
    if not chans:
        return list(chans)
    if sr_in == sr_out or sr_in <= 0:
        return [np.asarray(c, dtype=np.float64) for c in chans]
    n_in = len(chans[0])
    n_out = max(1, int(round(n_in * sr_out / sr_in)))
    t_in = np.linspace(0.0, 1.0, n_in, endpoint=False)
    t_out = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return [np.interp(t_out, t_in, np.asarray(c, dtype=np.float64))
            for c in chans]

