# Cinematic music probe findings — SA3 small-music on M3 Max (m1)

Date: 2026-12-04 · Host: MacBook Pro M3 Max 128 GB · Repo base: bf691d1
Probe: `scripts/probe_music.py` (exit 0, 119-line log) + `scripts/probe_clipstats.py`
Wavs: `.cache/music_probe/` (18 files, uncommitted per .gitignore)

Every number below is **[VERIFIED]** unless tagged [UNVERIFIED]. "VERIFIED" =
measured on this machine in this repo's `.venv` on 2026-12-04.

## 0. TL;DR recommended MUSIC_* defaults for m2

| knob | value | why (measured) |
|---|---|---|
| `MUSIC_STEPS` | **25** | 8/25/50 sweep: 0.5 s / 1.2 s / 2.2 s @30 s; 25 is the quality/speed knee (8 rms 0.239, 25 rms 0.275, 50 rms 0.324 — louder ≠ better, 50 also clips most) |
| `MUSIC_CFG_SCALE` | **1.0** (base), 3.0 optional | cfg 3.0 does NOT blow up this ckpt (clip% 0.154 vs 0.180 at cfg 1) — unlike small-sfx. Default 1.0; offer 3.0 as a "punchier" option |
| `MUSIC_DURATION_PRESETS` | **30 / 45 / 60 s**, hard cap **120 s** | 30 and 60 verified exact-duration; model sample_size = 5 292 032 = 120.0 s @44.1 kHz; config `seconds_total` max_val 384 is a feature clamp, NOT the ckpt limit — cap at 120 |
| `MUSIC_SAMPLE_RATE` | **44 100** (stereo) | config sample_rate 44100, audio_channels 2; all wavs verified |
| `MUSIC_SEED_MODE` | **A (shared seed + batched N)** | library draws N distinct noises from ONE seed when batched (pair RMS diff 0.19–0.42, never duplicate) — same as SFX mode A; sequential same-seed calls would redraw identical noise |
| offline | **required, proven** | `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` + t5 local rewrite → full load+generate, exit 0 |
| device | **mps, f16** | load 4.2–5.6 s, generate 0.5–4.8 s/clip; peak RSS 5.1 GB |

## 1. Weights + cache state [VERIFIED]

- Repo: `stabilityai/stable-audio-3-small-music` (gated=auto, license other +
  LICENSE_GEMMA.md for the t5gemma component). Downloaded via
  `scripts/dl_music_weights.py` (snapshot_download, token read from
  `~/.cache/huggingface/token` in memory only — never written anywhere).
- Snapshot: `~/.cache/huggingface/hub/models--stabilityai--stable-audio-3-small-music/
  snapshots/8bdfb53c6b0fbc62113cd571fd37373efe15fa14/` — 17 files, all real
  sizes via realpath (no 0-byte .link placeholders):
  - `model.safetensors` **2 270 384 940 B (2270.4 MB)** — DiT + bundled AE
  - `t5gemma-b-b-ul2/model.safetensors` 1 183 022 944 B (1183.0 MB)
  - `t5gemma-b-b-ul2/tokenizer.json` 34.4 MB, `tokenizer.model` 4.2 MB
  - `model_config.json` 10 341 B
- Disk: 1.1 TB free before download; ~3.5 GB consumed.
- NOTE for m2: `dl_music_weights.py`'s size check flags ANY safetensors < 2 GB
  as "placeholder" — that false-ABORTs on the t5gemma component file. The
  download itself completed (exit path verified by hand); the check should be
  main-ckpt-specific if this script is reused. [VERIFIED behavior]

## 2. model_config.json facts [VERIFIED]

- `sample_rate` 44100, `audio_channels` 2 (stereo), `sample_size` 5 292 032
  (= 120.0 s), AE `downsampling_ratio` 4096.
- Conditioner: `t5gemma`, `repo_id=stabilityai/stable-audio-3-small-music`,
  `subfolder=t5gemma-b-b-ul2`, `max_length=256` tokens. **The conditioner is
  bundled inside this repo's snapshot** — same layout as small-sfx, so the
  `engine_cli.py::_local_t5_dir`-style rewrite (set `model_path` to the local
  snapshot's `t5gemma-b-b-ul2` dir, pop `subfolder`) applies verbatim.
  Library code confirms `load_from = model_path or repo_id or model_name`
  (conditioners.py:180) — `model_path` wins, `subfolder` must be popped or it
  re-nests. [VERIFIED by code read + offline run]
- `seconds_total` conditioner: min 0, **max_val 384** — but that is the
  fourier-feature clamp; the real ckpt limit is sample_size/sample_rate =
  **120 s**. m2 must cap requested duration at 120.
- Config `demo` block ships with `demo_steps: 8`, `demo_cfg_scales: [1]` —
  Stability's own demos use steps 8 / cfg 1. Consistent with our findings.

## 3. AE bundle status [VERIFIED]

- `safetensors.safe_open` key listing: **244 `pretransform.*` keys of 685
  total** inside `model.safetensors` → the SAME-S autoencoder IS bundled.
  `load_autoencoder` bundle-preferred path fires; the standalone
  `stabilityai/SAME-S` repo fallback is NOT needed (it remains cached for
  small-sfx but small-music never touches it).
- Load shape (same as engine_cli): `load_autoencoder(cfg, ckpt, device="mps")`
  → `load_diffusion_cond(cfg, ckpt, device="mps", model_half=True)` →
  `StableAudioModel(diff, cfg, "mps", True)`.

## 4. Load + timing table [VERIFIED]

| phase | wall | note |
|---|---|---|
| cold load (model+AE+conditioner, MPS f16) | **4.2–5.6 s** | two runs: 5.6 s (parent), 4.2 s (offline child) |
| generate 30 s × batch2, steps 25 | **1.1 s** warm / 2.5 s cold-first | first call in process pays conditioner warmup |
| generate 60 s × batch2, steps 25 | **4.5–4.8 s** | |
| generate 30 s × batch1, steps 8 | 0.5 s | |
| generate 30 s × batch1, steps 50 | 2.2 s | |
| full probe (18 gens + 2 loads) | 80.7 s parent + 16.1 s offline child | |
| peak RSS at exit | **5 108 MB** (parent), 5 103 MB (child) | ru_maxrss; 128 GB host → no pressure |
| sampler rate | ~24–26 it/s @30 s, ~5.2 it/s @60 s | 60 s is ~5× the per-step cost of 30 s |

Duration check: every wav == requested exactly (30.000000 s / 60.000000 s via
`afinfo`; library truncates to `duration × sample_rate` after 6 s padding).
[VERIFIED — 18/18 files]

## 5. Prompt-family results (steps 25, cfg 1.0, seed 42, batched N=2) [VERIFIED]

| family | 30 s rms (v0/v1) | 60 s rms (v0/v1) | 30 s crest | 60 s crest | clip@1.0 % (worst) |
|---|---|---|---|---|---|
| a — epic orchestral trailer | 0.2752 / 0.2885 | 0.2975 / 0.2786 | 11.2 / 10.8 dB | 10.5 / 11.1 dB | 0.18 |
| b — dark ambient underscore | 0.1536 / 0.1257 | 0.1653 / 0.1282 | 16.3 / 18.0 dB | 15.6 / 16.9 dB | 0.007 |
| c — sci-fi hybrid score | 0.2383 / 0.2373 | 0.3019 / 0.2829 | 12.5 / 12.5 dB | 10.4 / 11.0 dB | 0.27 |

- All finite, non-silent, stereo, exact duration. [VERIFIED]
- **Batch divergence**: pairwise RMS diff within each batched pair:
  0.397 / 0.195 / 0.336 (30 s) and 0.406 / 0.209 / 0.416 (60 s) — batched
  same-seed items are DISTINCT signals, never batch-copies. [VERIFIED]
- Level character: family (a) and (c) run hot (crest ~10–12 dB, peaks pin at
  1.0); family (b) is dynamics-friendly (crest 16–18 dB, one 60 s clip peaks
  at 0.89). For m2's loudness normalization: assume peaks near 0 dBFS on
  trailer-style prompts; (b)-style prompts leave headroom.

## 6. cfg_scale probe — does this ckpt clip like small-sfx? [VERIFIED]

Prompt (a) @30 s, seed 42, steps 25:

| cfg | peak | crest | rms | samples @≥0.999 | @≥0.99 |
|---|---|---|---|---|---|
| 1.0 | 1.0000 | 11.20 dB | 0.2753 | 0.180 % | 0.194 % |
| 3.0 | 1.0000 | 10.55 dB | 0.2970 | **0.154 %** | 0.170 % |

**Report, don't assume — result: small-music does NOT reproduce the
small-sfx clipping pathology.** small-sfx at cfg 3.0 pinned peaks at 1.0 and
cfg 7.0 clipped ~9 %; small-music at cfg 3.0 clips *slightly less* than cfg 1.0
(0.154 % vs 0.180 % of samples at the clamp). The library clamps output to
[-1, 1] inside `generate()` regardless, so peaks pin at 1.0 on hot prompts at
any cfg — but the clip *fraction* does not explode with cfg here.
Recommendation: default cfg 1.0; expose 3.0 as an optional "more prompt
adherence / punch" setting without a clipping warning. [VERIFIED at 1.0/3.0;
cfg 7.0 NOT tested — [UNVERIFIED]]

## 7. Steps sweep — prompt (a) @30 s, seed 42, cfg 1.0 [VERIFIED]

| steps | wall | peak | crest | rms | clip@1.0 % |
|---|---|---|---|---|---|
| 8 | 0.5 s | 1.0000 | 12.45 dB | 0.2385 | 0.008 % |
| 25 | 1.2 s | 1.0000 | 11.20 dB | 0.2753 | 0.180 % |
| 50 | 2.2 s | 1.0000 | 9.79 dB | 0.3241 | 0.492 % |

- Time scales ~linearly (0.5 → 1.2 → 2.2 s). Audio gets progressively louder
  and more compressed with steps (rms 0.239 → 0.324; crest 12.5 → 9.8 dB;
  clip fraction 0.008 % → 0.492 %) — 50 steps is NOT "better", it is hotter.
- **Recommendation: steps 25 default** (matches the quality/speed knee and
  Stability's own demo config at 8; 8 is acceptable for drafts at 3× speed).
  m2: expose 8 / 25 / 50, default 25. [VERIFIED sweep; the "knee" judgment is
  the author's read of these numbers — audition `.cache/music_probe/
  a30_steps{8,25,50}_s42.wav` to confirm by ear]

## 8. Offline proof (shipping condition) [VERIFIED]

- Probe spawns a child with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` and
  `MUSIC_PROBE_OFFLINE=1`; child applies the t5 local rewrite
  (`model_path` = snapshot's `t5gemma-b-b-ul2`, `subfolder` popped), loads
  full model + generates 30 s, exit 0.
- Child result: load 4.2 s, generate ~3 s (25 steps @ 7.4 it/s),
  rms **0.275320** vs online run's **0.2753** — same ballpark (near-bitwise on
  this run; per repo precedent MPS same-seed equality is RNG luck, so m2 must
  gate on rms ballpark, never `torch.equal`).
- Independent re-run of the offline child directly: exit 0, PASS, same
  rms 0.275320, total 8.4 s. [VERIFIED twice]
- The small-music repo bundles the conditioner (unlike the smoke_engine
  header's small-sfx note about `added_tokens.json` 404s) — offline load
  works from the snapshot alone. `engine_client.py`'s existing
  `HF_HUB_OFFLINE=1` + `TRANSFORMERS_OFFLINE=1` forcing + the
  `VRSFX_HUB_ONLINE=1` escape hatch carry over unchanged; m2 only needs the
  `_local_t5_dir`-equivalent rewrite pointed at the small-music snapshot.

## 9. Seed-mode recommendation for m2 [VERIFIED]

- Library: one `torch.manual_seed(seed)` then a single batched
  `torch.randn([batch, C, latent_len])` → N batched items from one seed are
  N DISTINCT noises (measured pair-RMS diffs 0.19–0.42, §5).
- Therefore: **mode A** (shared seed + batched N) is correct and fast for
  music variants — identical to the SFX engine's mode A. Sequential
  batch_size=1 calls at the same seed redraw the SAME noise (small-sfx
  precedent, runs 2/3 torch.equal True) → duplicate-collision risk. Keep the
  engine's existing "one batched call when seeds collapse to one" logic.
- Seed ladder `(seed0 + 1000·i) % SEED_SPACE` from engine_cli works unchanged.

## 10. Prompt recipes (working, verified to produce on-family audio) [VERIFIED*]

*Audio exists and is non-silent/on-level for all three; the on-family
judgment is audition-based (`.cache/music_probe/`), not measured.

- a) `Epic orchestral trailer music, massive taiko drums, heroic brass
  fanfare, rising strings, cinematic percussion, 120 BPM` — hot, crest
  ~11 dB, good trailer energy.
- b) `Dark ambient cinematic underscore, low strings, sparse piano, tension,
  slow build, film score` — dynamics-friendly (crest 16–18 dB), quietest rms.
- c) `Sci-fi cinematic hybrid score, pulsing analog synth, orchestral
  strings, vast space, 100 BPM` — mid-hot, 60 s variant runs loudest
  (rms 0.30).
- BPM/instrument tokens in the prompt are honored as conditioning text; no
  separate tempo knob exists in the API.

## 11. What m2 must NOT do (pitfalls confirmed this run)

- `StableAudioModel.from_pretrained` forces `model_half=False` when CUDA is
  absent (model.py:37) — do NOT use it on MPS; build via
  `load_diffusion_cond(..., model_half=True)` + explicit `.to(torch.float16)`
  like engine_cli does. [VERIFIED by code read]
- `flash_attn` is not installed → library prints "disabling Flash Attention"
  and falls back; harmless, expected on this box. [VERIFIED]
- Always `os.makedirs(..., exist_ok=True)` before wav save. [VERIFIED]
- Import order torch → torchaudio → stable_audio_3. [VERIFIED]
- `TORCH_ALLOW_F16_REDUCTION=0` set in env before torch import. [VERIFIED]
- Never write the HF token value to any file/log/commit; reference
  `~/.cache/huggingface/token` inline only. [VERIFIED — dl script reads it
  in memory]

## 12. Artifacts

- `scripts/dl_music_weights.py` — snapshot download + realpath size verify.
- `scripts/probe_music.py` — the probe (C0–C7, exit 0/1/2, self-spawning
  offline child).
- `scripts/probe_clipstats.py` — clip-fraction addendum over the wavs.
- `.cache/music_probe/*.wav` — 18 clips (12 family + 3 steps + 2 cfg +
  1 offline proof), 32-bit float, 44.1 kHz stereo. Finder:
  `~/.cache/music_probe` → open with
  `open /Users/verbose/dev_archive/VerboseSFX/.cache/music_probe`.
- app.py / engine_client.py / config.py: **UNTOUCHED** (m2 owns them).