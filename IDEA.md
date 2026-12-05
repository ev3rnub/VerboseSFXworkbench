# Idea: VerboseSFX – Text-to-Sound FX Generator (local Stable Audio engines)

*Rev 0.4 — 2026-12-03 (evening). Rev 0.3's blockers B1/B2 are CLOSED: E1
runs end-to-end on this Mac and `scripts/smoke_engine.py` returns
**RESULT: PASS** (exit 0) with measured timings (repeated through four
runs; the fourth ran after doc edits to prove the script itself) — see §12.0. E1 default is
CONFIRMED, not assumed. Rev 0.3's "gating 403" note in §3 was true at
audit time and is now historical: the invalid placeholder token was
replaced (rotated in HF settings) and gated access granted. Evidence tags
unchanged: [VERIFIED] = executed here; [VERIFIED-VIA]; [UNVERIFIED].*

## 0. Two decisions to make first (BLOCKERS — both CLOSED)

**B1 — SA3 engine shape (CLOSED → local E1).** The CUDA-only note in the
docs was **stale**: the installed `stable-audio-3` lib auto-selects **MPS
when CUDA is absent** and runs on this M3 Max. Confirmed by execution
(§12.0): full `smoke_engine.py` passed on `device="mps"`, f16, with no API
key anywhere. The two candidates (local lib vs hosted API) — **local
won** on every axis: API was slower (14–25 s/clip vs ~2–4 s local),
ignored the seed, and its batch mode shipped silent garbage. API stays
parked (§13), not in V1.

**B2 — oMLX memory_guard co-existence (CLOSED).** `memory_guard_custom_ceiling_gb`
is 96.0 in `~/.omlx/settings.json` (raised during everstory work; root
cause of the old VQA freeze already fixed there — see §10 for the one
lesson that incident bequeathed to this app). Co-existence is *moot* for
the main path: the engine is **torch/MPS**, not an oMLX model. Decision
kept: the resident engine host is a **one-shot dedicated worker**, never
the running oMLX server (port 8000) — keeps VQA's play and SFX's render
from competing for memory or hanging each other's clock.

## 1. Concept

A **Mac-local** tool for generating short SFX from text prompts.
**Mac-only by design** (Apple-Silicon-first; Linux/Windows deliberately out
of scope). No subscription; local engines (see §0/§3 for the one
API-shaped exception).

Users can: pick engine + its *real* parameters, preview inline, export to a
DAW-ready folder layout, keep history with parameter snapshots, re-generate
similar. **Iteration speed is the product** (prompt → listen → nudge → export).

## 2. Target users and model limits

- Indie game devs (foley/impacts/UI/loops), video editors (whoosh/riser/
  glitch), app designers (pings/clicks), prototypers.
- **Explicit non-goals (show in UI):** not for speech/voice (all engines);
  short UI clicks (100–300 ms) may be noisy/clipped; draft quality, not
  final game-ready audio.

## 3. Engines (V1 = one engine, default `small-sfx` — CONFIRMED running)

- **E1 — `stable-audio-3` lib. [VERIFIED — ran end-to-end here, §12.0].**
  `StableAudioModel.from_pretrained` picks MPS without CUDA;
  `generate(...)` accepts `prompt, negative_prompt, duration, steps,
  cfg_scale, seed, batch_size` (+ `init_audio`, `lora`).
  - **Weights, as installed [VERIFIED]:** everything lives under
    `~/.cache/huggingface/hub/models--stabilityai--stable-audio-3-small-sfx/`:
    `model.safetensors` (2270 MB — the ckpt **bundles** the SAME-S
    autoencoder: `pretransform*` keys carry the AE tensors; the
    `diffusion.*` keys carry the sampler) + `model_config.json` (names the
    `t5gemma` conditioner via `load_from`, so **online mode also needs**
    the `t5gemma-b-b-ul2/` snapshot files present — they are — and as of
    2026-12-04 those local files are exactly what the OFFLINE path loads
    from (`engine_cli.py` rewrites `repo_id`/`subfolder` → local
    `model_path`; measured: offline load 7.3 s + 1 s generate, zero
    network endpoints, clip bit-identical to the online run at the same
    seed) + the
    `t5gemma-b-b-ul2/` subfolder itself. **No separate SAME-S download is
    needed** (the standalone repo's 433 MB ckpt is redundant; the probe's
    auto-skip proved it).
  - **Gating — CLOSED [VERIFIED this run]:** with the fresh token the
    gated files answer **206** (byte-range fetches all succeeded) and
    `smoke_engine.py` fetched through `hf_hub_download` online without a
    401/403. Historical record (why §3 once said "blocked"): the machine
    first had an **invalid placeholder key** (rejected at whoami = not a
    low-access key, a dead one) which made *file* requests fail; that key
    is rotated/deleted. A valid key without access would answer
    `GatedRepoError`; we now see neither 401 nor 403 anywhere.
  - ⚠️ **Pinning (bit that bit back):** the lib pip-pins **`omlx` in
    `[0.10.3, 0.11.0]`** as a hard dependency, but oMLX.app is **0.8.4**
    and no `omlx` python module exists. Fix applied (do not revert):
    install order = `torch/torchvision/torchaudio` CPU wheels **before**
    `pip install git+https://github.com/Stability-AI/stable-audio-3.git`
    — pip then keeps torch 2.7.1 and `torch.load` (used for
    `init_audio`/`batch` paths) keeps working. E1 runs pure torch/MPS;
    oMLX is not in the audio path at all.
- **E2 — oMLX as SA engine. [VERIFIED] FALSE as written in rev 0.2** —
  oMLX 0.8.4 `/v1/models` lists exactly `whisper-large-v3-turbo` (ASR) +
  `kitten-tts-mini` (TTS) audio — **zero Stable-Audio-class text-to-SFX
  engines**, local or otherwise. `mlx_audio` covers ASR/TTS/codecs only.
  → **cut from V1** (E1 running confirmed makes the fallback dead anyway).
- **E3 — Hosted `stable-audio-3.0-large` (API, §12 test A).** Needs
  `platform.stability.ai` key + credits. §1/§13 "local-only" is **false**
  if used; it re-adds exactly the rate limits/latency the app kills.
- **Verified timing record:** see §12.0 — the old "batch1 ≈14–25 s /
  batch4 ≈25.7 s / A4 silent" numbers were **hosted-API** data, not
  engine data. The API incident (batch4 = 4× silent copy ≈0 dBFS, seed
  ignored) is **not** an engine bug: batch mode itself is healthy —
  `smoke_engine.py` batch-4 produced 4 **distinct** outputs (dup-rms 0/4)
  on this machine.

## 4. Architecture

- **Form factor:** **Flet** (Flutter) — V1 choice. Pure-Flutter widgets,
  dark + mono via `color_schemes`/`TextStyle(font_family="JetBrains
  Mono"...)` (the cyan `#16bcba` + `#0f1116` theme shape our own Flet
  examples ship). A WebView-embedded HTML page is possible (`ft.WebView`
  + localhost) but **rejected for V1 too** — same multi-GB-reload class
  of bug as Streamlit if a model load ever lands in the render path.
- **Rejected (keep rejected):** Streamlit — full-script rerun per
  interaction fights the generator loop (any model load in the re-run
  path re-loads a multi-GB ckpt per click; hotkey auditioning impossible).
  NiceGUI/dearpygui — candidates, but Flet gets V1.
- **Process shape:** one resident model-host process (FastAPI *localhost*
  endpoint or Python worker thread); engine loads **once**; workers
  single-flight; lock-guarded state; **no model call ever blocks a UI
  event loop** — VQA's proven incident class (provider-threads freezing
  the game clock; 49621 ms hang froze the clock) maps one-to-one onto
  this app: generation lives off the UI/tick threads, always.
- **Storage:** SQLite `history.db` — one row per generation (id, prompt,
  engine_id, params JSON, seed, duration, file path, category, tags,
  created_at). Long-lived DB + engine handles live in one app-level
  singleton, config-key-guarded, never re-acquired per action.

## 5. Generation controls (per-engine, honest)

Common: prompt, negative prompt, duration, seed, variations (1–4), categories.

- **E1 (SA3):** steps (default 8; ~50 for `*-base` checkpoints),
  cfg_scale (default 1.0; ~7 = stricter prompt adherence), batch_size,
  LoRA dropdown (default **Empty** — `load_lora` exists but no curated
  SFX LoRAs are shipped), device `mps → cpu`, `seed=-1` sentinel —
  **clamp per backend, never ship -1 into an API expecting uint32**
  (Krita-seed crash precedent).
- **Variations 1–4 — TWO modes, both measured [VERIFIED]:**
  (a) *batch mode* — one `generate(batch_size=N)`, one seed (distinct
  outputs, dup-rms 0/4); (b) *per-prompt mode* — N× `generate(batch_size=1)`
  with per-item seed = `hash(seed_str + engine + mode) % 99999`, stride
  **+1000** in the 1e6 space so two prompts with the same seed_str can't
  collide (chad-news-dashboard precedent: same bug shape, stride 1e9, now
  +1e6; VQA lore keeps 'DM rolls the dice' flavour, the roll itself stays
  engine-computed). **Default = (b) with a per-mode seed** — chosen on the
  per-prompt mode's own cost/benefit (≈3–4.3 s/clip vs 2.2–5.3 s per batch
  of 4, run-dependent; batch speed here is NOT ≈4× per the old §12 note —
  re-time on this machine), NOT on any cross-project rule.
  showed batch-4 ≈ 2–5 s < 2×batch-1 ≈ 5–9 s (run-dependent); if
  per-iteration speed ever rules, switch default to (a) per engine.
  **History gate:** on replay-by-params, run both modes once → `diff` →
  compare `max|a−b|` per item + mean-RMS per variant; duplicate RMS =
  the copy-bug signature (≈0 dBFS in the API incident).
- **If E2/API ever lands:** document *its* ranges separately instead of
  copying E1's.
- **Removed (kept deleted):** temperature (invented — neither engine
  exposes it); old "CFG (1–10), lower=loose, higher=faithful" label
  (wrong intuition — correct semantics above).

## 6. Export & post-processing

- Formats: WAV/MP3/FLAC/OGG conversion. **Engine emits f32 @44.1 kHz
  stereo**; export converts bit depth (16/24), mono downmix (Unity default),
  optional 48k resample via **pure-`soxr`/`soxr-python`** (no libsndfile
  call — its `SOXR_TO/VAPOURSHOP` enums don't exist) or bundled ffmpeg
  (`/opt/homebrew/bin/ffmpeg` exists [VERIFIED]). `hates-artifacts` A/B
  gate stays on this path (see §12.1 §3 for its carried-over result —
  attributed to *trim*, not resampler).
- `Crossfade loop tail` replaces Loop-friendly (true loop gen unsupported).
- Trim silence (threshold + min-duration); normalize = cosmetic −1 dBFS
  peak ceiling only (honest label; not R128).
- Category presets = **prompt templates** (`Impact - [material] hit on
  [surface] with [intensity]`, `UI error - [character] feedback`,
  `Transition - [direction] whoosh/riser`, …); tag rides filename +
  metadata JSON. Naming: `PREFIX_CATEGORY_YYYYMMDD_HHMMSS_variantid.wav`.

## 7. History & Results panel

Card: waveform (rendered once at generation), prompt + expand, settings
snapshot, filename, category chip. Actions: play (toggle) / download /
rename / delete / **re-generate similar** / copy prompt & settings.
Clear-history with confirm; export JSON/CSV.

## 8. Settings & failure handling

- UI + config.toml: `e1_engine` (default `small-sfx`; alt `medium`,
  `small-music`), device, optional E2/§0-B1-2 base-URL override (defaults
  `http://127.0.0.1:8000` / platform.stability.ai), `Developer mode`
  toggle (raw JSON, logs).
- Failure UX (replaces missing-API-key): local paths → weights missing /
  403 GatedRepoError → link to §3's whoami + model-API check and the
  accept-access URL; hosted API → generic `API:403 = bad key` +
  credit/latency warning. `MPS unavailable`/hang → CPU with explicit
  "this will be slow". Memory ceiling/OOM → show ceiling, then fewer
  variations → small-sfx → quit oMLX server first (§0 B2 / VQA incident).
  Bad device value → suggest `cpu` (valid; `mps` IS accepted by from_pretrained — §12.0).

## 9. Project layout

```
app.py                  # UI wiring; thin; no heavy logic
engine_client.py        # EngineClient protocol + SA3Client (stable_audio_3)
                        #   + API + one-shot-CLI adapters (§12.1 §4/§5)
audio_utils.py          # conversion, trim, crossfade, peak-ceiling, metadata
history_store.py        # SQLite + CSV/JSON export
config.py               # env + defaults (no API keys; except §0 B1-2 if chosen)
ui/                     # history_panel.py, controls.py
scripts/smoke_engine.py # plain script; asserts shape/dtype f32/no-NaN/duration
generated/  history.db  # gitignored
```

## 10. Why not Streamlit

- Full-script rerun per interaction; no persistent components — fights the
  generator *stream*.
- **No global hotkeys** — kills Cmd+1–4 auditioning.
- Material-only theme.
- **Bug class:** every click re-enters the script top-to-bottom; any model
  load inside that path re-loads a multi-GB checkpoint per click — exactly
  the class behind the **VQA frozen-clock incident** (oMLX provider
  instance: 49621 ms; game clock froze while provider hung).

## 11. Definition of Done (V1 gate)

- [x] `scripts/smoke_engine.py` **passes end-to-end (RESULT: PASS, exit
  0)** — see §12.0. Covered: shape (4,2,220500), dtype f32, finite,
  non-silent, duration == requested (padding stripped internally),
  zero-RMS floor, duplicate-RMS (copy-bug guard), cross-prompt same-seed
  differ, per-prompt wall time, same-seed equality attempt + honest SKIP.
- [ ] History gate (both variation modes + diff + RMS compare, §5/§11).
- [ ] 1–4 playable variants per engine; params exposed = engine's REAL knobs.
- [ ] E1 default **on-Mac** via `StableAudioModel.from_pretrained("small-sfx")`
      (or §0 B1-2 if B1 resolves to API; E2 fallback only if E1 dead-ends).
- [ ] Export WAV+MP3 min; native 44.1k + optional 48k resample, passes the
      **hates-artifacts A/B** (blind vs native 44.1k — re-run; run-1 said
      resample transparent, silent A4 was probably *trim*: `TRIM=False`
      was unset in run 1; `trim_silence` default in the SA3 CLI is
      `True`, which cuts the tail → that, not the resampler, ate A4).
- [ ] No API key in the local path (§0 B1-2 exception visible in Settings).
- [ ] README: HF gated setup (§3), oMLX memory_guard co-existence (§0 B2),
      per-engine seed rule (§5).

## 12. Experiment record (honestly tagged)

### 12.0 Engine on this machine — [VERIFIED, executed today ×2]

`scripts/smoke_engine.py`, fresh process each run, steps=8, f16, MPS,
`model_half=True`, batch-4 + batch-1×2 + cross-prompt checks:

- **Pre-probe, API-era script (superseded, not the probe):** its docstring
  still expected 'padded duration ~11 s (5 s + 6 s padding)' — never
  measured, and WRONG. Outputs are exactly the requested length (padding
  stripped internally); §11/§12.0 now say so and the script asserts it.
- **Probe run 1 ≈ 12:24 (fresh process, fixed assertions):** cold4 **5.3 s**
  (1.84→6.31 it/s = one-time f16 compile front-loads call 1), warm4 **2.3 s**,
  cross-prompt4 **3.0 s**, per-prompt 2×1 **6.0 s** (**3.0 s/clip**); exit
  RSS **4940 MB**; RESULT: PASS, exit 0.
- **Probe runs 2–3 (after doc-script edits, to prove the script itself):**
  cold4 **1.6 s**, warm4 **1.4 s**, cross-prompt **1.6 s**, per-prompt 2×1
  **2.8 s**; exit RSS 5107 MB; PASS, exit 0. Same-seed `identical=True`
  again (RNG luck, not proof — see flag below).
- **Timing honesty:** cold time is run-dependent (5.3 vs 1.6 s) because the
  one-time f16 compile sits in the first call; never quote these cold —
  re-time on this machine before any design decision.

- **Verified conclusions:** batch4 vs batch1×2 (total clocks) — R1:
  5.3/2.3 vs 6.0 s; R2–R3: 1.6/1.4 vs 2.8 s → a batch of 4 is never ~4×
  a single; the old §12 "batch4 ≈ batch1×4, ~20× unit cost" claim was
  **hosted-API folklore**, removed here for this engine; exact
  request-length outputs
  (no +6 s padding in the result); seed honoured (`identical=True` on all
  three probe runs — luck per the flag below); batch items DISTINCT
  (dup-rms 0/4 — the API's copy-bug signature is ABSENT).
- **RNG honesty flag:** on MPS, `torch.rand` after `manual_seed` is NOT
  bitwise-deterministic — the pre-probe API-era script observed `False`
  and probe runs 1–3 each observed `True` (same input, different outcome
  = the nondeterminism is proven either way). `torch.equal` is therefore
  **luck on MPS, real on CPU**. V1 options if
  bit-exact replay ever matters: `CPU+NO_F16` run, or
  `torch.use_deterministic_algorithms(True)` + CPU (expect "slow"), or a
  numpy-CPU pre-seeded latent.
- **Setup landmines found (fixed this session, keep fixed):** import
  order torch→…→stable_audio_3; NO `HF_HUB_OFFLINE=1` (a legit
  `added_tokens.json` fetch + the conditioner's online `load_from` need
  network; offline mode also 404s); stale `transformers 4.56` breaks the
  `T5GemmaTokenizerModel` import.
  **SUPERSEDED 2026-12-04 [VERIFIED]:** the offline prohibition applied to
  HUB-ID resolution (the repo genuinely lacks `added_tokens.json`, and
  hub-ID `from_pretrained` validates online even when cached — the source
  of the Little Snitch huggingface.co prompt). Pointing the conditioner at
  the local snapshot dir (`model_path` rewrite in `engine_cli.py`,
  `subfolder` popped) + forcing `HF_HUB_OFFLINE=1`/`TRANSFORMERS_OFFLINE=1`
  in the engine children (`engine_client.py`, escape hatch
  `VRSFX_HUB_ONLINE=1`) makes SA3 fully offline: load 7.3 s, 1 s generate
  1.7 s, zero endpoints sampled, clip bit-identical to the online run at
  the same seed. MOSS was already offline-clean (local oMLX weights dir;
  `resolve_weights_dir` short-circuits on a passed dir).

### 12.1 Carried-over pre-audit numbers (do NOT trust; re-verify)

1. The original "first-call 14–25 s / repeat 1.5–2.3 s / batch4 25.7 s ≈
   batch1×4" numbers came from the **hosted API**, not this engine (see 4;
   their 1.5–2.3 s "repeat" line also belongs to the API run, NOT to this
   engine — engine numbers live in §12.0 and vary ~3× between runs).
2. **Seed reproducibility:** `seed=-1` resolves to
   `np.random.randint(0,99999)` → `torch.manual_seed`. Engine honours the
   seed (§12.0: `identical=True` twice); on MPS that equality is luck
   (RNG nondeterminism), on CPU it's real — see §12.0 flag.
3. **44.1k→48k resample** — [LIKELY transparent; re-verify]: one
   pre-audit experiment produced a −57.5 dB silent A4 (4.531 s vs 5.001 s
   for its sibling A4-48k, `TRIM=False` set); run 2's clean files peaked
   −15.79/−10.21 dBFS. Reproduce before trusting either the resampler or
   any attribution.
4. **Hosted `stable-audio-3.0-large` (key + 8 credits):** batch1 14.1 s /
   repeat 24.6 s / batch4 **226 s**; **seed NOT honoured** (4/4 files
   differ; 4294967294 → modulo → 0); its batch-4 incidentally returned
   **4× copy at ≈0 dBFS (silent)** — engine batch mode itself later
   proved healthy (distinct, §12.0); the copy incident belongs to the
   API/server side. → §0 B1: API adds latency variance without quality
   gain; re-test only if its seed handling is fixed.
5. **SFX-class ceiling:** batch4 identical files = engine returned the same
   audio N times = prompt too specific (seeded, per run 1/2 §1). Fix
   prompts first (drop "single", one source per shot) before blaming
   model/seed.

## 13. Parking lot (unchanged: batch CSV; browser; micro-edit; per-game
export — still depends on §6's UNVERIFIED Unity/FMOD assumptions; template
library; accounts/cloud stay OUT — "local" = no persistent cloud
dependency; caveat: §0 B1-2 or §12.1 §4/§5's API would reintroduce one.)

## 14. Kokoro voice engine (t4 verification, 2026-12-04)

The third ENGINE option **KOKORO · voice (TTS)** synthesizes speech from plain
text via a separate Kokoro-82M-bf16 server (launchd `dev.hermes.kokoro-tts`,
port 8770, MLX runtime). This section records end-to-end verification results
with measured facts tagged [VERIFIED].

### 14.1 Architecture

- **Voice client:** `voice_client.py` (stdlib HTTP only — no torch, no flet).
  Calls `GET /health`, `GET /v1/voices`, `POST /v1/audio/speech` on the
  Kokoro server. Synthesize returns a 24 kHz mono WAV file.
- **App integration:** `app.py` `generate()` branches to `_generate_voice()`
  when backend == `kokoro`. Runs on a page thread, delivers through the same
  ClipRow/hist_row/timeline/autoplay/title paths as SFX clips. Voice clips are
  plain wavs; `_tl_combine` resamples 24 kHz mono → 44.1 kHz stereo.
- **UI knob swap:** `_set_kokoro_ui(on)` shows VOICE/SPEED/PRESET rows, hides
  LEN/STEPS/N/CFG/SEED/SEED-MODE rows, swaps prompt hint/tooltip. Voice list
  refreshes from `GET /v1/voices` on every engine switch; ENGLISH-ONLY
  filter (a*/b* ids — Chad decision 2026-12-04; the server still ships 54
  across 9 languages, filtering is app-level in `english_voices()`); static
  fallback list (28 English IDs) + toast if server down.
- **Generation-token guard:** `self._gen_token` bumped on STOP (`stop_all`),
  engine switch (`_do_switch_engine`), shutdown, and each new voice job.
  `_voice_result` checks the token at delivery — stale results discarded, their
  wav removed. voice_client only writes the file after the full response body
  arrives (no mid-write partials).
- **Voice presets (t3):** named voice+speed combos persisted in the `params`
  table (`source='voice'`) of `.data/history.db`. PRESET dropdown + NAME field +
  SAVE/DEL buttons. Presets survive History delete-all (clips-only wipe).

### 14.2 Measured facts [VERIFIED]

- **Server health:** `mlx-community/Kokoro-82M-bf16` loaded, sample rate 24000,
  54 voice IDs across 9 languages (American/British English, Spanish, French,
  Japanese, Mandarin Chinese, Brazilian Portuguese, Italian, Hindi, German).
- **Synthesis speed (warm, short phrase):** 0.14–0.16 s wall time for ~4 s audio.
  Both `af_heart` (American English female) and `bm_george` (British English
  male) measured < 0.2 s.
- **Output format:** 24 kHz mono PCM WAV, rms 0.0458–0.0569 (sane range for
  speech), duration matches text length (~3.9–4.0 s for test phrases).
- **Timeline integration:** voice clip (24 kHz mono) + SA3 clip (44.1 kHz
  stereo) → combined 44.1 kHz stereo render via `_tl_combine` (t6: now a thin
  wrapper over `_tl_combine_lanes`, which sums zero-padded lanes with a
  peak>1.0 safety scale). Measured:
  8.88 s total duration (3.88 s voice + 5.00 s SA3), rms 0.0385, 391,388
  samples. Combine time 2.1 ms. Render written to `.projects/renders/`.
- **Engine switch cost:** switching to KOKORO stops the SFX engine host
  (frees ~5 GB resident torch); switching back restarts it (cold load as always).
- **UI rendering (headless oracle):** `FLET_FORCE_WEB_SERVER=1` + Chrome CDP
  screenshot. Corrected same-day in review: the first oracle run labelled an
  SA3-mode capture as "kokoro" (73,719 bytes, byte-identical MD5 to the boot
  shot — the script never switched engines). Real verification now boots via
  the `VRSFX_BOOT_ENGINE=kokoro` env hook; the re-run captured genuine
  KOKORO mode (75,578 bytes, differing MD5; the oracle now FAILS on
  byte-identical shots): ENGINE = "KOKORO · voice (TTS)", VOICE/SPEED/PRESET/
  NAME rows visible, LEN/STEPS/N/CFG/SEED hidden, greeting speech text in the
  prompt, no gray boxes or clipped controls (vision-checked).
  (Per the sfx-verbose-sfx skill's windowless-UI-test pattern.)

### 14.3 Test coverage

All offline-safe test suites pass (no torch, no flet, no engine needed):

- `scripts/test_voice_client.py` — fake Kokoro server (ephemeral port),
  synthesize success/error/refused paths, voices parse, label decoder.
- `scripts/test_kokoro_ui.py` — stub page + fake server; engine switch UI,
  voice list refresh + fallback, generate → ClipRow/history/params, token guard
  (STOP/engine switch discard stale results), stop_all semantics, server-down
  error path. 40+ checks.
- `scripts/test_voice_presets.py` — `load_presets` source filter,
  `upsert_preset` same-name overwrite, delete, preset persistence across app
  instances, save/apply/delete flows, History delete-all leaves params intact.
- `scripts/test_timeline_combine.py` — sample-rate read, resample, combine math,
  SAVE→history flow on temp DB, missing-file guards.
- `scripts/test_multilane_combine.py` — t6 multilane core: 2-lane mix (24 kHz
  mono + 44.1 kHz stereo, zero-pad + sum, t=0 exact sum, mono→stereo dup
  proven via lane-2 isolation), safety scale (hot mix → peak ≤ 1.0 + scaled
  flag; quiet mix untouched), empty-lane skip + all-empty ValueError,
  `_tl_combine(flat)` backward-compat parity, lane ops (add/cap/remove/routing,
  `timeline_items` property alias), SAVE flow (params `lanes==2`, duration ==
  max lane len, desc count == total chips, scaled toast), PREVIEW flow.
- `scripts/test_timeline_ui.py` — t7 lane-row UI (stub-page harness): boot
  renders 1 lane with the correct header, +LANE adds a rendered lane, drops
  on a lane's own DragTarget land in that lane (fake event with
  `src._payload`), chip ◀ ▶ / ✕ are lane-scoped, history click-to-add lands
  in lane 1, lane ✕ removes the lane (last lane clears + toast, files stay),
  SAVE on 2 populated lanes writes the combined wav with params `lanes==2`,
  and apply_scale resizes the new lane controls (+LANE button, lane headers,
  lane-x IconButtons, chips).
- `scripts/test_ui_regressions.py` — source-scan guards for flet 1.1.4
  landmines: tuple padding, silent `.on_change` no-ops, CanvasKit gray slabs,
  nonexistent `ft.border.*` functions.

Live smoke tests (require Kokoro server on :8770):

- `scripts/smoke_voice.py` — health, voices, synthesize, wav decode + rms.
- `scripts/smoke_voice_2.py` — second voice (bm_george) for timbre verification.
- `scripts/verify_timeline_voice.py` — voice + SA3 → 44.1 kHz stereo render.
- `scripts/check_voice_fallback.py` — `VOICE_FALLBACK` parity against the live
  `/v1/voices` set. Review fix: t2 shipped a 51-id fallback including one
  bogus id (`zf_yunjian`; real id `zm_yunjian`) while claiming "same set";
  now 54/54 exact. SKIPs (exit 0) when the server is down.

Review fixes (2026-12-04, post-t4): fallback list corrected; SFX prompt
survives a kokoro round-trip (saved before the greeting swap, restored on
switch-back); `VRSFX_BOOT_ENGINE` env hook boots straight into an engine and
keeps the ENGINE knob's displayed value in sync (a stale knob label made
generate()'s `_sync_engine` safety net silently flip back); oracle MD5-diff
guard; all four behaviors pinned as permanent checks in `test_kokoro_ui.py`.

### 14.4 Non-goals (updated)

§2 originally listed "not for speech/voice (all engines)" as a non-goal.
**KOKORO mode makes speech/voice a first-class capability** — the workbench
now handles both SFX (SA3/MOSS) and TTS (Kokoro) from the same UI, timeline,
and history machinery. The non-goal stands for SA3/MOSS (they are not trained
for speech); KOKORO is the voice engine by design.

### 14.5 Known limitations

- **No streaming synthesis** — the HTTP client waits for the full WAV body
  before writing to disk. For very long text this could be a latency issue
  (not measured; typical test phrases are < 10 s audio).
- **Single Kokoro server** — no fallback if `dev.hermes.kokoro-tts` is down;
  the app shows a toast and falls back to a static voice list, but synthesis
  fails with a clear "Cannot connect" error.
- **24 kHz output** — Kokoro-82M runs at 24 kHz natively; the timeline
  resamples to 44.1 kHz for consistency with SA3/MOSS, but the source quality
  is 24 kHz (adequate for speech, not ideal for music).

## 15. Multilane timeline verification (t8, 2026-12-04)

Live end-to-end through the REAL app methods (`_lane_add`, `_tl_add`,
`_tl_save`) on a sandboxed DB — `scripts/verify_multilane.py`, Kokoro
server up on :8770.

**[VERIFIED] measured (run 2026-12-04 17:40):**

- Voice lane 1: Kokoro `af_heart`, text ~14 words → **4.35 s** audio,
  24 kHz mono, rms **0.0475**, synth wall time 0.17–0.20 s (matches t4's
  0.14–0.16 s range).
- SFX lane 2: reused quiet `.cache` wav (`moss_478198_00_7a20f18242b4.wav`,
  48 kHz mono) → **5.00 s**, rms **0.0941**. (The script prefers a quiet
  `.cache` wav ≤ 0.15 rms and longer than the voice line so the mix stays
  under the 1.0 peak; falls back to a numpy 44.1 kHz stereo tone — the SFX
  engine is never loaded.)
- Render (SAVE): **5.000 s** == max(4.35, 5.00) exactly, 44.1 kHz stereo,
  rms **0.1009**; params `{"engine": "timeline", "lanes": 2, clips: 2,
  total_s: 5.0}`; desc `TIMELINE (2)`; library copy written.
- Both lanes audible: head (0–1 s, both lanes playing) rms **0.0997**;
  distinct tail (4.35→5.00 s, SFX lane only) render rms **0.0318** vs
  source tail **0.0521** (ratio 0.61 — inside the 0.2–5.0 sanity band; the
  tail carries the SFX lane, not silence or the other lane); overlap-window
  mix rms **0.1074** > louder single lane **0.0967** → lanes SUM, they do
  not replace each other. Recomputed mix rms matches the saved render
  exactly (0.1009 vs 0.1009).
- Safety scale: exercised on the way — a loud `.cache` MOSS wav (rms 0.275)
  in lane 2 drove the 2-lane sum over peak 1.0 and the SAVE toast said
  `mix peaked — scaled to 1.0` (the render then measures post-scale; the
  quiet-wav preference above keeps the canonical run unscaled so the overlap
  sum-energy check is meaningful).

**[VERIFIED] UI oracle** — `scripts/ui_oracle_timeline.py`: default boot
(SFX mode), screenshot **45,036 bytes** > 30 KB, **boot-twice determinism**
(two independent boots byte-identical, md5 `6a527e7b…`), vision-checked:
`LANE 1 · 0 clips · 0.0s` header, +LANE / PREVIEW / SAVE / CLEAR buttons,
lane-x, placeholder card, no clipping. The shot is byte-identical to the
t7-era SA3 boot shot — expected, the default UI has not changed since; an
oracle that demanded a diff there would be testing the wrong thing (the
t4 kokoro-mode oracle's MD5-diff rule applies only when the UI genuinely
should differ, e.g. via `VRSFX_BOOT_ENGINE`).

**Parking lot (unchanged from t6/t7):** cross-lane chip moves, per-lane
offset, per-lane gain. No new flet landmines hit in t8 (no app.py changes).

## 16. Drag-resize handles (t9, 2026-12-04)

Three pointer-only drag handles (GestureDetector pan, probe-verified on
FLET_APP_WEB — `pan_probe.py` harness, CDP mouse drags):

1. **Timeline card height** — 8 px full-width strip at the TOP of
   `timeline_card` (first child of its Column, so the card-height clamp
   includes it). Pan up = grow: `height = clamp(start_h - dy, 52,
   max(240, page.height - 300))`, applied when |Δ| ≥ 2 px. Double-tap
   resets to 150. Cursor RESIZE_DOWN.
2. **Prompt box height** — 8 px strip directly below the prompt TextField
   (between it and the GENERATE/STOP row). Drag DOWN grows: `lines =
   clamp(start_lines + round(dy / (24·scale)), 2, 30)`; applies
   `min_lines = max_lines = lines` (fixed-height textarea semantics,
   content scrolls beyond). Boot state untouched (min 2 / max 6 until the
   first drag). Cursor RESIZE_DOWN.
3. **INPUT panel width** — 6 px vertical splitter between `left` and
   `mid` in the band Row. Boot width = `clamp(round(page.width·2/7),
   280, 720)` (the old expand=2 proportion, identical look at 1280 px =
   366 px); `left.expand = None` + fixed width, mid/right keep expand
   3/2 and absorb the remainder (fixed + expand children coexist in a
   flet Row). Pan right = wider, clamped [280, 720]. `apply_scale`
   re-clamps left to ≤ 55% of page.width when the window shrinks. Cursor
   RESIZE_LEFT_RIGHT.

**[VERIFIED] stub tests** — `scripts/test_resize_ui.py` (4 groups, all
pass): timeline dy=-100 → 250, clamps 52 / page−300, double-tap → 150;
prompt dy=+48 @ scale 1 → +2 lines, min follows, clamps [2,30], scale 2
→ dy=+96 = +2 lines; splitter dx=+100 → +100 px, clamps [280,720], boot
width = clamp(2/7) at 3 page sizes, apply_scale re-clamp at 1200 px →
660; all three handlers survive `update()` raising RuntimeError.
`test_ui_regressions.py` passes UNCHANGED (no tuple paddings, no
on_change, no canvas, no ft.border.*).

**[VERIFIED] live oracle** — `scripts/ui_oracle_resize.py`: each handle
draged on its OWN fresh boot via CDP mouse events, rendered landmark
measured from the screenshot pixels: timeline top border 563→463
(**+100 px**), prompt field bottom border 99→252 (**+153 px**, the drag
focuses the field → gold focus ring, detector accepts both border
colors), splitter gold x 366→466 (**+100 px**); server alive + http OK
after all three. Vision-confirmed: the prompt field renders ~210 px tall
after the drag (min_lines 6→11 live).

**[VERIFIED] t10 re-verification (2026-12-04, full pass)** — oracle
extended with a `$VRSFX_RESIZE_LOG` app-side event channel (resize
handlers append one JSON line per state change; env absent → zero
overhead, nothing written in normal runs) and a fresh-boot baseline
assertion. Measured on this machine: baseline boot tl_top=563,
prompt bottom=99, splitter x=366, png 41 954 B (>30 KB), **0 resize
events without drags**; timeline drag → 5 events, final height
**250.0 px** (top border 563→463, +100 px); prompt drag → 5 events,
final **lines=11** (field bottom 99→252, +153 px); splitter drag → 5
events, final width **466.0 px** (splitter x 366→466, +100 px); server
alive + http OK after all four boots. Battery at t10: 8/8 test_*.py +
check_voice_fallback (28 ids == live English subset) + verify_multilane
LIVE E2E (render 5.000 s, head rms 0.0997 / tail 0.0318, overlap mix
0.1074 > louder lane 0.0967, params lanes==2, library copy) — all
exit 0.

**Landmines hit while verifying (all in the ORACLE, not the app):**
- A CDP drag over the prompt field fires its tooltip (a light-gray band
  that overlays the field) and FUSES it (gold focus ring replaces the
  gray border) — the measurement must park the mouse before the shot and
  accept both border colors.
- Handle hit areas are the full strip (8 px) but the first mouseMoved
  after mousePressed is what carries the pan_start position; dragging
  from a position a few px outside the strip still works (flet's
  gesture recognizer has slack), so the oracle sweeps a small band.
- One handle's drag must never share a boot with another's measurement
  (the timeline drag's state change confused the prompt probe) — each
  handle gets a fresh app+chrome process pair.

**[VERIFIED] t11 layout persistence (2026-12-04, full pass)** — the three
resize numbers (timeline card height, prompt line count, INPUT panel
width) persist across sessions in a JSON sidecar `.data/ui_layout.json`
(schema `{"timeline_h": float, "prompt_lines": int, "left_w": float}`;
`config.UI_LAYOUT_PATH`, `$VRSFX_UI_LAYOUT` env override — tests sandbox
there, never write the real `.data`). WRITE: one atomic write (temp file +
`os.replace`) per handle's `pan_end` gesture and on the timeline
double-click reset; any write error is swallowed with a single toast/log
line (layout is convenience — never crash the app). READ: in
`App.__init__` BEFORE the controls are built; every value re-clamped to
the t9 handle ranges (52..max(240, page−300) / 2..30 / 280..720) AND the
window rule (left_w ≤ 55 % of page.width at boot); missing file / corrupt
JSON / out-of-range / missing keys degrade PER-FIELD to defaults
(timeline 150, prompt min2/max6, left = 2/7 clamp), unknown keys ignored
(forward compatible). A valid sidecar sets prompt `min_lines = max_lines =
prompt_lines`; a missing/invalid one keeps the historical boot state.
`LAYOUT_LOADED` / `LAYOUT_SAVED` lines go on the `$VRSFX_RESIZE_LOG`
channel so the oracle verifies without screenshots. Stub tests:
`scripts/test_resize_ui.py` 11 groups all pass (round-trip: drag →
sidecar {290, 12, 500} → fresh boot restores all three; corrupt →
defaults + clean rewrite; tl_h 5→52, lines 99→30, left_w 9999→704 at
1280 px (window rule beats LEFT_MAX_W); partial file → per-field
defaults; reset writes timeline_h=150; env override redirects read AND
write; unwritable path → swallowed + toast). LIVE: `ui_oracle_resize.py`
persist pass seeds `{timeline_h: 320, prompt_lines: 9, left_w: 500}` →
boot renders tl_top **393** (563−170, seeded 320 px card), splitter gold x
**500**, prompt field ~9 lines, `LAYOUT_LOADED` logged, seed file
untouched by boot, seed cleaned up; battery 9/9 exit 0 (8 test_*.py +
check_voice_fallback). Oracle landmine added: EVERY oracle boot must set
`VRSFX_UI_LAYOUT` to a sandbox path — the app process has no test
sandbox, so without it the first drag wrote the real `.data/ui_layout.json`
and leaked layout state into every later boot (baseline + all three handle
probes then failed until the stray file was deleted). Also: the seeded
timeline's gold top-edge handle strip is the same color as the splitter
(#C6A43C) and spans the page width, so `splitter_gold_x` must restrict its
scan to the left 60 % of the row, and the timeline/prompt probes must
sweep y bands around the MEASURED landmark (a seeded layout moves both).

## 17. MUSIC engine — live E2E verification + cinematic recipes (m3, 2026-12-04)

The dedicated `stabilityai/stable-audio-3-small-music` checkpoint (m2,
commit b9a5c87) verified end-to-end through the REAL app path, plus the
cinematic prompt-recipe pass. All numbers below measured on this machine
(MacBook Pro M3 Max 128 GB) in this repo's `.venv` on 2026-12-04.

**[VERIFIED] app-path E2E** — `scripts/verify_music_e2e.py` (exit 0;
stub page + REAL EngineClient/engine_cli_music.py host, sandboxed
.cache/.data/.projects + `VRSFX_UI_LAYOUT`):

| step | measured |
|---|---|
| engine switch to MUSIC | knob sync OK, LEN options = 30/45/60/90/120 s, STEPS 8/25/50 (def 25), CFG 1.0/3.0 (def 1.0) |
| 30 s generate (cold host) | wall **12.83 s**, clip rms **0.4960**, 30.000 s exact, 44.1 kHz stereo, not guarded |
| history row | params `{engine: sa3-small-music, steps: 25, cfg: 1.0, mode: mode-a, seed: 630507}`; library copy written |
| auto title | **'Epic Taiko March'** landed from oMLX :8000 (best-effort path works) |
| warm repeat 15 s (2nd consecutive generate) | wall **4.18 s** vs first 15 s **4.58 s** — resident host, no reload (one host PID across both) |
| timeline SAVE (2 lanes: 30 s trailer + 15 s scifi) | render **30.000 s**, 44.1 kHz stereo, rms **0.1870**, params `{engine: timeline, lanes: 2, clips: 2, total_s: 30.0}`; save wall 0.27 s; combiner reproduces the saved rms exactly (0.1870 vs 0.1870); `mix peaked — scaled to 1.0` toast fired (two hot clips summed) |
| resample branch | music sr == 44.1 kHz == target → no-op resample for music clips; the 48 kHz→44.1 kHz branch proven explicitly with a synthetic MOSS-rate wav (88 200 samples out) |
| STOP → cold reload | host PIDs → [] after STOP; next 15 s generate wall **12.13 s** (cold) vs 4.18 s (warm) — host kill/respawn shape intact |

**[VERIFIED] UI oracle** — `scripts/ui_oracle_music.py` (exit 0):
`VRSFX_BOOT_ENGINE=music` boots render the MUSIC mode — screenshot
**42 315 bytes** > 30 KB, **boot-twice determinism** (two independent
boots byte-identical, md5 `1ae61ee6…`), and the shot **differs from the
SA3 default boot shot** (the t4 lesson rule: identical bytes across modes
would mean the switch never rendered). Vision-confirmed: ENGINE knob
reads `MUSIC · small-music (torch)`, LEN **45s**, STEPS **25**, CFG
**1.0**, GENERATE + timeline band intact, no gray/broken regions.

**[VERIFIED] load + timing + RSS** (m3 measurements, this task):

| phase | wall | note |
|---|---|---|
| cold load (model+AE+conditioner, MPS f16) | 4–6 s inside the 12.8 s cold generate | m1 measured 4.2–5.6 s standalone |
| generate 30 s × 1, steps 25, cfg 1.0 | ~3 s warm | m1: 1.1 s batch2 warm |
| generate 15 s × 1, warm | ~1–2 s generate inside a 4.2 s wall | wall includes event round-trip + afplay kickoff |
| resident host RSS after a 30 s job | **1 074–1 075 MB** (`ps` RSS of the still-resident `engine_cli_music.py`, measured twice: 1075.4 / 1074.4 MB) | NOTE: this is the host's resident set AFTER the job — NOT the m1 probe's 5.1 GB peak-RSS figure (that was the probe process's `ru_maxrss` including its own python + sweep overhead). Honest statement: the resident music host holds ~1.07 GB RSS warm; peak during load/generate was not re-measured in m3. [UNVERIFIED: peak RSS] |

**[VERIFIED] cinematic quality pass** — `scripts/probe_music_recipes.py`
(exit 0): three m1 prompt families @ 30 s, steps 25, cfg 1.0, N=4 mode-A
batched, through the real EngineClient/CLI host. Per family: 4/4 clips,
all finite, exact 30.000 s, 44.1 kHz stereo, none guarded, all four RMS
values distinct (batched mode A draws N distinct noises). Wall per family
(batched N=4 + save): trailer **17.84 s**, underscore **10.05 s**, scifi
**9.30 s** (first family pays any residual warmup).

Best clip per family (selection rule: highest rms with clip@0.999 < 0.5%
— trailer-style prompts run hot by nature, so raw loudness alone would
pick the most compressed take), copied to `.projects/library/cinematic/`
(git-ignored data, survives a `.cache` wipe):

| family | prompt | best wav | rms | peak | crest | clip@0.999 |
|---|---|---|---|---|---|---|
| trailer | `Epic orchestral trailer music, massive taiko drums, heroic brass fanfare, rising strings, cinematic percussion, 120 BPM` | `trailer_epic_taiko_brass_120bpm.wav` | 0.2951 | 1.0000 | 10.6 dB | 0.246 % |
| underscore | `Dark ambient cinematic underscore, low strings, sparse piano, tension, slow build, film score` | `underscore_dark_ambient_tension.wav` | 0.1485 | 1.0000 | 16.6 dB | 0.001 % |
| scifi | `Sci-fi cinematic hybrid score, pulsing analog synth, orchestral strings, vast space, 100 BPM` | `scifi_hybrid_synth_orchestral_100bpm.wav` | 0.2872 | 1.0000 | 10.8 dB | 0.170 % |

Full per-variant stats: `.cache/music_recipes/recipe_stats.json` +
`docs/cinematic_recipes.md`. Batched-N divergence confirmed again at
N=4 (pairwise rms spreads 0.027 trailer / 0.025 underscore / 0.057 scifi
within each family — distinct takes, never batch-copies).

**[VERIFIED] offline status** — m1 §8 (probe offline child exit 0, twice)
plus m2's engine_cli_music.py applying the same t5 local rewrite; the m3
E2E ran with the engine children's forced `HF_HUB_OFFLINE=1` and never
touched the hub. AE bundle: 244 `pretransform.*` keys inside the main
ckpt (m1 §3) — the SAME-S standalone fallback never fired.

**[UNVERIFIED]** peak RSS during load/generate (only the warm resident
RSS of 1.07 GB was measured in m3); 90 s / 120 s generates (m1 verified
up to 60 s exact-duration; the 120 s cap traces to
sample_size/sample_rate, not a live generate here); cfg 3.0 through the
app path (m1 measured it standalone: no clip pathology).

## 18. History-collision fix (2026-12-05)

**Report:** PLAY on a HISTORY row sounded like the WORKBENCH clip.

**[VERIFIED] root cause (two mechanisms, both fixed):**

1. **Filename collision.** The engine CLIs named outputs
   `sha256(prompt|seed|i)[:12]` — duration/steps/cfg were NOT in the
   hash. Re-rolling the same prompt+seed at a different duration (the
   live DB shows rows 105/106: "a low deep humming sound…" @ 2.0 s then
   @ 3.0 s, MOSS seed 478198) produced the IDENTICAL filename, so the
   re-roll clobbered the `.cache` wav AND the `.projects/library/` copy
   the older history row pointed at. Evidence: both rows share one
   library path; that file is 288 044 B = exactly 3.0 s @ 48 kHz mono,
   md5-identical to the 10:30 cache file — i.e. the newer take. The
   older row's 2 s audio is gone (overwritten pre-fix; unrecoverable).
   Fix: tag = `sha256(prompt|seed|i|dur|steps|cfg)` in all three CLIs
   (`engine_cli.py`, `engine_cli_moss.py`, `engine_cli_music.py`).
   Live proof: same prompt+seed at 1 s and 2 s through the real
   `engine_cli.py` host → two distinct files
   (`sfx_424242_00_0a0c25abb9ec.wav` / `…_b39c83189fe6.wav`).
   Old filenames keep working (history stores absolute paths); only new
   generates change naming.
2. **Orphaned playback bleed.** `from_history()` / `generate()` replaced
   `self.rows` without `.stop()`-ing the old rows, so an `afplay` child
   kept sounding under the next clip. Fix: `_clear_rows()` (stop-then-
   clear) used by generate, the kokoro voice path, and `from_history`.

**Defense in depth:** `hist_row()` now refuses to clobber an existing
library wav — identical content reuses the copy, different content is
parked under `name~1.ext`, so an older history row can never lose its
audio to a same-name re-roll again.

**[VERIFIED] tests:** `scripts/test_history_collision.py` (20 checks:
MOSS run_job fake-pipe filename uniqueness + determinism, all-3-CLI tag
source scan, hist_row collision guard incl. identical-content reuse,
from_history stop-old-rows + fake-Popen proof the HISTORY wav is the one
played, _clear_rows kills playback) — ALL PASS; battery re-run green
(test_ui_regressions, test_timeline_combine, test_multilane_combine,
test_music_integration 23/23, test_voice_client, test_voice_presets,
test_timeline_ui, test_kokoro_ui, test_resize_ui).

## 19. Prompt-truncation fix (2026-12-05)

**Report:** selecting a clip in HISTORY showed the original prompt cut
off. **Root cause:** truncation was baked into DATA, not just display —
four points lost the tail permanently:

1. `hist_row()` saved the DB prompt column as `prompt[:80]` (live DB
   proof: id 108 stored exactly 80 chars, tail gone).
2. `render_history()` labels used `raw_prompt[:48]` with no ellipsis,
   and the PLAY-restore / timeline-tap / drag-payload closures all
   carried that 48-char fragment; the row tooltip only showed the full
   prompt when a title existed.
3. `_tl_add()` stored chip prompts as `[:40]`.
4. `_tl_save()` desc stored `first_prompt[:48]`.

**Fix — truncation is display-only now:** DB rows, chip dicts, closures,
tooltips, and drag payloads carry the FULL prompt. Row labels ellipsize
honestly (`raw[:48] + "…"` when cut); timeline chip labels ellipsize at
24 chars and the chip Container carries a `tooltip=` with the full text
(`ft.Container.tooltip` verified present in flet 1.1.4). Pre-existing DB
rows keep their truncated tails (data was lost at save time — nothing to
recover); new saves store everything.

**[VERIFIED] tests:** `scripts/test_prompt_truncation.py` (10 checks:
DB full-prompt save, tooltip/label/payload/PLAY-restore fidelity, chip
dict + chip tooltip, TIMELINE desc; fake Popen, sandboxed DBs per test)
— ALL PASS; full battery re-run 10/10 green (incl. test_timeline_ui's
`TIMELINE (2)` desc assertion — prefix unchanged, only the cap removed).
