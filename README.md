# VerboseSFX

A **Mac-local text-to-SFX workbench**. Type a prompt, press GENERATE, and a
local [Stable Audio 3](https://github.com/Stability-AI/stable-audio-3) engine
renders short sound effects — or, with the **MUSIC** engine, 30–120 s cinematic
music cues — on Apple Silicon (MPS). Audition clips in-app, then
export DAW-ready files. No cloud, no subscription — the model runs on your Mac.

> Mac-only by design (Apple-Silicon-first). Linux/Windows are deliberately out
> of scope. The hosted Stable-Audio API is parked, not part of V1.

## How it works

The UI process **never** imports torch. A resident engine host
(`engine_cli.py`) loads the checkpoint **once**, then serves one JSONL job at a
time over stdin/stdout. This keeps model work off the UI thread — nothing that
waits on the model can block the interface.

```
app.py  ──►  engine_client.py  ──stdin (JSONL job)──►  engine_cli.py
 (Flet UI)      (spawns + drains          stdin/event (JSONL)   (only module
                 the child)                                     that imports
                                                                  torch)
```

Three engine hosts sit behind that same JSONL protocol: `engine_cli.py`
(SA3 backend, torch/MPS), `engine_cli_moss.py` (MOSS backend, MLX) and
`engine_cli_music.py` (MUSIC backend, torch/MPS — the dedicated
`stable-audio-3-small-music` checkpoint). A fourth ENGINE option —
**KOKORO · voice (TTS)** — skips the JSONL protocol entirely: it talks
HTTP to a separate Kokoro-82M server (launchd `dev.hermes.kokoro-tts`,
port 8770) and synthesizes speech from plain text. While KOKORO is active
the SFX engine host is stopped (freeing ~5 GB resident torch); switching
back to SA3/MOSS/MUSIC restores everything.

| File | Role |
|------|------|
| `app.py` | Flet UI — layout, generate / play / export / stop verbs, ENGINE switch |
| `engine_client.py` | Spawns and drives the resident engine child (never imports torch) |
| `engine_cli.py` | SA3 host — the **only** module that touches torch / `stable_audio_3`; one process, many jobs |
| `engine_cli_moss.py` | MOSS host — `MOSS-SoundEffect v2.0` via `moss-sfx-mlx` (MLX/Metal, no torch) |
| `engine_cli_music.py` | MUSIC host — `stable-audio-3-small-music` via torch/MPS (same JSONL protocol, 30–120 s cues) |
| `voice_client.py` | Kokoro-82M HTTP client (stdlib only): health, voices, synthesize |
| `audio_utils.py` | WAV read/write, RMS + peak meters, waveform envelopes, resample |
| `config.py` | Paths, engine defaults, MOSS weights resolution, seed-key rule, Kokoro defaults |
| `history_store.py` | SQLite history (`.data/history.db`) + parameter presets |
| `titles.py` | Prompt → 2–4 word clip title via a small oMLX chat model (best effort) |

## Engines

Four interchangeable backends, selected with the **ENGINE** knob:

| | SA3 · small-sfx (torch) | MOSS · v2.0 (MLX) | MUSIC · small-music (torch) | KOKORO · voice (TTS) |
|---|---|---|---|---|
| Model | `stable-audio-3-small-sfx` (433M, adversarially post-trained) | `MOSS-SoundEffect-v2.0` (1.3B DiT, flow-matching) | `stable-audio-3-small-music` (433M, music-specialized) | `Kokoro-82M-bf16` (82M TTS, separate server) |
| Runtime | torch / MPS | `moss-sfx-mlx` (MLX, Metal) | torch / MPS | HTTP → `dev.hermes.kokoro-tts` (:8770) |
| Input | SFX prompt (Freesound-caption recipe) | SFX prompt | cinematic music prompt (genre + mood + BPM) | plain speech text |
| Output | 44.1 kHz stereo | 48 kHz mono | 44.1 kHz stereo | 24 kHz mono wav |
| Knobs | LEN · STEPS · N · CFG · SEED-MODE · seed | same (real CFG/steps) | LEN 30–120 s · STEPS 8/25/50 · CFG 1.0/3.0 · N · SEED-MODE · seed | VOICE · SPEED · PRESET · TEXT |
| CFG | **locked 1.0** — measured: cfg>1 clips the post-trained ckpt | real guidance — 4.0 default, options 1.0–7.0 | 1.0 default; 3.0 optional (measured: no clip pathology on this ckpt) | n/a |
| Steps | 8 (16/32 buy nothing post-trained) | 25–200, default 50 — steps are a real knob | 25 default (8/25/50 options; 50 runs hotter, not better) | n/a |
| Seeds | batched draw: one seed → N distinct variants | deterministic per seed → variants always ladder (`seed + i·1000`), even in Mode A | batched draw: one seed → N distinct variants (mode A) | none (TTS is deterministic per text+voice) |
| Speed | ~2–4 s per 5 s clip (warm) | slower per clip; the first call pays a one-time MLX compile | ~4 s per 15 s clip, ~11 s per 30 s clip (warm, incl. 4–6 s cold load) | ~0.2 s per short phrase (warm) |

**MUSIC mode** is the cinematic-music engine (dedicated
`stabilityai/stable-audio-3-small-music` checkpoint — NOT small-sfx with
tweaked defaults). Selecting it swaps the knob stack: **LEN** becomes the
music presets **30s / 45s / 60s / 90s / 120s** (default 45s, hard cap
120s = the checkpoint's exact `sample_size / sample_rate`), **STEPS**
becomes **8 / 25 / 50** (default 25 — the measured quality/speed knee),
**CFG** becomes **1.0 / 3.0** (default 1.0; unlike the post-trained SFX
checkpoint, cfg 3.0 does NOT clip this one — measured 0.154% vs 0.180%
of samples at the clamp). The prompt hint/tooltip swap to music wording
(genre + mood + BPM descriptors). Clips go through the same
workbench/history/timeline machinery; history params record
`{"engine": "sa3-small-music", …}` so music clips never masquerade as SFX.
Measured wall times through the app's EngineClient path (m3, 2026-12-04):
cold 30 s generate 12.8 s, warm 15 s repeat 4.2 s, post-STOP cold reload
12.1 s. See `docs/cinematic_recipes.md` for prompt recipes and
`docs/music_probe_findings.md` for the full probe.

**MUSIC weights download:** the checkpoint lives in a **gated** HF repo
(`stabilityai/stable-audio-3-small-music`, gated=auto) — you need an
accepted license + a Hugging Face token with access. ~3.5 GB total
(2270 MB main ckpt + 1183 MB bundled t5gemma conditioner). Download with
`scripts/dl_music_weights.py` (token is read from
`~/.cache/huggingface/token` in memory only — never written anywhere).
`config.music_weights_dir()` then resolves it (order: `VRSFX_MUSIC_DIR`
env override → walk the HF cache for a realpath-verified snapshot). The
SAME-S autoencoder is bundled inside the main ckpt (244 `pretransform.*`
keys) — no separate AE download. Once cached, the engine runs fully
offline (forced `HF_HUB_OFFLINE=1`, proven in the m1 probe).

**KOKORO mode** swaps the knob stack: LEN/STEPS/N/CFG/SEED rows hide, and
**VOICE** (English-only: 28 American/British IDs — other server languages
filtered out per Chad 2026-12-04; refreshed live from `GET /v1/voices`;
static fallback list if the server is down), **SPEED** (0.5–1.5×),
**PRESET** (named voice presets — see below) and **TEXT** (quick
speech-text fillers) appear. The prompt hint/tooltip swap to speech-text
wording. Clips land in the same workbench/history/timeline machinery as
SFX clips (a voice clip is a plain wav); history params record
`{"engine": "kokoro-82m", "voice": …, "speed": …}` with no seed. STOP or an
engine switch mid-synthesis discards the stale result via a generation-token
guard. In KOKORO mode STOP only stops playback — there is no local engine
host to kill.

**Voice presets** = named voice+speed combos ("define a voice"). Pick one
from the **PRESET** dropdown to apply its voice + speed to the knobs; type
a name and hit **SAVE** to store the current combo (same name overwrites);
**DEL** removes the selected preset. Presets persist in the `params` table
(`source='voice'`) of `.data/history.db` and survive across sessions.
History delete-all wipes **clips only** — the params table (and your
presets) is deliberately untouched.

**MOSS weights & the oMLX relationship:** oMLX 0.8.5 cannot *serve* this
model (its runtimes are LLM/VLM/TTS/STT — no text-to-audio), but its HF
downloader stores the weights under `~/.omlx/models/mlx-community/`, and
`engine_cli_moss.py` consumes that directory directly. Resolution order:
`VRSFX_MOSS_DIR` env override → oMLX 4-bit → oMLX bf16 → hub repo
(auto-download). The `moss-sfx-mlx` package is GitHub-only (not on PyPI)
and needs `mlx-lm` + `ftfy`, which its metadata forgets to declare — all
pinned in `requirements.txt`.

## Setup

Requires Python 3.13 and an Apple Silicon Mac with the model weights already in
the Hugging Face cache. The engine runs **fully offline** (verified 2026-12-04):
the text conditioner loads from the local `t5gemma-b-b-ul2/` snapshot dir
(`engine_cli.py` rewrites the config's hub `repo_id`/`subfolder` to a local
`model_path`), and the engine children force `HF_HUB_OFFLINE=1` — zero
huggingface.co traffic on load or generate. Escape hatch: `VRSFX_HUB_ONLINE=1`
re-enables hub traffic for debugging.

```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`requirements.txt` pins the exact working set (Flet 1.1.4, torch 2.7.1, and
`stable-audio-3` from the Stability-AI git repo at a fixed commit).

## Run

```bash
.venv/bin/python app.py
```

This launches the desktop app via `FLET_APP_WEB` (desktop chrome + web
renderer). The native `FLET_APP` view paints a blank grey surface on this
machine, so it is intentionally not used.

On first GENERATE the engine cold-loads (a one-time compile front-loads the
first call); repeats stay warm. **STOP** kills the resident host so the next
GENERATE reloads it cleanly.

Env overrides: `VRSFX_KOKORO_URL` (voice server, default
`http://127.0.0.1:8770`) and `VRSFX_BOOT_ENGINE=kokoro|sa3|moss|music`
(boot straight into an engine — used by the headless UI oracle). The
SFX-side overrides (`VRSFX_DEVICE`, `VRSFX_LOAD_TIMEOUT`, `VRSFX_OMLX_URL`,
`VRSFX_TITLE_MODEL`, `VRSFX_MOSS_DIR`, `VRSFX_MUSIC_DIR`) are documented
in their sections.

## Using it

1. Type a prompt — the field grows as you type (**Enter** generates,
   **Shift+Enter** adds a line break).
2. Pick knobs: **ENGINE** (SA3, MOSS, MUSIC, or KOKORO), **LEN** (duration),
   **STEPS**, **N** (variants), **CFG**, **SEED-MODE**, and a **seed key**.
   STEPS/CFG options change meaning per engine — hover for the measured
   semantics. In KOKORO mode the knob stack swaps to **VOICE / SPEED /
   PRESET / TEXT** and the prompt field asks for speech text. PRESET holds
   your named voice combos (SAVE stores the current voice+speed, DEL
   removes one); TEXT fills quick speech samples.
3. Clips appear as playable cards — **PLAY** each through the speakers
   (`afplay`). The first non-guarded clip autoplays when a batch finishes.
4. **EXPORT** writes 44.1 kHz WAV + 48 kHz WAV + m4a/mp3 into
   `.projects/export/`, then reveals the folder in Finder.

### History panel

Every generated clip lands in **HISTORY** (durable copy in
`.projects/library/`). Each row: **PLAY** (afplay), **FIND** (reveal the wav
in Finder), **✕** (delete row + wav). The trash icon in the panel header
wipes all rows — two clicks: the first arms it (red, 4 s fuse). Rows show a
model-generated title when one exists (see *Auto titles*); hover for the
full prompt. PLAY on a history row stops whatever the workbench is
playing first, and a library wav is never overwritten by a re-roll —
a colliding name parks the new take as `name~1.wav` (see IDEA.md §18).

### Timeline (chaining clips)

The bottom band is a timeline. **Drag a history row onto it** — or click the
row's label — to add a clip chip (reorder with ◀ ▶, remove with ✕, **CLEAR**
empties the band). **SAVE** normalizes every chip (mono→stereo, any sample
rate→44.1 kHz) and concatenates them in order into one wav under
`.projects/renders/`, logs it to history as `TIMELINE(n)`, and reveals the
file. **PREVIEW** plays the same mix through the speakers without saving.
Source clips are never modified.

Since t6 the timeline is **multilane**: lanes run **in parallel, all starting
at t=0** — each lane concatenates its own chips end-to-end (per-lane
chaining), lanes never chain into each other. The model is `self.lanes` (a
list of chip lists, lane 1 = the primary list that click-to-add and
drag-drop target). Each lane is normalized and concatenated independently,
then lanes are zero-padded to the longest and **summed** into one float32
stereo mix. If the sum peaks above 1.0 the whole mix is safety-scaled to
1.0 and the SAVE/PREVIEW toast says so (`mix peaked — scaled to 1.0`). The
flat `timeline_items` attribute is kept as an alias for lane 1 so pre-t6 UI
code keeps working. Lane ops: `_lane_add()` (cap 6, toast at cap),
`_lane_remove(i)` (drops the lane + its chips; files stay on disk/history),
`_tl_add(path, prompt, lane=0)`. SAVE history params gain `"lanes": k`; the
`TIMELINE(n)` desc count stays the total chip count.

Since t7 the band is a **vertically scrolling column of lane rows**: each row
has a small header (`LANE n · k clips · Xs`) with an ✕ that drops that lane
(chips leave the timeline, files stay in history; the last lane is cleared
instead of removed), and a horizontally scrolling chip strip that is its own
`DragTarget` (group `sfx-clip`) — a drop lands in **that** lane. The header
gains a **+ LANE** button; click-to-add from history still lands in lane 1.
The card boots at a fixed 150 px height (the lane column scrolls inside it —
a taller card measurably clipped the SEED row in the 1280×800 oracle shot)
but t9 made it user-resizable: an 8 px handle strip on the card's top edge
drags the height (52 px .. page−300 px, double-click resets to 150).
Chip ◀ ▶ / ✕ act within their own lane only; cross-lane moves are a parking
lot (together with per-lane offset and per-lane gain — see IDEA.md §15).
Tests: `scripts/test_timeline_ui.py` (stub-page harness, 6 groups).
Verified live end-to-end by `scripts/verify_multilane.py` (real Kokoro
voice clip + SFX wav through `_lane_add`/`_tl_add`/`_tl_save` on a sandboxed
DB: duration == max lane length, both lanes audible in the mix, params
`lanes==2`, library copy written) and `scripts/ui_oracle_timeline.py`
(headless Chrome CDP render check of the lane band).

### Auto titles

After every generation (and every timeline SAVE) a background thread asks a
small oMLX chat model — `mlx-community--Phi-3.5-mini-instruct-4bit` by
default — for a 2–4 word name for the clip; the history row then shows the
title with the full prompt in its tooltip. Best effort by design: oMLX down,
timeout, or a rambling answer all fall back to the raw prompt, and nothing
ever blocks generation. Override with `VRSFX_OMLX_URL` / `VRSFX_TITLE_MODEL`.

### Seed modes

- **Mode A · one-seed** — every variant shares one seed (the batch reproduces
  as a unit). Rendered as a single batched engine call.
- **Mode B · per-variant (ladder)** — one seed per variant, on a `+1000`
  stride within a `1e6` space.

The seed key is `sha256(seed_str | engine | mode | variant)`, so two prompts
with the same seed string never collide. Seeds are plain ints in the `1e6`
space. (Note: bitwise same-seed equality on MPS is RNG luck, not a guarantee —
reproducibility is gated on RMS, not `torch.equal`.)

### Getting good prompts (measured on this engine)

The small-sfx checkpoint is adversarially post-trained for fast 8-step
inference — prompt adherence comes from the TEXT, not from cranking knobs:

- **CFG stays at 1.0.** Measured 2026-12-04 (9-clip A/B): cfg 3.0 pins peaks
  at full scale, cfg 7.0 clips ~9% of samples (audible distortion). The knob
  is 1.0-only for this reason. Upstream's "try 7.0 for stronger adherence"
  targets the `-base` checkpoints, not post-trained ones.
- **Steps > 8 buys nothing measurable** on post-trained checkpoints (~50
  steps is for `-base` variants). 8 is the sweet spot; 16/32 just cost time.
- **Write Freesound-style captions.** The model trained on Freesound /
  AudioSparx audio + metadata; thin prompts land out-of-distribution. The
  official SFX recipe: **`TrackType: SFX`** tag + core source + the action +
  mic/production character. Measured: *"ocean waves lapping"* → bass-heavy
  rumble; a recipe caption → balanced field-recording texture.
- **Match duration to the sound.** Rhythmic ambience (lapping waves, rain)
  needs 10–15 s to establish its pattern; one-shots want 1–3 s.
- **Roll and pick.** The model won't output the same thing twice — one plain
  prompt measured peak 0.10 one roll and 0.59 another. N=4 in Mode A renders
  four distinct takes of one prompt in a single batched call.

### Keyboard

- **Enter** (prompt field) — generate · **Shift+Enter** — new line
- **Space** — play/stop clip 1 (when a text field is not focused)
- **Cmd/Ctrl + 1–4** — play/stop variant 1–4
- **F2** — stop everything

### Resizing the UI

Three pointer-only drag handles (t9) let you re-fit the workbench without
touching any knob:

1. **Timeline card height** — the 8 px strip across the top of the TIMELINE
   card. Drag **up** to grow the card; clamped to 52 px .. (window height −
   300 px). **Double-click** the strip to reset to the 150 px default.
2. **Prompt box height** — the 8 px strip directly under the prompt field.
   Drag **down** to give the field more lines (2–30, one line ≈ 24 px at the
   current scale); the field behaves like a fixed-height textarea and scrolls
   beyond its visible lines. Boot state is untouched (min 2 / max 6) until
   the first drag.
3. **INPUT panel width** — the 6 px vertical splitter between INPUT and
   WORKBENCH. Drag **right** to widen the INPUT column; clamped to 280–720 px
   (boot ≈ 2/7 of the window, 366 px at 1280 px). Shrinking the window
   re-clamps the panel to ≤ 55 % of the page width so WORKBENCH/CONTEXT never
   collapse.

Resizes are **persisted across sessions** (t11): the three numbers —
timeline card height, prompt line count, INPUT panel width — are written to
a JSON sidecar (`.data/ui_layout.json`) at the end of every drag gesture
and on the timeline double-click reset. A fresh boot restores them (each
value re-clamped to the handle ranges and the ≤ 55 % window rule, so a
corrupt or stale file can never break the layout). **To reset:** delete
`.data/ui_layout.json`, or double-click the timeline handle (writes the
150 px default back). This is session-local UI state — not a preset
(presets live in the history database). Verified live by
`scripts/ui_oracle_resize.py` (headless CDP drags on fresh boots,
screenshot geometry + the optional `$VRSFX_RESIZE_LOG` event channel: with
that env set, every resize-handler state change — and `LAYOUT_SAVED` /
`LAYOUT_LOADED` — appends one JSON line; used by the oracle, absent in
normal runs).

## Project layout (runtime state — git-ignored)

```
.cache/          scratch wavs + engine.log (wiped any time)
.data/           history.db (durable generation history)
                 ui_layout.json (t11: persisted resize layout — delete to reset)
.projects/
  library/       durable clip copies (survive a cache wipe)
  export/        EXPORT output
  renders/       timeline SAVE mixes
```

## Docs

- `IDEA.md` — the spec of record (engine facts, design decisions, evidence
  tags `[VERIFIED]` / `[UNVERIFIED]`).
- `FACTS_AUDIT.md` — audit of measured engine behaviour.
- `scripts/smoke_engine.py` — engine probe: load, generate, duration/shape,
  duplicate-RMS, and timing checks. Run it to re-verify the engine on a new
  machine.
- `scripts/test_timeline_combine.py` — headless timeline test: sample-rate
  read, resample, combine math, SAVE→history flow on a temp DB, missing-file
  guards. No torch/Flet/engine needed.
- `scripts/test_ui_regressions.py` — headless source-scan guards for proven
  flet 1.1.4 UI landmines: tuple `padding=(…)` (discards the scene → gray
  window), silent `.on_change` no-ops, CanvasKit gray slabs, nonexistent
  `ft.border.*` functions. No torch/Flet needed.
- `scripts/test_voice_client.py` — offline Kokoro HTTP client tests against a
  fake server (synthesize success/error/refused, voices parse, label decoder).
- `scripts/test_kokoro_ui.py` — headless integration test for the KOKORO
  engine mode: stub page + fake Kokoro server; verifies engine switch UI,
  voice list refresh + fallback, generate → ClipRow/history/params, token
  guard (STOP / engine switch discard stale results), stop_all semantics,
  and the server-down error path. No torch/Flet needed.
- `scripts/test_voice_presets.py` — headless test for named voice presets
  (t3): `load_presets` source filter, `upsert_preset` same-name overwrite,
  delete, preset persistence across app instances, save/apply/delete flows,
  and History delete-all leaving the params table intact.
- `scripts/smoke_voice.py` — live smoke test against the real Kokoro server
  on :8770 (health, voices, synthesize, wav decode + rms).
- `scripts/smoke_voice_2.py` — second live smoke with a different voice
  (bm_george) to verify different timbres render correctly.
- `scripts/verify_timeline_voice.py` — live timeline render: voice clip
  (24 kHz mono) + SA3 clip (44.1 kHz stereo) → 44.1 kHz stereo output via
  the `_tl_combine` algorithm. Proves the voice→timeline path works.
- `scripts/verify_multilane.py` — t8 LIVE end-to-end for the multilane
  timeline: real Kokoro voice clip (:8770, af_heart) in lane 1 + a quiet
  `.cache` SFX wav (or a numpy-synthesized 44.1 kHz stereo tone — the SFX
  engine is never loaded) in lane 2, built through the real App methods on
  a stub page with a sandboxed DB, then SAVE and verify: duration ==
  max(lane lengths) ±0.1 s, both lanes audible (distinct-tail energy vs
  the source's own tail + overlap sum-energy > louder single lane),
  params `lanes==2`, library copy. Prints every measured number; needs the
  Kokoro server up.
- `scripts/ui_oracle_timeline.py` — t8 headless UI oracle for the t7 lane
  band: default boot (no `VRSFX_BOOT_ENGINE`), screenshot > 30 KB, and a
  boot-twice determinism check (two independent boots must be
  byte-identical — a flaky/partial render differs). Lane *logic* lives in
  `test_timeline_ui.py`; this only proves the pixels render. The shot is
  expected to match the older SA3 boot shot byte-for-byte (default UI
  unchanged since t7) — identical there is the PASS signal, not a fail.
- `scripts/ui_oracle_kokoro.py` — headless UI oracle: launches app with
  `FLET_FORCE_WEB_SERVER=1`, drives it via Chrome CDP, screenshots, and
  verifies KOKORO-mode UI renders (not gray/blank box) by checking PNG size
  (>30 KB = structured render). Per the sfx-verbose-sfx skill's
  windowless-UI-test pattern.
- `scripts/test_resize_ui.py` — t9/t11 headless test for the three
  drag-resize handles (stub-page harness): timeline card height (pan up =
  grow, clamps 52..page-300, double-tap resets to 150), prompt box height
  (drag down = more lines, 24px·scale per line, clamps 2..30, min_lines
  follows), INPUT panel width splitter (boot = clamp(2/7 of page width),
  clamps 280..720, apply_scale re-clamps to ≤55% of page width), and
  exception safety (update() raising must not propagate out of a pan
  handler). t11 adds the layout-persistence groups: round-trip (drag →
  sidecar → fresh boot restores), corrupt JSON → defaults, out-of-range
  clamps on load, missing keys → per-field defaults, double-click reset
  writes defaults, `VRSFX_UI_LAYOUT` env override, and unwritable-path
  swallow (all sandboxed — never writes the real `.data`).
- `scripts/ui_oracle_resize.py` — t9/t10/t11 LIVE oracle: boots the real
  app headless, CDP mouse-drags each handle on its OWN fresh boot, and
  measures the rendered landmark (timeline top border, prompt field bottom
  border, splitter gold x). Each boot also sets `$VRSFX_RESIZE_LOG` so the
  app-side event log is asserted (height 150→250, lines 6→11, width
  366→466); a fourth fresh-boot baseline pass asserts the pre-change
  layout (tl_top 563, prompt bottom 99, splitter x 366, >30 KB png, zero
  drag events); a fifth pass seeds `.cache/ui_layout_seed.json`
  (`VRSFX_UI_LAYOUT` redirect) and asserts the seeded layout restores on
  boot via `LAYOUT_LOADED` + screenshot geometry (tl_top 393, splitter x
  500), then cleans the seed up. All boots sandbox the layout path so no
  oracle run ever writes the real `.data/ui_layout.json`. All three handles
  must grow, the baseline + persist passes must match, and the server must
  survive.
- `docs/voice-research.md` — local voice-model research (2026-12-04):
  Kokoro-82M already serving on :8770 (54 voices, measured latencies),
  oMLX kitten-tts verdict, F5-TTS-MLX cloning alternative, integration
  sketch + open questions.
- `docs/music_probe_findings.md` — the m1 MUSIC probe (2026-12-04):
  weights state, model_config facts, AE bundle, load/generate timing
  table, prompt-family stats, cfg + steps sweeps, offline proof, seed
  mode, working recipes. Every number [VERIFIED] unless tagged.
- `docs/cinematic_recipes.md` — the m3 cinematic prompt-recipe pass
  (2026-12-04): three prompt families at 30 s, N=4 each through the real
  CLI host, per-family rms/peak/crest/clip stats, the selected library
  wavs, and the prompt-style lessons that actually hold for music.
- `scripts/dl_music_weights.py` — gated-repo weights download
  (`stabilityai/stable-audio-3-small-music`, ~3.5 GB) with realpath size
  verification. Token read from `~/.cache/huggingface/token` in memory.
- `scripts/probe_music.py` / `scripts/probe_clipstats.py` — the m1 probe
  scripts (exit 0/1/2, self-spawning offline child).
- `scripts/verify_music_e2e.py` — m3 LIVE E2E through the app's real
  EngineClient path: 30 s generate (clip event, PLAY card, history row
  with `engine=sa3-small-music`, auto-title), 2-lane timeline SAVE
  render, warm-repeat timing, STOP→cold-reload shape. Sandboxed
  .cache/.data/.projects + `VRSFX_UI_LAYOUT`; needs the real weights.
- `scripts/ui_oracle_music.py` — m3 headless UI oracle:
  `VRSFX_BOOT_ENGINE=music` boot, screenshot >30 KB, boot-twice
  determinism, and the mode-diff check against the SA3 default shot
  (identical bytes across modes = the switch never rendered).
- `scripts/probe_music_recipes.py` — m3 cinematic quality pass: the
  three prompt families at 30 s, N=4 each, through the real CLI host;
  per-variant stats + best-clip selection into
  `.projects/library/cinematic/`.
- `scripts/test_history_collision.py` — regression test for the
  2026-12-05 history bug (PLAY on a HISTORY row sounded like the
  WORKBENCH clip): engine tag hashes now include dur/steps/cfg so a
  re-roll can never reuse an existing filename; `hist_row` refuses to
  clobber a library wav (different content → `name~1.ext`, identical →
  reuse); rows are stopped before replacement (`_clear_rows`). Stub-page
  harness, fake pipe + fake Popen — no engine, no audio, no network.
- `scripts/test_prompt_truncation.py` — regression test for the
  2026-12-05 prompt-truncation bug (HISTORY showed cut-off prompts):
  DB rows, chip dicts, closures, and tooltips all carry the FULL prompt
  now; truncation is display-only with honest `…` ellipses (row label
  48, chip label 24 + chip tooltip). Stub-page harness, fake Popen.

## AI Assistance

This codebase is developed with AI agents — including the 2026-12-04
gray-box fix, button-label styling, UI regression guards, and the voice
research doc:

- **Agent framework:** Hermes Agent (Nous Research) **v0.23.5 (2026.9.24,
  build a428f5344f77, stable)** — interactive debugging sessions plus a
  kanban-dispatched multi-agent workflow (dispatcher + worker profiles)
  for the task board.
- **Model:** `Qwen4-35B-A3B-8bit`, served locally through oMLX
  (127.0.0.1:8000) on a MacBook Pro M3 Max / 128 GB — all inference
  stays on-device.
- **Method:** windowless repro harness (`FLET_FORCE_WEB_SERVER` + headless
  Chrome CDP screenshots), commit bisect, and source-scan regression tests
  (`scripts/test_ui_regressions.py`) — every fix verified by rendered
  output, not inspection.

## License

Personal project — see repository owner for terms.