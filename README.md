# VerboseSFX

A **Mac-local text-to-SFX workbench**. Type a prompt, press GENERATE, and a
local [Stable Audio 3](https://github.com/Stability-AI/stable-audio-3) engine
renders short sound effects on Apple Silicon (MPS). Audition clips in-app, then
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

| File | Role |
|------|------|
| `app.py` | Flet UI — layout, generate / play / export / stop verbs |
| `engine_client.py` | Spawns and drives the resident `engine_cli.py` child (never imports torch) |
| `engine_cli.py` | The **only** module that touches torch / `stable_audio_3`; one process, many jobs |
| `audio_utils.py` | WAV read/write, RMS + peak meters, waveform envelopes, resample |
| `config.py` | Paths, engine defaults, and the seed-key rule |
| `history_store.py` | SQLite history (`.data/history.db`) + parameter presets |

## Setup

Requires Python 3.13 and an Apple Silicon Mac with the model weights already in
the Hugging Face cache (see `IDEA.md` §3 — the engine runs **online** by design
to resolve the text conditioner).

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

## Using it

1. Type a prompt, press **Enter** (or GENERATE).
2. Pick knobs: **LEN** (duration), **STEPS**, **N** (variants), **CFG**,
   **SEED-MODE**, and a **seed key**.
3. Clips appear as playable cards — **PLAY** each through the speakers
   (`afplay`). The first non-guarded clip autoplays when a batch finishes.
4. **EXPORT** writes 44.1 kHz WAV + 48 kHz WAV + m4a/mp3 into
   `.projects/export/`, then reveals the folder in Finder.

### Seed modes

- **Mode A · one-seed** — every variant shares one seed (the batch reproduces
  as a unit). Rendered as a single batched engine call.
- **Mode B · per-variant (ladder)** — one seed per variant, on a `+1000`
  stride within a `1e6` space.

The seed key is `sha256(seed_str | engine | mode | variant)`, so two prompts
with the same seed string never collide. Seeds are plain ints in the `1e6`
space. (Note: bitwise same-seed equality on MPS is RNG luck, not a guarantee —
reproducibility is gated on RMS, not `torch.equal`.)

### Keyboard

- **Space** — play/stop clip 1 (when a text field is not focused)
- **Cmd/Ctrl + 1–4** — play/stop variant 1–4
- **F2** — stop everything

## Project layout (runtime state — git-ignored)

```
.cache/          scratch wavs + engine.log (wiped any time)
.data/           history.db (durable generation history)
.projects/
  library/       durable clip copies (survive a cache wipe)
  export/        EXPORT output
```

## Docs

- `IDEA.md` — the spec of record (engine facts, design decisions, evidence
  tags `[VERIFIED]` / `[UNVERIFIED]`).
- `FACTS_AUDIT.md` — audit of measured engine behaviour.
- `scripts/smoke_engine.py` — engine probe: load, generate, duration/shape,
  duplicate-RMS, and timing checks. Run it to re-verify the engine on a new
  machine.

## License

Personal project — see repository owner for terms.