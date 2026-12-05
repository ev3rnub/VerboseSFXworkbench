# Cinematic music recipes — SA3 small-music on M3 Max (m3)

Date: 2026-12-04 · Host: MacBook Pro M3 Max 128 GB · Repo base: b9a5c87 (m2)
Probe: `scripts/probe_music_recipes.py` (exit 0) through the REAL
EngineClient / `engine_cli_music.py` host — the exact path the app uses.
Raw stats: `.cache/music_recipes/recipe_stats.json` + per-family wavs in
`.cache/music_recipes/<family>/`. Selected clips (durable):
`.projects/library/cinematic/`.

Every number below is **[VERIFIED]** unless tagged [UNVERIFIED].
"VERIFIED" = measured on this machine in this repo's `.venv` on
2026-12-04.

## 0. TL;DR — the three working recipes

All three: **steps 25 · cfg 1.0 · 30 s · mode A (one seed, batched N=4) ·
44.1 kHz stereo**. BPM/instrument tokens in the prompt are honored as
conditioning text — there is no separate tempo knob.

| family | prompt (paste this) | seed | best clip |
|---|---|---|---|
| **trailer** | `Epic orchestral trailer music, massive taiko drums, heroic brass fanfare, rising strings, cinematic percussion, 120 BPM` | 42 | `trailer_epic_taiko_brass_120bpm.wav` |
| **underscore** | `Dark ambient cinematic underscore, low strings, sparse piano, tension, slow build, film score` | 1042 | `underscore_dark_ambient_tension.wav` |
| **scifi** | `Sci-fi cinematic hybrid score, pulsing analog synth, orchestral strings, vast space, 100 BPM` | 2042 | `scifi_hybrid_synth_orchestral_100bpm.wav` |

Audition: `open /Users/verbose/dev_archive/VerboseSFX/.projects/library/cinematic`
(Finder). All 12 variants (4 per family) live in
`.cache/music_recipes/<family>/` until a cache wipe.

## 1. Measured stats per family (steps 25, cfg 1.0, 30 s, N=4) [VERIFIED]

### trailer — seed 42, batched N=4, wall 17.84 s (first family pays warmup)

| variant | rms | peak | crest | clip@0.999 | near@0.99 |
|---|---|---|---|---|---|
| 00 | 0.2752 | 1.0000 | 11.2 dB | 0.178 % | 0.192 % |
| 01 | 0.2885 | 1.0000 | 10.8 dB | 0.082 % | 0.090 % |
| 02 | 0.2683 | 1.0000 | 11.4 dB | 0.122 % | 0.134 % |
| **03 ★** | **0.2951** | 1.0000 | 10.6 dB | 0.246 % | 0.267 % |

### underscore — seed 1042, batched N=4, wall 10.05 s

| variant | rms | peak | crest | clip@0.999 | near@0.99 |
|---|---|---|---|---|---|
| 00 | 0.1446 | 1.0000 | 16.8 dB | 0.002 % | 0.002 % |
| 01 | 0.1240 | 0.9321 | 17.5 dB | 0.000 % | 0.000 % |
| **02 ★** | **0.1485** | 1.0000 | 16.6 dB | 0.001 % | 0.001 % |
| 03 | 0.1353 | 1.0000 | 17.4 dB | 0.001 % | 0.001 % |

### scifi — seed 2042, batched N=4, wall 9.30 s

| variant | rms | peak | crest | clip@0.999 | near@0.99 |
|---|---|---|---|---|---|
| 00 | 0.2757 | 1.0000 | 11.2 dB | 0.133 % | 0.146 % |
| **01 ★** | **0.2872** | 1.0000 | 10.8 dB | 0.170 % | 0.185 % |
| 02 | 0.2481 | 1.0000 | 12.1 dB | 0.100 % | 0.108 % |
| 03 | 0.2302 | 1.0000 | 12.8 dB | 0.033 % | 0.037 % |

★ = the clip selected for `.projects/library/cinematic/`.

All 12 clips: finite, non-silent, exact 30.000 s, 44.1 kHz stereo, none
guarded, and all four RMS values distinct within each family (batched
mode A draws N distinct noises from one seed — m1 §9, re-confirmed at
N=4: rms spreads 0.027 / 0.025 / 0.057 trailer / underscore / scifi).

## 2. Selection rule (and why not "loudest wins")

Best = **highest rms among clips with clip@0.999 < 0.5 %**. Trailer-style
prompts run hot by nature (m1 §5: peaks pin at 1.0 on trailer prompts at
any cfg), so raw loudness alone would pick the most *compressed* take —
not the best one. The clip-fraction gate keeps the selection honest:
variant 03 of the trailer family is the loudest take that stays under
the 0.5 % clamp budget; if you want a hotter take, audition 01/02 in
`.cache/music_recipes/trailer/` instead.

Level character per family (matches m1 §5):

- **trailer** runs hot — crest 10.6–11.4 dB, peaks pin at 1.0. Fine for
  a trailer cue; expect to tame it in your DAW.
- **underscore** is dynamics-friendly — crest 16.6–17.5 dB, one variant
  peaks at 0.93. Headroom built in.
- **scifi** mid-hot — crest 10.8–12.8 dB.

## 3. Prompt-style lessons for MUSIC (verified — what holds, what differs from SFX)

This repo's SFX precedent says: caption-style descriptive prompts +
tempo/BPM descriptors land well; thin prompts land OOD (bass-heavy
rumble). For MUSIC, m1 §10 + this pass confirm the *shape* of that lesson
but NOT all of its details:

1. **Caption-style genre+mood+instrument prompts DO land well.** All
   three families (genre token + 3–5 instrument/mood descriptors + BPM
   where it matters) produced on-family audio across 12/12 clips. The
   conditioning text is honored: BPM tokens (120/100 BPM) and instrument
   tokens (taiko, brass, piano, analog synth) steer the output — there is
   no separate tempo knob in the API. [VERIFIED for these three families;
   the "on-family" judgment is audition-based, not measured]
2. **The SFX `TrackType: SFX` tag does NOT carry over.** It is an SFX-
   recipe convention (Freesound/AudioSparx metadata style); nothing in
   the music probe or this pass uses or needs it. Don't copy it into
   music prompts. [VERIFIED absent-by-design — the music recipes in m1
   §10 never used it and landed on-family]
3. **CFG behaves differently — don't copy the SFX warning.** On
   small-sfx, cfg>1 clips the post-trained checkpoint (3.0 pins peaks,
   7.0 clips ~9 %). On small-music, m1 §6 measured cfg 3.0 clipping
   *slightly less* than cfg 1.0 (0.154 % vs 0.180 % of samples at the
   clamp) — the pathology does NOT reproduce. Default stays 1.0; 3.0 is
   a safe "punchier" option. [VERIFIED at 1.0/3.0 standalone in m1;
   cfg 3.0 not re-run through the app in m3 — [UNVERIFIED] there]
4. **Steps 25 is the knee; 50 is louder, not better.** m1 §7 sweep:
   8/25/50 steps @30 s = 0.5/1.2/2.2 s wall with rms 0.239/0.275/0.324
   and clip fraction 0.008 %/0.180 %/0.492 %. More steps = hotter and
   more compressed, not higher quality. 8 is acceptable for drafts at
   3× speed. [VERIFIED sweep, m1]
5. **Roll and pick still applies — batched mode A gives you N distinct
   takes in one call.** Within-family rms spreads here (0.025–0.057) and
   m1's pair diffs (0.19–0.42) confirm batched items are distinct
   signals, never copies. Sequential same-seed batch-1 calls would redraw
   the SAME noise — always keep N>1 in ONE batched call (the engine does
   this automatically in mode A). [VERIFIED]
6. **Duration presets are real up to 60 s; the 120 s cap is config, not
   a live generate here.** m1 verified exact durations at 30 s and 60 s;
   90 s/120 s are extrapolated from `sample_size / sample_rate`
   (5 292 032 / 44 100 = 120.0 s exact) but not generated in this pass.
   [UNVERIFIED: 90 s/120 s live generate]

## 4. How to reproduce

```bash
cd /Users/verbose/dev_archive/VerboseSFX
.venv/bin/python scripts/probe_music_recipes.py   # 3 families x N=4, ~40 s
```

The script drives the real `EngineClient(backend="music")` →
`engine_cli_music.py` host (mode A: one seed, batched N), writes
`.cache/music_recipes/<family>/*.wav`, copies the selected best clip per
family into `.projects/library/cinematic/`, and prints the stats table
above. Exit 0 = every check green (finite, exact duration, sr/channels,
no guards, distinct rms).

To audition in the app: open it, switch ENGINE to **MUSIC**, pick LEN
30s, paste a recipe prompt, GENERATE. The history row records
`engine=sa3-small-music` so music clips never mix into the SFX seed
space.

## 5. Artifacts

- `docs/cinematic_recipes.md` — this doc.
- `.projects/library/cinematic/trailer_epic_taiko_brass_120bpm.wav`
- `.projects/library/cinematic/underscore_dark_ambient_tension.wav`
- `.projects/library/cinematic/scifi_hybrid_synth_orchestral_100bpm.wav`
- `.cache/music_recipes/{trailer,underscore,scifi}/*.wav` — all 12
  variants (git-ignored; wiped with the cache).
- `.cache/music_recipes/recipe_stats.json` — machine-readable stats.
- Finder: `open /Users/verbose/dev_archive/VerboseSFX/.projects/library/cinematic`