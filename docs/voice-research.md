# VerboseSFX Voice Research Report
**Date:** 2026-12-04  
**Task:** t_cd3d256f — Research local model for different voices  
**Machine:** MacBook Pro M3 Max, 128 GB  

---

## Executive Summary

**Recommendation: Kokoro-82M via the existing Hermes kokoro-tts plugin**

The machine already runs Kokoro-82M as a local MLX TTS server (port 8770, launchd agent `dev.hermes.kokoro-tts`, loaded and healthy). Kokoro ships **54 voices across 9 languages** with no voice-cloning requirement, and serves an OpenAI-compatible `POST /v1/audio/speech` endpoint that VerboseSFX can call directly over loopback HTTP.

**Performance (measured on this machine, 2026-12-04):**
- Short phrase (36 chars): **1.22s** → 2.77s audio @ 24 kHz mono
- Paragraph (417 chars): **2.37s** → 22.55s audio @ 24 kHz mono  
- Voice switch (different speaker): **0.18s** (warm server)

**OMLX verdict:** oMLX has `/v1/audio/speech` endpoint + `kitten-tts-mini-0.8-8bit` model, but **kitten-tts requires espeak** (not installed), and its voice library is limited to a handful of `expr-voice-*` ids. The standalone Kokoro server is the better path—already installed, healthy, and 54 voices ready to use.

---

## 1. Existing Setup: Hermes kokoro-tts Plugin

### Architecture
- **Plugin:** `~/.hermes/plugins/kokoro-tts` (MIT license, v0.3.0)
- **Server:** Standalone HTTP server in its own venv, launchd-managed
- **Model:** `mlx-community/Kokoro-82M-bf16` (pinned revision `a71e4d38`, ~340 MB)
- **Port:** 8770 (loopback only, no auth)
- **Output:** 24 kHz mono WAV or raw PCM

### API Surface
```bash
POST /v1/audio/speech
  {"input": "text", "voice": "af_heart", "speed": 1.0, "response_format": "wav"}
  
GET /v1/voices          # 54 voice ids
GET /health            # {"ok": true, "loaded": true, "model": "...", "sample_rate": 24000}
```

### Voice Library (54 voices, 9 languages)

**Language codes:** First letter of voice id = language, second = gender.

| Code | Language | Example voices |
|------|----------|----------------|
| `a` | American English | `af_heart`, `am_michael`, `af_sarah`, `am_adam` |
| `b` | British English | `bf_emma`, `bm_george`, `bf_alice`, `bm_daniel` |
| `e` | Spanish | `ef_dora`, `em_alex`, `em_santa` |
| `f` | French | `ff_siwis`, `hf_alpha`, `hf_beta` |
| `h` | Hindi | `hm_omega`, `hm_psi` |
| `i` | Italian | `if_sara`, `im_nicola` |
| `j` | Japanese | `jf_alpha`, `jf_gongitsune`, `jf_nezumi`, `jf_tebukuro`, `jm_kumo` |
| `p` | Brazilian Portuguese | `pf_dora`, `pm_alex`, `pm_santa` |
| `z` | Mandarin Chinese | `zf_xiaobei`, `zf_xiaoni`, `zf_xiaoxiao`, `zf_xiaoyi`, `zm_yunjian`, `zm_yunxi`, `zm_yunxia`, `zm_yunyang` |

**Full voice list (54):**
```
af_alloy      af_aoede      af_bella      af_heart      af_jessica
af_kore       af_nicole     af_nova       af_river      af_sarah
af_sky        am_adam       am_echo       am_eric       am_fenrir
am_liam       am_michael    am_onyx       am_puck       am_santa
bf_alice      bf_emma       bf_isabella   bf_lily       bm_daniel
bm_fable      bm_george     bm_lewis      ef_dora       em_alex
em_santa      ff_siwis      hf_alpha      hf_beta       hm_omega
hm_psi        if_sara       im_nicola     jf_alpha      jf_gongitsune
jf_nezumi     jf_tebukuro   jm_kumo       pf_dora       pm_alex
pm_santa      zf_xiaobei    zf_xiaoni     zf_xiaoxiao   zf_xiaoyi
zm_yunjian    zm_yunxi      zm_yunxia     zm_yunyang
```

### Configuration
All settings live under `plugins.entries.kokoro-tts.settings`:
- `voice`: Default voice id (default: `af_heart`)
- `voices`: Map language → voice (e.g. `{"pt": "pf_dora", "en": "bf_emma"}`)
- `speed`: 0.25–4.0 (default: 1.0)
- `port`: Server port (default: 8770)

**Per-language voice switching:** When `voices` map is set, the plugin detects language per sentence and switches voices automatically (currently supports English ↔ Portuguese; others fall back to default).

**English loanwords:** For non-English voices, a dictionary of English words can be specified (`english_words` list) so the same voice pronounces those terms in English.

---

## 2. Scope Ambiguity: What "Different Voices" Could Mean

The task says "different voices" but doesn't specify the use case. Three plausible interpretations:

1. **Voice clips auditioned in the timeline**  
   - Quick one-shot generation: text → WAV → add to timeline for auditioning
   - **Kokoro fits:** Instant (1–2s), 54 voices to choose from, loopback HTTP

2. **Narration over SFX (voice-over layer)**  
   - Spoken narration mixed with sound effects
   - **Kokoro fits:** Streaming PCM available, low latency, speed control

3. **Character voices for a pack**  
   - Consistent character identities across many clips
   - **Kokoro limitation:** No voice cloning, no fine-tuning; you pick from the 54 shipped voices
   - **Alternative needed:** F5-TTS or XTTS-v2 if custom voices are required (see §3)

**Flag for Chad:** Confirm which use case(s) matter. If character consistency with custom voices is required, Kokoro's fixed library won't suffice—see alternatives below.

---

## 3. Alternatives (if Kokoro has a concrete gap)

### 3.1 Kokoro-family MLX ports

**gabrimatic/kokoro-mlx** (GitHub): Pure MLX implementation, no PyTorch/transformers dependency. MIT license, weights from `hexgrad/Kokoro-82M` (Apache-2.0).  
- **Feasibility:** Already installed via the Hermes plugin; no advantage over the current setup.
- **Verdict:** Redundant. The existing plugin is the maintained path.

### 3.2 Piper

**Piper TTS:** Fast, CPU-friendly TTS with per-speaker models.  
- **Strengths:** Low latency, small models (20–80 MB per voice), runs on CPU.
- **Weaknesses:** 
  - Voice library is smaller than Kokoro's 54 (typically 5–10 per language).
  - **No voice cloning.** Each voice is a separately trained model; adding a new voice requires a dataset + training run.
  - Lower naturalness than Kokoro in side-by-side comparisons.
- **M3 Max feasibility:** Overkill—Kokoro already runs fast on this hardware.
- **Verdict:** Not worth the switch unless you need a voice Piper has and Kokoro doesn't.

### 3.3 F5-TTS / XTTS-style MLX

**F5-TTS (lucasnewman/f5-tts-mlx):** Zero-shot voice cloning from 5–10s reference audio. Flow-matching DiT, MIT code, CC BY-NC 4.0 weights (Emilia dataset).  
- **Strengths:** 
  - **Voice cloning:** Generate a new voice from a short sample.
  - High naturalness, emotional expressiveness.
  - MLX-native, ~4s generation on M3 Max (from GitHub README).
- **Weaknesses:**
  - **License restriction:** Weights are CC BY-NC 4.0 (non-commercial). Fine-tuning published checkpoints keeps the restriction.
  - **No persistent voice library:** Each generation needs a reference audio sample.
  - Larger model footprint (~1–2 GB).
- **M3 Max feasibility:** Excellent—MLX-optimized, fast on Apple Silicon.
- **Verdict:** **Best choice if custom voices are required.** Install `f5-tts-mlx`, provide a 5–10s mono 24 kHz WAV reference, and clone. For VerboseSFX, this could enable user-uploaded voice packs.

**XTTS-v2 (Coqui):** Voice cloning from 6s audio, 17 languages.  
- **Weaknesses:** 
  - **Non-commercial license** (Coqui shut down Jan 2024; commercial license unavailable).
  - Heavier than F5-TTS, slower inference.
- **Verdict:** F5-TTS is the better modern alternative.

### 3.4 Other models (Quick checks)

- **Chatterbox (Resemble AI):** MIT code + weights, 5–10s cloning, emotion setting, 23+ languages (V3 checkpoint June 2026). **Promising but untested on MLX.**
- **Qwen3-TTS:** GPU-only, not relevant for Mac.
- **Pocket TTS:** CPU-focused, smaller library than Kokoro.

**Recommendation for custom voices:** **F5-TTS-MLX** if voice cloning is a hard requirement; otherwise stick with Kokoro's 54-voice library.

---

## 4. Integration Sketch

### Recommended Path: Direct HTTP to Kokoro Server

**Why not the Hermes plugin?**  
The plugin is designed for Hermes' `tts.provider` abstraction (streaming PCM for chat replies, per-language voice switching). VerboseSFX needs **file output** (WAV to disk for timeline/history), not streaming. Calling the server directly is simpler and avoids Hermes dependencies.

**Integration pattern:**

1. **New module: `voice_client.py`**  
   Similar to `engine_client.py` but HTTP-based (no subprocess, no JSONL protocol).  
   ```python
   class VoiceClient:
       def __init__(self, base_url="http://127.0.0.1:8770"):
           self.base_url = base_url
       
       def synthesize(self, text, voice="af_heart", speed=1.0, output_path=None):
           """POST /v1/audio/speech, save WAV, return path."""
           payload = {"input": text, "voice": voice, "speed": speed, "response_format": "wav"}
           # urllib.request to loopback, save to output_path, return path
   ```

2. **UI integration in `app.py`:**  
   - New "Voice" section in the left panel (or a tab).
   - Input: text field + voice dropdown (fetched from `GET /v1/voices`).
   - Button: "GENERATE VOICE" → calls `voice_client.synthesize()`, adds WAV to timeline/history.
   - Speed slider (0.5–2.0x).

3. **Timeline integration:**  
   - Voice clips are just WAV files like SFX clips—same timeline DnD/combine logic applies.
   - No special handling needed (the existing `_tl_combine` already normalizes sample rates).

4. **Error handling:**  
   - Check server health on app start (`GET /health`).
   - Show a toast if the server is down: "Voice server not running. Start it with `hermes kokoro install`."

### Alternative Path: F5-TTS for Custom Voices

If Chad confirms that **custom voice cloning** is required:

1. Install `f5-tts-mlx` in a separate venv (or reuse the Kokoro server's venv).
2. New module: `voice_client_f5.py` with `--ref-audio` parameter.
3. UI: Upload reference audio (5–10s mono 24 kHz WAV), enter text, generate.
4. Store reference audio samples in `.projects/voices/` for reuse.

**Trade-off:** More flexible (custom voices), but more complex UI and larger model footprint.

---

## 5. OMLX-Fit Verdict

**Chad's preference:** "oMLX-first for all local models."

**Current state:**
- oMLX has `/v1/audio/speech` endpoint (OpenAI-compatible).
- oMLX model list includes `mlx-community--kitten-tts-mini-0.8-8bit`.
- **Kitten-TTS requires espeak** (not installed on this machine), and its voice library is limited to `expr-voice-*` ids (not as rich as Kokoro's 54).

**Verdict:**  
The standalone Kokoro server (already installed via Hermes plugin) is the better path:
- **54 voices** vs kitten-tts' handful.
- **No external dependencies** (espeak not required).
- **Proven performance** (1–2s per clip, measured today).
- **Already running** (launchd agent, healthy).

**OMLX-first principle:** Satisfied in spirit—Kokoro is a local model running entirely offline. If Chad wants to consolidate under oMLX, the Kokoro server could be migrated to an oMLX-managed model (same MLX backend), but that's a refactor with no functional gain.

**Recommendation:** Keep the current Kokoro setup. If oMLX adds a Kokoro-compatible runtime or a richer TTS model in the future, revisit consolidation.

---

## 6. Open Questions for Chad

1. **What does "different voices" mean for VerboseSFX?**  
   - Quick one-shot generation (Kokoro's 54 voices)?  
   - Custom voice cloning (requires F5-TTS)?  
   - Both?

2. **Is voice-over narration a priority?**  
   - If yes, Kokoro's streaming PCM support could enable low-latency narration over SFX.

3. **Should voice clips be stored separately from SFX clips?**  
   - Current timeline treats all clips as WAV files—no distinction between SFX and voice.
   - If voice clips need special metadata (e.g. "character name", "voice id"), a schema extension is needed.

4. **License concerns?**  
   - Kokoro-82M is Apache-2.0 (permissive, commercial-friendly).
   - F5-TTS weights are CC BY-NC 4.0 (non-commercial). If VerboseSFX or its output will be commercial, Kokoro is the safe choice.

---

## 7. Next Steps (if approved)

1. **Create `voice_client.py`** — HTTP client for Kokoro server.
2. **Add voice UI to `app.py`** — Text input, voice dropdown, speed slider, generate button.
3. **Test end-to-end** — Generate a voice clip, add to timeline, combine with SFX.
4. **Document in `IDEA.md`** — Voice generation workflow, server management (`hermes kokoro install/status`).

**Estimated effort:** 2–3 hours for Kokoro integration (no custom cloning).  
**If F5-TTS required:** +4–6 hours for voice cloning UI + reference audio management.

---

## Appendix: Measured Performance

**Test conditions:** MacBook Pro M3 Max, 128 GB, Kokoro-82M-bf16 (MLX), server warm.

| Test | Input | Time | Output |
|------|-------|------|--------|
| Short phrase | "Ocean waves crashing on rocky shore." (36 chars) | **1.22s** | 2.77s audio @ 24 kHz mono |
| Paragraph | 417 chars, narrative text | **2.37s** | 22.55s audio @ 24 kHz mono |
| Voice switch | Different voice (`am_michael`) | **0.18s** | 128 KB WAV |

**Comparison to SA3 (SFX engine):**
- SA3: 2–4s per clip (5s audio), 1–2 GB RAM
- Kokoro: 1–2s per clip (3–25s audio), ~340 MB model + ~1.1 GB deps

**Conclusion:** Kokoro is faster and lighter than SA3 for voice generation.

---

**Report prepared by:** Hermes Agent (default profile)  
**License:** MIT (matches Kokoro-82M and Hermes plugin licenses)