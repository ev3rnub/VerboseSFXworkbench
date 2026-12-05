"""VerboseSFX V1 config — knobs, paths, seed-key rule.

Seed key rule (IDEA.md §12/§11, same bug shape as chad-news-dashboard):
  key = sha256(f"{seed_str}|{engine}|{mode}|{variant}") -> int % 1_000_000
  Mode A (default): ONE seed per prompt (all its variants share it — the
  idea is the whole batch reproducing).
  Mode B (per-prompt = the seed LADDER): one seed per call, and calls
  inside one queue align to the seed at their prompt's ladder index
  (§11.5/§12.0) — the +1000 stride keeps colliding pairs from being
  adjacent (the collision bug itself is fixed by "mode" living inside the
  hash key, the same bug shape as chad-news-dashboard's stride 1e9).

Seeds stay PLAIN ints in the 1e6 space (no pad-start zero loss; N13).
"""
import hashlib
import os

REPO = os.path.dirname(os.path.abspath(__file__))

# --- paths ---
HUB = os.path.expanduser("~/.cache/huggingface/hub")
CACHE_DIR = os.path.join(REPO, ".cache")      # wav scratch (wiped any time)
DB_PATH = os.path.join(REPO, ".data", "history.db")
PROJECTS_DIR = os.path.join(REPO, ".projects")  # SFX Projects = persistent libs

# --- UI layout persistence (t11) ---
# Session-local UI STATE (timeline card height, prompt line count, left
# INPUT panel width) — NOT a preset (those live in the params table).
# JSON sidecar {"timeline_h": float, "prompt_lines": int, "left_w": float};
# VRSFX_UI_LAYOUT redirects the path (tests sandbox there, never write the
# real .data during tests). Read = per-field defaults + clamp; write = at
# each handle's pan_end / timeline reset (see app.py _layout_save).
UI_LAYOUT_ENV = "VRSFX_UI_LAYOUT"
UI_LAYOUT_PATH = os.path.join(REPO, ".data", "ui_layout.json")

# --- auto titles (t5): a small oMLX chat model names history clips ---
OMLX_BASE_URL = os.environ.get("VRSFX_OMLX_URL",
                               "http://127.0.0.1:8000/v1")
TITLE_MODEL = os.environ.get(
    "VRSFX_TITLE_MODEL", "mlx-community--Phi-3.5-mini-instruct-4bit")
TITLE_TIMEOUT_S = 30.0     # oMLX may cold-load the model on first call

def ensure_dirs():
    for d in (CACHE_DIR, os.path.dirname(DB_PATH), PROJECTS_DIR):
        os.makedirs(d, exist_ok=True)

# --- engine defaults (probe-verified values on M3 Max, f16+MPS) ---
ENGINE_NAME = "sa3-small-sfx"   # config-only token: the seed KEY is
                                # sha256(seed_str|engine|mode|variant) —
                                # changing this string churns every derived
                                # key (same churn bug as the stride). The
                                # engine layer never sees it; it is a UI/
                                # history identity, not an API name.
MODE_DEFAULT = "mode-a"         # one seed per prompt (mode-b = ladder)
DURATION = 5.0                  # request length; engine returns EXACTLY this
STEPS = 8                       # measured: 16/32 change nothing on post-trained
CFG_SCALE = 1.0                 # measured 2026-12-04: >1.0 overdrives the
                                # post-trained checkpoint (3.0 pins peaks at
                                # 1.0, 7.0 clips ~9% of samples at full scale
                                # = distortion). Upstream's "try 7.0" targets
                                # base checkpoints, not post-trained ones.
SAMPLE_RATE = 44100             # SA3 output rate

# --- MOSS backend (MOSS-SoundEffect v2.0, MLX) ---
# oMLX 0.8.5 CANNOT serve this model (LLM/VLM/TTS/STT only — no text-to-audio
# runtime), but its HF downloader puts the weights in its model dir, and
# moss-sfx-mlx (GitHub-only package: pip install
# git+https://github.com/xocialize/moss-soundeffect-mlx mlx-lm ftfy) consumes
# that dir directly. Resolution order: env override -> oMLX dirs (4bit, then
# bf16) -> None (pipeline falls back to the hub repo and downloads itself).
MOSS_WEIGHTS_DIR_ENV = "VRSFX_MOSS_DIR"
MOSS_WEIGHTS_CANDIDATES = (
    "mlx-community/MOSS-SoundEffect-v2.0-4bit",
    "mlx-community/MOSS-SoundEffect-v2.0-bf16",
)
MOSS_HUB_REPO = "mlx-community/MOSS-SoundEffect-v2.0-4bit"
MOSS_SAMPLE_RATE = 48000        # DAC VAE output rate (SA3 is 44100)
MOSS_MAX_SECONDS = 30.0         # upstream cap; LENGTHS already tops out here
MOSS_STEPS_DEFAULT = 50         # flow-matching DiT: steps are a REAL knob
MOSS_STEPS_OPTIONS = ("25", "50", "100", "200")
MOSS_CFG_DEFAULT = 4.0          # documented default; guidance WORKS on MOSS
MOSS_CFG_OPTIONS = ("1.0", "2.0", "4.0", "7.0")


# --- MUSIC backend (SA3 small-music dedicated checkpoint) ---
# Separate from SA3 small-sfx: this is a music-specialized checkpoint,
# not a renamed variant of small-sfx. Different defaults per m1 probe.
# See docs/music_probe_findings.md for all [VERIFIED] measurements.
MUSIC_ENGINE_NAME = "sa3-small-music"
MUSIC_WEIGHTS_DIR_ENV = "VRSFX_MUSIC_DIR"
MUSIC_LENGTHS = ["30s", "45s", "60s", "90s", "120s"]  # presets from m1
MUSIC_DEFAULT_SECONDS = 45  # m1: 30/45/60 presets; 45 is a good middle ground
MUSIC_MAX_SECONDS = 120.0  # sample_size 5,292,032 / 44100 = 120.0s exact
MUSIC_SAMPLE_RATE = 44100  # from model_config.json, NOT assumed
MUSIC_STEPS_DEFAULT = 25  # m1: knee of quality/speed (8 rms 0.239, 25 rms 0.275)
MUSIC_STEPS_OPTIONS = ("8", "25", "50")
MUSIC_CFG_DEFAULT = 1.0  # m1: cfg 3.0 does NOT clip like small-sfx (0.154% vs 0.180%)
MUSIC_CFG_OPTIONS = ("1.0", "3.0")


def music_weights_dir():
    """Local weights dir for SA3 small-music, or None.
    
    Resolution order:
      1. VRSFX_MUSIC_DIR env override
      2. Walk ~/.cache/huggingface/hub for models--stabilityai--stable-audio-3-small-music
         and assert model.safetensors + model_config.json EXIST via realpath
         (0-byte .link pointers are not weights)
      3. Return None (engine falls back to hub repo)
    """
    env = os.environ.get(MUSIC_WEIGHTS_DIR_ENV, "")
    if env:
        # Validate env override: must have both files at real paths
        ckpt = os.path.realpath(os.path.join(env, "model.safetensors"))
        cfg = os.path.realpath(os.path.join(env, "model_config.json"))
        if os.path.isfile(ckpt) and os.path.isfile(cfg):
            return env
    # Walk HF cache for small-music snapshot
    hub = os.path.expanduser("~/.cache/huggingface/hub")
    repo = os.path.join(hub, "models--stabilityai--stable-audio-3-small-music")
    if not os.path.isdir(repo):
        return None
    # Find the first snapshot with both files present (realpath-verified)
    for root, _dirs, files in os.walk(repo):
        if "model.safetensors" in files and "model_config.json" in files:
            ckpt_path = os.path.realpath(os.path.join(root, "model.safetensors"))
            cfg_path = os.path.realpath(os.path.join(root, "model_config.json"))
            # .link pointers show as 0-byte files; real weights are ~2 GB
            if os.path.isfile(ckpt_path) and os.path.getsize(ckpt_path) > 1_000_000_000:
                return root
    return None


def moss_weights_dir():
    """Local weights dir with converted mlx/{dit,vae}.safetensors, or None."""
    env = os.environ.get(MOSS_WEIGHTS_DIR_ENV, "")
    cands = ([env] if env else []) + [
        os.path.join(os.path.expanduser("~/.omlx/models"), c)
        for c in MOSS_WEIGHTS_CANDIDATES
    ]
    for d in cands:
        if d and os.path.isfile(os.path.join(d, "mlx", "dit.safetensors")):
            return d
    return None

# --- batch / pacing (N14 probe on M3 Max: batch4 = 1.5 s vs 2×1 = 2.7 s —
#     batching SAVES time here; the old 'batch4 ≈ batch1×4' claim was
#     hosted-API folklore, not engine behaviour) ---
BATCH_CAP = 4                   # N14: hard cap for V1 (2/4/8 knobs live later);
                                # app.py derives the N-knob options from this

# --- seed ---
SEED_SPACE = 1_000_000          # engine accepts any int; UI maps to this space


def seed_for(key_seed: str, engine: str, mode: str, n_items: int) -> list:
    """The one hash key (IDEA.md §11.5/§12.0). Mode A: one seed, all items
    share it (the batch reproduces as a unit). Mode B: ladder start + i*1000,
    one seed per item/call, aligned to that prompt's ladder index."""
    base = hashlib.sha256(
        f"{key_seed}|{engine}|{mode}|0".encode("utf-8")
    ).hexdigest()
    start = int(base, 16) % SEED_SPACE
    if mode == "mode-a":
        return [start] * n_items
    return [(start + i * 1000) % SEED_SPACE for i in range(n_items)]


# --- Kokoro TTS (voice synthesis): separate process, not part of SFX pipeline ---
KOKORO_BASE_URL = os.environ.get("VRSFX_KOKORO_URL", "http://127.0.0.1:8770")
KOKORO_DEFAULT_VOICE = "af_heart"
KOKORO_SAMPLE_RATE = 24000
SPEED_OPTIONS = [0.5, 0.75, 1.0, 1.25, 1.5]  # UI slider/speed dropdown
VOICE_LANG = {
    "a": "en-us", "b": "en-gb", "e": "es", "f": "fr",
    "h": "hi", "i": "it", "j": "ja", "p": "pt-br", "z": "zh"
}
