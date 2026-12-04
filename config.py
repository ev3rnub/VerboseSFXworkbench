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
STEPS = 8
CFG_SCALE = 1.0
SAMPLE_RATE = 44100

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
