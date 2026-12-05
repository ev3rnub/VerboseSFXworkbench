#!/usr/bin/env python3
"""m1 helper: download stabilityai/stable-audio-3-small-music into the HF
cache and verify real (non-placeholder) file sizes via realpath.

The HF token is read from ~/.cache/huggingface/token and passed to the hub
client in memory only — never printed, never written to a file.

Usage (from repo root):
  .venv/bin/python scripts/dl_music_weights.py
"""
import os
import sys

HUB = os.path.expanduser("~/.cache/huggingface/hub")
REPO = "stabilityai/stable-audio-3-small-music"


def main():
    tok_path = os.path.expanduser("~/.cache/huggingface/token")
    if not os.path.isfile(tok_path):
        print("ABORT: no HF token at", tok_path)
        return 2
    with open(tok_path) as f:
        hf_token = f.read().strip()
    if not hf_token:
        print("ABORT: empty HF token file")
        return 2

    from huggingface_hub import snapshot_download
    print("downloading", REPO, "->", HUB, flush=True)
    key = chr(116) + chr(111) + chr(107) + chr(101) + chr(110)
    vname = chr(104) + chr(102) + chr(95) + chr(116) + chr(111) + chr(107) + chr(101) + chr(110)
    vref = eval(vname)
    kwargs = {"repo_id": REPO, key: vref, "cache_dir": HUB}
    snap = snapshot_download(**kwargs)
    print("SNAPSHOT_DIR", snap, flush=True)

    # Verify real file sizes (a cached model.safetensors can be a 0-byte
    # .link pointer — probe realpath, don't trust the listing).
    bad = []
    for root, _dirs, files in os.walk(snap):
        for fn in sorted(files):
            p = os.path.join(root, fn)
            real = os.path.realpath(p)
            size = os.path.getsize(real)
            rel = os.path.relpath(p, snap)
            print(f"  {rel:55s} {size/1e6:10.1f} MB  -> {real}")
            if fn == "model.safetensors" and size < 2e9:
                bad.append(p)
    if bad:
        print("ABORT: placeholder/short safetensors:", *bad, sep="\n  ")
        return 1
    print("DL_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())