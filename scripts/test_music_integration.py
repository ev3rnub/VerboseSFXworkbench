#!/usr/bin/env python3
"""test_music_integration — offline validation of the MUSIC backend wiring.

Checks (all offline, no torch load):
  1. config.py: MUSIC_* vars exist + music_weights_dir() resolves
  2. engine_cli_music.py exists + py_compile clean
  3. engine_client.py: CLI_MUSIC constant + EngineClient(backend="music")
     maps to CLI_MUSIC
  4. app.py: ENGINE_LABEL_TO_ID contains "music" + labels↔ids lengths match
     (stub-safe import of app constants without booting flet)

Exit 0 = all checks pass.
"""
import importlib
import os
import py_compile
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS {name}")
        return True
    print(f"  FAIL {name}: {detail}")
    return False


def main():
    print("=== test_music_integration ===")
    results = []

    # 1. config.py: MUSIC_* vars + music_weights_dir()
    print("\n[1] config.py MUSIC vars")
    import config
    results.append(check("MUSIC_ENGINE_NAME", hasattr(config, "MUSIC_ENGINE_NAME"),
                         "missing MUSIC_ENGINE_NAME"))
    results.append(check("MUSIC_WEIGHTS_DIR_ENV", hasattr(config, "MUSIC_WEIGHTS_DIR_ENV"),
                         "missing MUSIC_WEIGHTS_DIR_ENV"))
    results.append(check("MUSIC_LENGTHS", hasattr(config, "MUSIC_LENGTHS"),
                         "missing MUSIC_LENGTHS"))
    results.append(check("MUSIC_DEFAULT_SECONDS", hasattr(config, "MUSIC_DEFAULT_SECONDS"),
                         "missing MUSIC_DEFAULT_SECONDS"))
    results.append(check("MUSIC_MAX_SECONDS", hasattr(config, "MUSIC_MAX_SECONDS"),
                         "missing MUSIC_MAX_SECONDS"))
    results.append(check("MUSIC_SAMPLE_RATE", hasattr(config, "MUSIC_SAMPLE_RATE"),
                         "missing MUSIC_SAMPLE_RATE"))
    results.append(check("MUSIC_STEPS_DEFAULT", hasattr(config, "MUSIC_STEPS_DEFAULT"),
                         "missing MUSIC_STEPS_DEFAULT"))
    results.append(check("MUSIC_STEPS_OPTIONS", hasattr(config, "MUSIC_STEPS_OPTIONS"),
                         "missing MUSIC_STEPS_OPTIONS"))
    results.append(check("MUSIC_CFG_DEFAULT", hasattr(config, "MUSIC_CFG_DEFAULT"),
                         "missing MUSIC_CFG_DEFAULT"))
    results.append(check("MUSIC_CFG_OPTIONS", hasattr(config, "MUSIC_CFG_OPTIONS"),
                         "missing MUSIC_CFG_OPTIONS"))
    # music_weights_dir() should resolve against the real HF cache (or None)
    wdir = config.music_weights_dir()
    if wdir:
        ckpt = os.path.join(wdir, "model.safetensors")
        cfg_json = os.path.join(wdir, "model_config.json")
        results.append(check("music_weights_dir resolves", os.path.isdir(wdir),
                             f"returned {wdir} but not a dir"))
        results.append(check("model.safetensors exists", os.path.isfile(ckpt),
                             f"missing {ckpt}"))
        results.append(check("model_config.json exists", os.path.isfile(cfg_json),
                             f"missing {cfg_json}"))
    else:
        print("  INFO music_weights_dir() returned None (HF cache not populated?)")

    # 2. engine_cli_music.py exists + py_compile clean
    print("\n[2] engine_cli_music.py")
    cli_music = os.path.join(REPO, "engine_cli_music.py")
    results.append(check("file exists", os.path.isfile(cli_music),
                         f"missing {cli_music}"))
    try:
        py_compile.compile(cli_music, doraise=True)
        results.append(check("py_compile clean", True))
    except py_compile.PyCompileError as e:
        results.append(check("py_compile clean", False, str(e)))

    # 3. engine_client.py: CLI_MUSIC + EngineClient mapping
    print("\n[3] engine_client.py")
    import engine_client
    results.append(check("CLI_MUSIC constant", hasattr(engine_client, "CLI_MUSIC"),
                         "missing CLI_MUSIC"))
    if hasattr(engine_client, "CLI_MUSIC"):
        results.append(check("CLI_MUSIC path", engine_client.CLI_MUSIC.endswith("engine_cli_music.py"),
                             f"got {engine_client.CLI_MUSIC}"))
    client = engine_client.EngineClient(device="mps", backend="music")
    results.append(check("EngineClient(backend='music') maps to CLI_MUSIC",
                         client._cli == engine_client.CLI_MUSIC,
                         f"got {client._cli}"))
    # sa3 and moss still map correctly
    client_sa3 = engine_client.EngineClient(device="mps", backend="sa3")
    client_moss = engine_client.EngineClient(device="mps", backend="moss")
    results.append(check("EngineClient(backend='sa3') maps to CLI",
                         client_sa3._cli == engine_client.CLI,
                         f"got {client_sa3._cli}"))
    results.append(check("EngineClient(backend='moss') maps to CLI_MOSS",
                         client_moss._cli == engine_client.CLI_MOSS,
                         f"got {client_moss._cli}"))

    # 4. app.py: ENGINE_LABEL_TO_ID contains "music" + lengths match
    # Stub-safe: import only the constants, not the full App class
    print("\n[4] app.py ENGINE_LABEL_TO_ID")
    try:
        # Read app.py source and extract the constants without importing flet
        app_path = os.path.join(REPO, "app.py")
        with open(app_path) as f:
            src = f.read()
        # Quick scan: does ENGINE_LABEL_TO_ID contain "music"?
        if '"music"' in src or "'music'" in src:
            results.append(check("ENGINE_LABEL_TO_ID mentions 'music'", True))
        else:
            results.append(check("ENGINE_LABEL_TO_ID mentions 'music'", False,
                                 "no 'music' id found in app.py"))
        # Extract ENGINE_LABELS and ENGINE_LABEL_TO_ID lines
        import re
        m_labels = re.search(r'ENGINE_LABELS\s*=\s*\[(.*?)\]', src, re.DOTALL)
        m_map = re.search(r'ENGINE_LABEL_TO_ID\s*=\s*dict\(zip\(ENGINE_LABELS,\s*\((.*?)\)\)\)', src, re.DOTALL)
        if m_labels and m_map:
            labels_str = m_labels.group(1)
            map_str = m_map.group(1)
            # Count items (rough: split on comma)
            n_labels = len([x for x in labels_str.split(',') if x.strip() and not x.strip().startswith('#')])
            n_map = len([x for x in map_str.split(',') if x.strip() and not x.strip().startswith('#')])
            results.append(check("ENGINE_LABELS length == ENGINE_LABEL_TO_ID length",
                                 n_labels == n_map,
                                 f"labels={n_labels}, map={n_map}"))
            if '"music"' in map_str or "'music'" in map_str:
                results.append(check("'music' in ENGINE_LABEL_TO_ID values", True))
            else:
                results.append(check("'music' in ENGINE_LABEL_TO_ID values", False,
                                     "not found"))
        else:
            print("  INFO could not parse ENGINE_LABELS/ENGINE_LABEL_TO_ID from source")
    except Exception as e:
        results.append(check("app.py source scan", False, str(e)))

    print("\n=== Summary ===")
    failed = results.count(False)
    if not failed:
        print(f"ALL {len(results)} CHECKS PASS")
        return 0
    print(f"{failed}/{len(results)} checks FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())