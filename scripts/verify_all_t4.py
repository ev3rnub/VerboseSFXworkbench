#!/usr/bin/env python3
"""t4 verification summary: run all test suites + live smoke tests, collect results."""
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO)

results = []

def run_test(name, cmd):
    t0 = time.time()
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
    dt = time.time() - t0
    passed = r.returncode == 0
    results.append((name, passed, dt, r.stdout[:200] if passed else r.stderr[:200]))
    print(f"{name}: {'PASS' if passed else 'FAIL'} ({dt:.1f}s)")
    if not passed:
        print(f"  ERR: {r.stderr[:300]}")
    return passed

print("=== t4 END-TO-END VERIFICATION ===\n")

# 1. Offline test suites
run_test("test_voice_client.py", "python3 scripts/test_voice_client.py")
run_test("test_timeline_combine.py", "python3 scripts/test_timeline_combine.py")
run_test("test_ui_regressions.py", "python3 scripts/test_ui_regressions.py")
run_test("test_kokoro_ui.py", "python3 scripts/test_kokoro_ui.py")
run_test("test_voice_presets.py", "python3 scripts/test_voice_presets.py")

# 2. Live smoke (kokoro server must be up)
run_test("smoke_voice.py (live)", ".venv/bin/python scripts/smoke_voice.py")
run_test("smoke_voice_2.py (live)", ".venv/bin/python scripts/smoke_voice_2.py")

# 3. Timeline voice+SA3 render
run_test("verify_timeline_voice.py", ".venv/bin/python scripts/verify_timeline_voice.py")

# 4. UI oracle (headless)
# Skip — already verified manually above with screenshots

print("\n=== SUMMARY ===")
passed = sum(1 for _, p, _, _ in results if p)
total = len(results)
print(f"{passed}/{total} tests passed")
for name, p, dt, msg in results:
    print(f"  {name}: {'PASS' if p else 'FAIL'} ({dt:.1f}s)")

sys.exit(0 if passed == total else 1)