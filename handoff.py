#!/usr/bin/env python3
"""
handoff.py — wait for the running 5.8 to finish, then continue correctly.

The chain process currently running was started before stage 5.9 existed, so
its in-memory stage list goes 5.8 -> 5.10 and would train the tokenizer on the
un-augmented corpus. Restarting it now would throw away the 5.8 work already
done; letting it run would freeze the wrong tokenizer for all 40 GPU-hours.

So: watch for 5.8 to produce its output, stop the stale chain, and relaunch
from 5.9 with the corrected definition.

    python handoff.py
"""
from __future__ import annotations

import glob
import os
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"D:\SLM++"
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
EXPECT = len(glob.glob(os.path.join(ROOT, "data", "enriched", "*.parquet")))


def ps(cmd):
    return subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                          capture_output=True, text=True).stdout.strip()


def running(pattern):
    n = ps("(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
           f"Where-Object {{ $_.CommandLine -like '*{pattern}*' }} | "
           "Measure-Object).Count")
    return n.isdigit() and int(n) > 0


t0 = time.time()
print(f"waiting for 5.8 to finish ({EXPECT} output files expected) ...", flush=True)
while True:
    done = len(glob.glob(os.path.join(ROOT, "data", "decontaminated", "*.parquet")))
    if done >= EXPECT and not running("decontaminate"):
        break
    if not running("decontaminate") and not running("chain_pipeline"):
        print(f"  decontamination is not running and only {done}/{EXPECT} files "
              f"exist — it failed or was stopped. Not continuing.")
        sys.exit(1)
    time.sleep(60)
    m = (time.time() - t0) / 60
    if int(m) % 10 == 0:
        print(f"  {m:.0f} min waited, {done}/{EXPECT} files", flush=True)

print(f"5.8 complete after {(time.time()-t0)/60:.0f} min of waiting")

print("stopping the stale chain (its stage list predates 5.9)")
ps("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
   "Where-Object { $_.CommandLine -like '*chain_pipeline*' -or "
   "$_.CommandLine -like '*run_stage*' } | "
   "ForEach-Object { Stop-Process -Id $_.ProcessId -Force }")
time.sleep(4)

print("relaunching from 5.9 with the corrected chain")
subprocess.run([PY, "-u", os.path.join(ROOT, "chain_pipeline.py"),
                "--now", "--start-at", "5.9"], cwd=ROOT)
