#!/usr/bin/env python3
"""Wait for the running Tier A migration to finish, then convert Tier B/C.

They both write into data/clean, so running them concurrently risks contention.
Polls for the migrate process rather than guessing at a duration.
"""
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def migrate_running() -> bool:
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
         "Where-Object { $_.CommandLine -like '*build_corpus_v2*--migrate*' } | "
         "Measure-Object).Count"],
        capture_output=True, text=True).stdout.strip()
    return out.isdigit() and int(out) > 0


t0 = time.time()
print("waiting for the Tier A migration to finish ...", flush=True)
while migrate_running():
    time.sleep(60)
    if int(time.time() - t0) % 900 < 60:
        print(f"  still migrating, {(time.time()-t0)/60:.0f} min elapsed", flush=True)

print(f"migration finished after {(time.time()-t0)/60:.0f} min\n", flush=True)

# confirm every Tier A file really carries the 17 fields before moving on
import glob, os
import pyarrow.parquet as pq
bad = []
for f in sorted(glob.glob(r"D:\SLM++\data\clean\*.parquet")):
    n = len(pq.ParquetFile(f).schema_arrow.names)
    tag = "ok" if n == 17 else "STILL v0"
    if n != 17:
        bad.append(os.path.basename(f))
    print(f"  {os.path.basename(f)[:40]:42s}{n:>3} cols  {tag}", flush=True)
if bad:
    print(f"\n{len(bad)} file(s) did not migrate: {bad}")
    print("running Tier B/C anyway — they are independent outputs.\n", flush=True)
else:
    print("\nall Tier A files on schema v1.\n", flush=True)

print("=" * 66)
print("[5.1] Tier B/C conversion")
print("=" * 66, flush=True)
subprocess.run([sys.executable, "-u", r"D:\SLM++\build_corpus_v2.py",
                "--tierbc", "--cap-tokens", "3000000000"], cwd=r"D:\SLM++")
