#!/usr/bin/env python3
"""
backfill_runs.py — reconstruct run records for the stages that ran before
run_stage.py existed.

Stages 5.0 to 5.5 were executed by hand, with their stdout redirected to log
files in the project root. Those logs are the only contemporaneous evidence of
what happened, so they are moved under runs/logs/ and paired with a JSON record
in the same shape run_stage.py writes.

Every record produced here carries "reconstructed": true. That flag matters:
the timings come from file modification times rather than from a wall clock
around the process, the git commit is the one that first tracked the script
rather than the commit that was checked out at the time (git did not exist
yet), and the argv is what PIPELINE.md documents rather than what was
demonstrably typed. A reconstructed record is good evidence, not proof, and it
should never be mistaken for a captured one.

Run once:

    python analysis/backfill_runs.py
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"D:\SLM++"
RUNS = os.path.join(ROOT, "runs")
LOGS = os.path.join(RUNS, "logs")

# stage -> script, argv, log file, output directories, what the stage produced
STAGES = [
    ("5.0", "download_corpus.py", [], "tierD.log", [],
     "Tier A-D availability sweep and download into hf_cache."),
    ("5.1", "build_corpus.py", [], "build_corpus.log", ["data/clean"],
     "Tier A conversion to the v0 9-field schema, with cleaning."),
    ("5.1b", "build_corpus_v2.py", ["--migrate"], "migrate.log", ["data/clean"],
     "In-place migration of Tier A to the 17-field schema v1. "
     "This overwrote its own input; the v0 output no longer exists."),
    ("5.1c", "build_corpus_v2.py", ["--tierbc", "--cap-tokens", "3000000000"],
     "tierbc2.log", ["data/clean"],
     "Tier B/C conversion directly to schema v1."),
    ("5.1c-chain", "chain_tierbc.py", [], "tierBC.log", ["data/clean"],
     "Waited for the 5.1b migration to exit, then launched 5.1c."),
    ("5.2", "build_blocklist.py", [], "blocklist_scan.log", [],
     "MinHash and numeric fingerprints over 1,572 evaluation documents, "
     "then a contamination scan of the corpus against them."),
    ("5.3", "carve_eval.py",
     ["--outcome", "2000", "--statute", "500", "--ppl-tokens", "20000000"],
     "carve3.log", ["data/eval"],
     "Held out the evaluation sets and wrote heldout_ids.json. "
     "carve.log and carve2.log are earlier runs of the same stage."),
    ("5.5", "filter_corpus.py", [], "filter.log", ["data/filtered"],
     "Quality filtering, v1 thresholds. Superseded by 5.5b; retained so the "
     "v1 to v2 comparison stays checkable."),
]

SUPERSEDED = {"carve.log": "5.3", "carve2.log": "5.3"}


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True,
                          text=True).stdout.strip()


def listing(d):
    p = os.path.join(ROOT, d)
    if not os.path.isdir(p):
        return {}
    out = {}
    for f in sorted(glob.glob(os.path.join(p, "*"))):
        e = {"bytes": os.path.getsize(f)}
        if f.endswith(".parquet"):
            try:
                import pyarrow.parquet as pq
                e["rows"] = pq.ParquetFile(f).metadata.num_rows
            except Exception as ex:
                e["rows"] = f"unreadable: {ex}"
        out[os.path.basename(f)] = e
    return out


def main():
    os.makedirs(LOGS, exist_ok=True)
    first_commit = git("rev-list", "--max-parents=0", "HEAD")

    for stage, script, argv, log, outs, note in STAGES:
        src = os.path.join(ROOT, log)
        if not os.path.exists(src):
            print(f"  {stage:10s} log missing ({log}) — skipped")
            continue
        mt = os.path.getmtime(src)
        dst = os.path.join(LOGS, log)
        if os.path.abspath(src) != os.path.abspath(dst):
            shutil.move(src, dst)

        rec = {
            "stage": stage,
            "script": script,
            "argv": argv,
            "reconstructed": True,
            "reconstructed_from": f"runs/logs/{log}",
            "reconstructed_note":
                "Timing is the log file's modification time, not a measured "
                "duration. The commit is the first commit that tracked this "
                "script; git did not exist when the stage ran.",
            "git_commit": first_commit,
            "git_dirty": None,
            "ended": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mt)),
            "produced": note,
            "outputs": {d: listing(d) for d in outs},
            "log_bytes": os.path.getsize(dst),
        }
        p = os.path.join(RUNS, f"{stage}__reconstructed.json")
        json.dump(rec, open(p, "w", encoding="utf-8"), indent=1)
        print(f"  {stage:10s} {script:22s} <- {log:22s} {rec['ended']}")

    for log, stage in SUPERSEDED.items():
        src = os.path.join(ROOT, log)
        if os.path.exists(src):
            shutil.move(src, os.path.join(LOGS, log))
            print(f"  {'(earlier)':10s} {'':22s} <- {log:22s} superseded run of {stage}")

    leftover = [os.path.basename(f) for f in glob.glob(os.path.join(ROOT, "*.log"))]
    if leftover:
        print(f"\n  logs still loose in the project root: {leftover}")
    print(f"\n  run records -> {RUNS}")


if __name__ == "__main__":
    main()
