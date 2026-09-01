#!/usr/bin/env python3
"""
run_stage.py — run a pipeline stage and record exactly what produced what.

A script alone does not capture a run: the arguments, the code version, and the
state of the inputs all decide the output. This wrapper records all four, so a
result months old can be traced back to the commit and invocation behind it.

    python run_stage.py 5.5b filter_corpus_v2.py -- --limit 20000

Writes one JSON per run to runs/, named <stage>__<timestamp>.json, holding:
  stage, script, argv, git commit and dirty flag, python and package versions,
  start/end time, exit code, and a before/after listing of every output
  directory the stage touched (file names, sizes, and parquet row counts).

It refuses to start on a dirty working tree unless --allow-dirty is given,
because a commit hash only identifies the code if the tree matches it.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"D:\SLM++"
RUNS = os.path.join(ROOT, "runs")
WATCH = ["data/clean", "data/filtered", "data/filtered2", "data/rejected",
         "data/dedup", "data/eval", "data/shards"]


def git(*a):
    try:
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip()
    except Exception:
        return ""


def snapshot():
    """Name, size and row count of everything in the watched directories.

    Row counts come from parquet metadata, which is a footer read — cheap even
    on multi-gigabyte files, and far more informative than size alone.
    """
    out = {}
    for d in WATCH:
        p = os.path.join(ROOT, d)
        if not os.path.isdir(p):
            continue
        files = {}
        for f in sorted(glob.glob(os.path.join(p, "*"))):
            e = {"bytes": os.path.getsize(f)}
            if f.endswith(".parquet"):
                try:
                    import pyarrow.parquet as pq
                    e["rows"] = pq.ParquetFile(f).metadata.num_rows
                except Exception as ex:
                    e["rows"] = f"unreadable: {ex}"
            files[os.path.basename(f)] = e
        out[d] = files
    return out


def versions():
    v = {"python": sys.version.split()[0]}
    for m in ("pyarrow", "numpy", "fasttext", "datasets", "transformers"):
        try:
            v[m] = __import__(m).__version__
        except Exception:
            v[m] = None
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", help="stage number, e.g. 5.6")
    ap.add_argument("script", help="script to run, relative to the project root")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="run even though the working tree has uncommitted changes")
    ap.add_argument("rest", nargs=argparse.REMAINDER,
                    help="arguments for the script, after --")
    a = ap.parse_args()

    args = a.rest[1:] if a.rest[:1] == ["--"] else a.rest
    # runs/ holds this run's own record and log, so a live run dirties it by
    # definition. Dirtiness here must mean changed CODE, or the guard fires on
    # the log file the stage is writing at that moment.
    dirty = bool(git("status", "--porcelain", "--", ".", ":!runs"))
    if dirty and not a.allow_dirty:
        print("working tree is dirty; commit first so the recorded hash means "
              "something, or pass --allow-dirty")
        return 2

    os.makedirs(RUNS, exist_ok=True)
    rec = {
        "stage": a.stage,
        "script": a.script,
        "argv": args,
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": dirty,
        "versions": versions(),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "before": snapshot(),
    }
    t0 = time.time()
    cmd = [sys.executable, "-u", os.path.join(ROOT, a.script), *args]
    print(f"[{a.stage}] {' '.join(cmd)}\n", flush=True)
    code = subprocess.run(cmd, cwd=ROOT).returncode

    rec.update(exit_code=code,
               seconds=round(time.time() - t0, 1),
               ended=time.strftime("%Y-%m-%d %H:%M:%S"),
               after=snapshot())

    ts = time.strftime("%Y%m%d-%H%M%S")
    p = os.path.join(RUNS, f"{a.stage}__{ts}.json")
    json.dump(rec, open(p, "w", encoding="utf-8"), indent=1)
    print(f"\n[{a.stage}] exit {code} in {rec['seconds']/60:.1f} min")
    print(f"[{a.stage}] run record -> {p}")
    return code


if __name__ == "__main__":
    sys.exit(main())
