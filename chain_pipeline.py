#!/usr/bin/env python3
"""
chain_pipeline.py — wait for stage 5.5b, then run the rest of the data path.

    python chain_pipeline.py                 # wait, then run
    python chain_pipeline.py --now           # skip the wait, run immediately
    python chain_pipeline.py --dry-run       # print the plan and exit

Runs, in order, each through run_stage.py so every one leaves a run record:

    5.6a  dedup_corpus.py       filtered2  -> dedup
    5.7   enrich_court.py       dedup      -> enriched
    5.3b  carve_eval_v2.py      enriched   -> eval2 + heldout_ids_v2.json
    5.8   decontaminate.py      enriched   -> decontaminated
    5.9   augment_bns.py        decontaminated -> augmented
    5.10  train_tokenizer.py    augmented      -> tokenizer/

IT STOPS BEFORE PACKING, deliberately. Packing is the irreversible step — once
documents are in uint16 shards they cannot be pulled back out — and it depends
on a decision the tokenizer stage produces rather than makes: 16K versus 32K,
which is only worth taking if the larger vocabulary emits more than 5.0% fewer
tokens. That verdict deserves a human reading it.

ANY NON-ZERO EXIT STOPS THE CHAIN. This matters most for 5.3b, which refuses to
write unless every held-out id resolves to the document its eval item came
from, and for 5.8, which aborts rather than silently packing around a
mismatched exclusion list. Those guards exist because stage 5.3 previously
shipped ids where 0 of 140 resolved correctly; a chain that pressed on past
them would reintroduce exactly that failure.
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"D:\SLM++"
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")

STAGES = [
    ("5.6a", "dedup_corpus.py",
     ["--src", r"data\filtered2", "--out", r"data\dedup"], "~1.5 h"),
    ("5.7", "enrich_court.py",
     ["--src", r"data\dedup", "--out", r"data\enriched"], "~45 min"),
    ("5.3b", "carve_eval_v2.py",
     ["--src", r"data\enriched"], "~45 min"),
    ("5.8", "decontaminate.py",
     ["--src", r"data\enriched", "--eval", r"data\eval2",
      "--out", r"data\decontaminated"], "~1.5 h"),
    ("5.9", "augment_bns.py",
     ["--src", r"data\decontaminated", "--out", os.path.join("data", "augmented")], "~30 min"),
    ("5.10", "train_tokenizer.py",
     ["--src", os.path.join("data", "augmented")], "~5 min"),
]


def running(pattern: str) -> bool:
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
         f"Where-Object {{ $_.CommandLine -like '*{pattern}*' }} | "
         "Measure-Object).Count"],
        capture_output=True, text=True).stdout.strip()
    return out.isdigit() and int(out) > 0


def free_gb(drive="D:\\") -> float:
    return shutil.disk_usage(drive).free / 1e9


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True,
                          text=True).stdout.strip()


def commit(msg):
    """Commit whatever a stage produced.

    run_stage.py refuses a dirty tree, and every stage writes a report into
    data/*.json which .gitignore deliberately tracks. Without a commit between
    stages the second one refuses to start, so the chain would stop after 5.6a
    with a confusing 'working tree is dirty'. Committing per stage is also the
    better provenance: each run record lands beside the outputs it describes.
    """
    if not git("status", "--porcelain", "--", ".", ":!runs"):
        return
    body = msg + "\n\nCo-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
    subprocess.run(["git", "add", "-A"], cwd=ROOT)
    subprocess.run(["git", "-c", "user.name=CandyButcher27",
                    "-c", "user.email=169124276+CandyButcher27@users.noreply.github.com",
                    "commit", "-q", "-m", body], cwd=ROOT)
    print(f"  committed: {msg}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--now", action="store_true", help="do not wait for 5.5b")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--start-at", default=None,
                    help="skip stages before this one, e.g. 5.7, "
                         "when an earlier stage already completed")
    a = ap.parse_args()

    print("=" * 74)
    print("chain: 5.6a -> 5.7 -> 5.3b -> 5.8 -> 5.10, stopping before packing")
    print("=" * 74)
    for s, script, args, est in STAGES:
        print(f"  {s:6s}{script:22s}{est:>9}   {' '.join(args)}")
    print(f"\n  disk free on D: {free_gb():.0f} GB "
          f"(the chain writes roughly three more copies of the corpus)")
    if a.dry_run:
        return 0
    if free_gb() < 60:
        print("  REFUSING TO START: under 60 GB free.")
        return 1

    if not a.now:
        t0 = time.time()
        print("\nwaiting for stage 5.5b to finish ...", flush=True)
        while running("filter_corpus_v2"):
            time.sleep(60)
            m = (time.time() - t0) / 60
            if int(m) % 15 == 0:
                n = len(glob.glob(os.path.join(ROOT, "data", "filtered2", "*.parquet")))
                print(f"  still filtering, {m:.0f} min waited, {n} files done",
                      flush=True)
        print(f"5.5b finished after {(time.time()-t0)/60:.0f} min of waiting")

    n_in = len(glob.glob(os.path.join(ROOT, "data", "clean", "*.parquet")))
    n_out = len(glob.glob(os.path.join(ROOT, "data", "filtered2", "*.parquet")))
    print(f"\ninput {n_in} files -> filtered {n_out} files")
    if n_out < n_in:
        print(f"  WARNING: {n_in - n_out} file(s) produced no output. That is "
              f"expected only if a source was filtered to nothing.")

    # Stale smoke-test output would otherwise be mixed into the real eval sets —
    # but ONLY clear them when 5.3b is going to rebuild them. Clearing
    # unconditionally deleted the real eval sets on a --start-at 5.8 restart,
    # and 5.8 then failed with "no eval text found". A cleanup that runs when
    # nothing will regenerate the output is just deletion.
    will_recarve = a.start_at in (None, "5.6a", "5.7", "5.3b")
    ev = os.path.join(ROOT, "data", "eval2")
    if will_recarve and os.path.isdir(ev) and glob.glob(os.path.join(ev, "*.json")):
        print(f"  clearing {ev} — 5.3b will rebuild it")
        shutil.rmtree(ev)
    elif os.path.isdir(ev):
        print(f"  keeping {ev} — this run starts after 5.3b")

    # run_stage refuses a dirty tree, and 5.5b has been writing its report.
    commit("Stage 5.5b results")

    stages = STAGES
    if a.start_at:
        names = [x[0] for x in STAGES]
        if a.start_at not in names:
            print(f"unknown stage {a.start_at}; expected one of {names}")
            return 1
        i = names.index(a.start_at)
        stages = STAGES[i:]
        print(f"\nstarting at {a.start_at}, skipping {names[:i]}")

    for stage, script, args, est in stages:
        print("\n" + "=" * 74)
        print(f"[{stage}] {script}   (estimated {est})")
        print("=" * 74, flush=True)
        t0 = time.time()
        cmd = [PY, "-u", os.path.join(ROOT, "run_stage.py"), stage, script,
               "--", *args]
        code = subprocess.run(cmd, cwd=ROOT).returncode
        dt = (time.time() - t0) / 60
        if code != 0:
            print(f"\n[{stage}] FAILED with exit {code} after {dt:.0f} min. "
                  f"Chain stopped.")
            print("  The remaining stages depend on this output, and the "
                  "guards that abort are the ones protecting the benchmark. "
                  "Fix the cause rather than skipping the stage.")
            return code
        print(f"\n[{stage}] done in {dt:.0f} min, {free_gb():.0f} GB free")
        commit(f"Stage {stage} ({script}) results")

    print("\n" + "=" * 74)
    print("chain complete. Packing is NOT run automatically.")
    print("=" * 74)
    print("""
Next, by hand:

  1. Read data/tokenizer_report.json. 32K wins only if it emits >5.0% fewer
     tokens than 16K; the report states the verdict and the margin.
  2. Pack with the winner:

       python run_stage.py 5.11 pack_corpus.py -- \\
           --src data/augmented \\
           --tokenizer data/tokenizer/bpe_<winner>.json \\
           --heldout data/heldout_ids_v2.json \\
           --max-tokens 12000000000

  3. Upload the first shard as soon as it lands, to test the path early:

       hf upload legalslm/legal-slm-shards data/shards/shard_0000.bin \\
           shard_0000.bin --repo-type dataset
""")
    return 0


if __name__ == "__main__":
    sys.exit(main())
