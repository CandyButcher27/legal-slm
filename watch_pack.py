#!/usr/bin/env python3
"""
watch_pack.py — validate shards as they appear, and watch memory while packing.

    python watch_pack.py --shards data/shards_v2 --expect 120

Run this alongside a long pack. Every --every seconds it:

  1. validates any shard that appeared since the last check — sequence
     alignment, every id inside the vocabulary, and a decode of the first
     tokens — so a corrupt shard is caught at minute 4 rather than hour 7;
  2. records the packer's resident set size and the machine's free RAM.

WHY THE MEMORY LINE EXISTS. The first 12B pack died at 3.3B tokens with
"memory allocation of 3407872 bytes failed". The cause was the anneal pool
held as Python list[int] — 36 bytes per token, 5.87 GB by the end of phase 1 on
a 15.8 GB machine — and it was invisible until the process was already dead.
array("H") cuts that to 0.33 GB, but a growth curve is the only way to know the
fix held. RSS climbing steadily rather than plateauing means stop and look, and
the log gives half an hour of warning instead of a post-mortem.

WHY IT NEVER TOUCHES THE PACKER. It only reads. A watchdog that can kill the
thing it watches is a second way to lose seven hours of work; if RSS climbs,
that is a decision for a person.

Shards are immutable once written, so validating a completed one while the pack
continues is safe. Only the newest file can be partial, and it is skipped until
the next one appears after it.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.abspath(__file__))
SEQ_LEN = 1024


def ps(cmd):
    return subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                          capture_output=True, text=True).stdout.strip()


def mem():
    """(packer RSS GB, free RAM GB). RSS is None when no packer is running."""
    out = ps("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
             "Where-Object { $_.CommandLine -like '*pack_corpus*' } | "
             "Measure-Object -Property WorkingSetSize -Sum | "
             "Select-Object -ExpandProperty Sum")
    rss = int(out) / 1e9 if out.isdigit() else None
    free = ps("(Get-CimInstance Win32_OperatingSystem)."
              "FreePhysicalMemory")
    return rss, (int(free) / 1e6 if free.isdigit() else float("nan"))


def check(path, tok, vocab):
    a = np.fromfile(path, dtype=np.uint16)
    name = os.path.basename(path)
    if len(a) == 0:
        return f"{name}  EMPTY"
    if len(a) % SEQ_LEN:
        return (f"{name}  NOT ALIGNED — {len(a):,} tokens, not a multiple "
                f"of {SEQ_LEN}")
    hi = int(a.max())
    if hi >= vocab:
        return f"{name}  BAD ID {hi} >= vocab {vocab}"
    txt = " ".join(tok.decode(a[:60].tolist(),
                              skip_special_tokens=False).split())
    if len(txt.strip()) < 30:
        return f"{name}  does not decode to readable text"
    return f"{name}  ok  {len(a):,} tok  max_id {hi}  {txt[:64]!r}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default=os.path.join("data", "shards_v2"))
    ap.add_argument("--tokenizer",
                    default=os.path.join("data", "tokenizer", "bpe_32768.json"))
    ap.add_argument("--expect", type=int, default=120,
                    help="shards expected, for the progress line only")
    ap.add_argument("--every", type=int, default=300)
    ap.add_argument("--log", default=os.path.join("runs", "logs",
                                                  "watch_pack.jsonl"))
    a = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    vocab = tok.get_vocab_size()
    os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)
    print(f"watching {a.shards}  vocab {vocab:,}  every {a.every}s")

    seen, t0, peak = set(), time.time(), 0.0
    while True:
        files = sorted(glob.glob(os.path.join(a.shards, "*.bin")))
        # the newest file may still be being written; only validate the rest
        settled = files[:-1] if files else []
        for f in settled:
            if f in seen:
                continue
            seen.add(f)
            line = check(f, tok, vocab)
            print(f"  [{(time.time()-t0)/60:6.1f} min] {line}", flush=True)
            if " ok " not in line:
                print("  ^^ THIS SHARD IS BAD. The pack is still running; stop "
                      "it and investigate rather than letting it finish.",
                      flush=True)

        rss, free = mem()
        peak = max(peak, rss or 0.0)
        done = len(files)
        el = (time.time() - t0) / 60
        eta = (el / done * (a.expect - done)) if done else float("nan")
        print(f"  [{el:6.1f} min] {done:3d}/{a.expect} shards  "
              f"rss {rss if rss is None else round(rss, 2)} GB  "
              f"peak {peak:.2f}  free {free:.1f} GB  eta {eta/60:.1f} h",
              flush=True)
        with open(a.log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"t": round(el, 1), "shards": done,
                                 "rss_gb": rss, "peak_gb": round(peak, 2),
                                 "free_gb": round(free, 1)}) + "\n")

        if rss is None and done:
            print(f"\npacker is no longer running after {el:.0f} min with "
                  f"{done} shards. Check runs/logs/pack2.out for whether it "
                  f"finished or died.")
            return 0
        time.sleep(a.every)


if __name__ == "__main__":
    sys.exit(main())
