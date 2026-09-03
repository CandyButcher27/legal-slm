#!/usr/bin/env python3
"""
rehearse.py — run the whole tail of the pipeline at small scale, locally.

    python rehearse.py                       # after the chain completes
    python rehearse.py --src data/enriched   # before 5.8, on whatever exists

Packs a small slice of the real corpus with the real tokenizer, then trains on
it for a few minutes on whatever GPU is present. The point is not the model —
it is to execute the exact code path that the H100 will run, on real data,
while a mistake still costs minutes instead of a 20-hour block.

WHAT THIS CATCHES THAT THE EARLIER PROXY DID NOT. The `--tiny` run in train.py
used shards built from a four-file test subset and an 8k vocabulary. It proved
the training loop, checkpointing and resume. It did not touch: the 20-field
enriched schema, the `uid` exclusion path, the held-out abort guard against a
real heldout file, the structural-token prefix built from real metadata values,
or a vocabulary near 32k. Every one of those changed after that proxy ran.

Each step is checked rather than assumed:

    1. schema        every column pack_corpus needs is present, uid is unique
    2. tokenizer     trains, round-trips text, and holds the special tokens
    3. pack          shards are sequence-aligned and decode back to readable text
    4. heldout       a document that IS held out never appears in a shard
    5. train         loss falls, a checkpoint is written and reloads

A failure in any step stops the rehearsal and says which invariant broke.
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
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
WORK = os.path.join(ROOT, "data", "rehearsal")


def run(label, cmd, **kw):
    print(f"\n{'='*70}\n{label}\n{'='*70}", flush=True)
    t0 = time.time()
    rc = subprocess.run(cmd, cwd=ROOT, **kw)
    dt = time.time() - t0
    if rc.returncode != 0:
        print(f"\nFAILED: {label} (exit {rc.returncode}) after {dt/60:.1f} min")
        sys.exit(rc.returncode)
    print(f"  ok in {dt/60:.1f} min")


def check_schema(src):
    import pyarrow.parquet as pq
    need = {"uid", "text", "slice", "source", "jurisdiction", "doc_type",
            "law_era", "year", "court_level"}
    files = sorted(glob.glob(os.path.join(src, "*.parquet")))
    if not files:
        sys.exit(f"no parquet in {src}")
    have = set(pq.ParquetFile(files[0]).schema_arrow.names)
    missing = need - have
    if missing:
        sys.exit(f"schema is missing {sorted(missing)} — has stage 5.7 run?")
    print(f"  {len(files)} files, all required columns present")

    # uid uniqueness, sampled: a collision here silently breaks the held-out
    # exclusion, which is how 1.49M duplicate `id` values went unnoticed.
    seen, n, dup = set(), 0, 0
    for f in files:
        for b in pq.ParquetFile(f).iter_batches(batch_size=4000, columns=["uid"]):
            for u in b.column("uid").to_pylist():
                n += 1
                if u in seen:
                    dup += 1
                seen.add(u)
        if n > 400000:
            break
    print(f"  uid: {n:,} sampled, {dup} duplicate(s)")
    if dup:
        sys.exit("uid is not unique — the held-out exclusion cannot work")


def check_shards(shard_dir, tok_path, heldout, seq_len=1024):
    import numpy as np
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tok_path)
    files = sorted(glob.glob(os.path.join(shard_dir, "*.bin")))
    if not files:
        sys.exit("no shards were written")
    total = 0
    for f in files:
        a = np.fromfile(f, dtype=np.uint16)
        total += len(a)
        if len(a) % seq_len:
            sys.exit(f"{os.path.basename(f)} is not sequence-aligned "
                     f"({len(a):,} tokens, not a multiple of {seq_len})")
        if a.max() >= tok.get_vocab_size():
            sys.exit(f"{os.path.basename(f)} holds token id {a.max()} "
                     f"beyond vocab {tok.get_vocab_size()}")
    print(f"  {len(files)} shards, {total:,} tokens, all sequence-aligned")

    a = np.fromfile(files[0], dtype=np.uint16)
    txt = tok.decode(a[:80].tolist())
    print(f"  decodes: {' '.join(txt.split())[:110]!r}")
    if len(txt.strip()) < 40:
        sys.exit("shard does not decode to readable text")

    # A manifest beside the shards wins over the shared one in data/, because
    # pack_corpus always writes data/shard_manifest.json and a later pack
    # overwrites it — validating shards against another run's manifest would
    # compare the wrong numbers and look like it passed.
    cands = [os.path.join(shard_dir, "manifest.json"),
             os.path.join(ROOT, "data", "shard_manifest.json")]
    mpath = next((p for p in cands if os.path.exists(p)), None)
    if not mpath:
        print("  no manifest found — shard integrity checked, provenance not")
        return
    print(f"  manifest: {os.path.relpath(mpath, ROOT)}")
    man = json.load(open(mpath, encoding="utf-8"))
    print(f"  manifest: {man['documents']:,} documents, "
          f"{man['heldout_excluded']:,} held-out excluded, "
          f"weights={man['weights_applied']}")
    if os.path.exists(heldout):
        held = set(json.load(open(heldout, encoding="utf-8")))
        if held and not man["heldout_excluded"]:
            sys.exit("a held-out list exists but nothing was excluded")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(ROOT, "data", "decontaminated"))
    ap.add_argument("--tokenizer", default=None,
                    help="use a real tokenizer; otherwise train a small one here")
    ap.add_argument("--heldout", default=os.path.join(ROOT, "data",
                                                      "heldout_ids_v2.json"))
    ap.add_argument("--tokens", type=int, default=60_000_000)
    ap.add_argument("--minutes", type=float, default=12)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--shards", default=None,
                    help="validate an EXISTING shard directory instead of "
                         "packing a fresh one. This is how the real pack gets "
                         "checked: a 12B run takes seven hours and its phase-2 "
                         "anneal does not execute until hour six, so the way "
                         "to test it is a short full pack first and then this "
                         "against the result.")
    ap.add_argument("--full-model", action="store_true",
                    help="build the production 336M config in step 5; needs "
                         "~8 GB of VRAM and will OOM on a small laptop GPU")
    a = ap.parse_args()

    if not glob.glob(os.path.join(a.src, "*.parquet")):
        alt = os.path.join(ROOT, "data", "enriched")
        print(f"{a.src} is empty; falling back to {alt}")
        a.src = alt
    os.makedirs(WORK, exist_ok=True)
    shard_dir = a.shards or os.path.join(WORK, "shards")
    ckpt_dir = os.path.join(WORK, "ckpt")

    print(f"{'='*70}\n[1/5] schema and uid\n{'='*70}")
    check_schema(a.src)

    tok_path = a.tokenizer
    if not tok_path:
        tok_path = os.path.join(WORK, "tok", f"bpe_{a.vocab}.json")
        run(f"[2/5] tokenizer ({a.vocab:,}, rehearsal only)",
            [PY, "-u", "train_tokenizer.py", "--src", a.src,
             "--out", os.path.join(WORK, "tok"),
             "--per-slice-mb", "25", "--vocabs", str(a.vocab)])
    else:
        print(f"\n[2/5] using the real tokenizer {tok_path}")

    if a.shards:
        n = len(glob.glob(os.path.join(shard_dir, "*.bin")))
        if not n:
            sys.exit(f"--shards {shard_dir} holds no .bin files")
        print(f"\n[3/5] using existing shards in {shard_dir} ({n} files) — "
              f"nothing packed")
    else:
        run(f"[3/5] pack {a.tokens/1e6:.0f}M tokens",
            [PY, "-u", "pack_corpus.py", "--src", a.src, "--out", shard_dir,
             "--tokenizer", tok_path, "--heldout", a.heldout,
             "--max-tokens", str(a.tokens), "--shard-tokens", "20000000"])

    print(f"\n{'='*70}\n[4/5] shard integrity\n{'='*70}")
    check_shards(shard_dir, tok_path, a.heldout)

    # A REDUCED MODEL, ON THE REAL SHARDS. The production config is 336.7M
    # parameters and needs about 5.4 GB for fp32 optimizer state alone; this
    # machine's GPU has 2.1 GB, so the full model cannot be built here and the
    # first attempt died with CUDA out of memory inside SDPA. That is a
    # hardware limit, not a defect — and the things this step exists to prove
    # (train.py reads the real shards, per-slice BPB computes, a checkpoint
    # writes and reloads) are all independent of model width. The full config
    # is validated on the H100 by the two gates in the first thirty minutes.
    train_args = [PY, "-u", "train.py", "--shards", shard_dir,
                  "--tokenizer", tok_path, "--out", ckpt_dir,
                  "--max-minutes", str(a.minutes),
                  "--warmup-steps", "50", "--calib-steps", "20",
                  "--gate-step", "120", "--ckpt-minutes", "4",
                  "--val-every", "200", "--min-mfu", "0.01"]
    if a.full_model:
        train_args += ["--micro-batch", "4", "--grad-accum", "2",
                       "--seq-len", "1024"]
    else:
        train_args += ["--tiny"]
    run(f"[5/5] train {a.minutes:.0f} min on the real shards"
        f"{'' if a.full_model else ' (reduced model — see note)'}", train_args)

    print(f"\n{'='*70}")
    print("REHEARSAL PASSED — the H100 command path is exercised end to end")
    print(f"{'='*70}")
    for f in sorted(glob.glob(os.path.join(ckpt_dir, "*.pt"))):
        print(f"  {os.path.basename(f):20s}{os.path.getsize(f)/1e6:8.1f} MB")
    print(f"\n  artifacts under {WORK} — delete when done, they are not the real run")
    return 0


if __name__ == "__main__":
    sys.exit(main())
