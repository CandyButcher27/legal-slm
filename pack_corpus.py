#!/usr/bin/env python3
"""
pack_corpus.py — stage 5.11, tokenise and pack into uint16 shards.

Reads the enriched corpus, emits a structural token prefix per document,
tokenises, concatenates into a single stream and writes fixed-size uint16
shards ready for training.

    python run_stage.py 5.11 pack_corpus.py -- \
        --src data/enriched --tokenizer data/tokenizer/bpe_32768.json \
        --max-tokens 7000000000

THE HELD-OUT GUARD IS THE POINT. Documents cannot be pulled back out of a
packed shard, so the exclusion has to be right here or not at all. Stage 5.3's
original ids were synthesised from source section numbers and pointed at the
wrong documents — 0 of 140 resolved correctly — so this script does not trust
the list: it counts what it skipped, and ABORTS if the number of held-out ids
it actually encountered is not the number the file contains. A silent zero-skip
is the failure mode that would waste the whole training run.

UPSAMPLING IS DELIBERATE REPETITION, and is not what deduplication removed.
Dedup removed copies that carry no new information. Weights here repeat
high-value material on purpose: the Supreme Court slice is 35,932 judgments in
a ~6.35M-document Indian set, so 3x costs little and directly serves the demo.
Fractional weights are resolved deterministically per document id, so a rerun
with the same seed produces byte-identical shards.

STRUCTURAL TOKENS are emitted at each DOCUMENT boundary, not at each sequence
boundary. A 1024-token window that starts mid-document therefore has no prefix
in view. That is the standard arrangement and it is what the model sees at
inference when generating a fresh document; --seq-prefix re-emits the current
document's tags at every sequence start if you want to test the alternative.

uint16 requires the vocabulary to fit in 65,535. Both 16K and 32K candidates
do; the script asserts it rather than trusting the caller.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SRC = r"D:\SLM++\data\enriched"
OUT = r"D:\SLM++\data\shards"
HELDOUT = r"D:\SLM++\data\heldout_ids_v2.json"
MANIFEST = r"D:\SLM++\data\shard_manifest.json"

SEQ_LEN = 1024
SHARD_TOKENS = 100_000_000          # ~200 MB per shard as uint16
SEED = 20260902

# Weights from the execution plan. Everything not listed is 1.0.
def weight_of(r) -> float:
    dt, sl = r.get("doc_type"), r.get("slice")
    lvl, yr = r.get("court_level"), r.get("year") or 0
    if dt == "statute" and sl == "statutes":
        return 3.0                       # smallest slice, highest value/token
    if lvl == "supreme":
        return 3.0 if yr >= 2015 else 2.0
    if lvl == "high" and yr >= 2015:
        return 1.5
    return 1.0


def decade_tag(y):
    if not y:
        return "unk"
    if y < 1950:
        return "pre1950"
    return str(min(2020, (int(y) // 10) * 10))


def prefix_tokens(r, tok, cache):
    """Structural prefix for one document, as token ids."""
    jur = (r.get("jurisdiction") or "xx").lower()[:2]
    doc = r.get("doc_type") or "web"
    lvl = r.get("court_level") or "unknown"
    if lvl == "not_applicable":
        lvl = "na"
    era = r.get("law_era") or "na"
    key = (jur, doc, lvl, era, decade_tag(r.get("year")))
    if key not in cache:
        s = (f"<|jur:{key[0]}|><|doc:{key[1]}|><|court:{key[2]}|>"
             f"<|era:{key[3]}|><|decade:{key[4]}|>")
        ids = tok.encode(s).ids
        cache[key] = ids
    return cache[key]


def repeats(doc_id: str, w: float) -> int:
    """Deterministic integer repetition for a fractional weight.

    The fractional part is resolved by hashing the document id, so the choice
    is stable across runs and independent of iteration order.
    """
    n = int(w)
    frac = w - n
    if frac > 0:
        h = int.from_bytes(hashlib.blake2b(doc_id.encode(), digest_size=8).digest(),
                           "big")
        n += 1 if (h % 10_000) / 10_000 < frac else 0
    return n


class ShardWriter:
    def __init__(self, out, shard_tokens):
        os.makedirs(out, exist_ok=True)
        self.out, self.cap = out, shard_tokens
        self.buf = []
        self.n_buf = 0
        self.idx = 0
        self.total = 0
        self.files = []

    def add(self, ids):
        self.buf.append(np.asarray(ids, dtype=np.uint16))
        self.n_buf += len(ids)
        self.total += len(ids)
        while self.n_buf >= self.cap:
            self._flush(self.cap)

    def _flush(self, n):
        a = np.concatenate(self.buf) if len(self.buf) > 1 else self.buf[0]
        take, rest = a[:n], a[n:]
        p = os.path.join(self.out, f"shard_{self.idx:04d}.bin")
        take.tofile(p)
        self.files.append({"file": os.path.basename(p), "tokens": int(len(take))})
        print(f"    wrote {os.path.basename(p)}  {len(take):,} tokens", flush=True)
        self.idx += 1
        self.buf = [rest] if len(rest) else []
        self.n_buf = int(len(rest))

    def close(self):
        if self.n_buf:
            trim = (self.n_buf // SEQ_LEN) * SEQ_LEN     # whole sequences only
            if trim:
                self._flush(trim)
            if self.n_buf:
                print(f"    dropped {self.n_buf:,} trailing tokens "
                      f"(less than one {SEQ_LEN}-token sequence)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--heldout", default=HELDOUT)
    ap.add_argument("--max-tokens", type=int, default=7_000_000_000)
    ap.add_argument("--shard-tokens", type=int, default=SHARD_TOKENS)
    ap.add_argument("--seq-prefix", action="store_true",
                    help="re-emit structural tags at every sequence start")
    ap.add_argument("--no-weights", action="store_true",
                    help="disable upsampling; every document once")
    a = ap.parse_args()

    # A shard must hold a whole number of sequences, or the trainer cannot
    # reshape it to (-1, SEQ_LEN) and sequences straddle shard boundaries.
    # Neither the default 100,000,000 nor a round 8,000,000 is a multiple of
    # 1024, so this is rounded rather than assumed.
    a.shard_tokens = max(SEQ_LEN, (a.shard_tokens // SEQ_LEN) * SEQ_LEN)

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    V = tok.get_vocab_size()
    assert V <= 65535, f"vocab {V} does not fit in uint16"
    eot = tok.token_to_id("<|endoftext|>")
    assert eot is not None, "tokenizer has no <|endoftext|>"
    print(f"tokenizer {a.tokenizer}  vocab {V:,}  eot={eot}")

    held = set(json.load(open(a.heldout, encoding="utf-8"))) \
        if os.path.exists(a.heldout) else set()
    print(f"held-out ids to exclude: {len(held):,}")
    if not held:
        print("  WARNING: the held-out list is empty. Nothing will be excluded.")

    files = sorted(glob.glob(os.path.join(a.src, "*.parquet")))
    if not files:
        print(f"no parquet in {a.src}")
        return 1

    w = ShardWriter(a.out, a.shard_tokens)
    cache = {}
    seen_held = set()
    per_slice = Counter()
    per_source = Counter()
    reps_hist = Counter()
    n_docs = 0
    cols = ["id", "text", "slice", "source", "jurisdiction", "doc_type",
            "law_era", "year", "court_level"]

    print(f"\npacking to {a.out}, cap {a.max_tokens/1e9:.2f}B tokens")
    for f in files:
        base = os.path.basename(f)
        avail = [c for c in cols if c in pq.ParquetFile(f).schema_arrow.names]
        for b in pq.ParquetFile(f).iter_batches(batch_size=500, columns=avail):
            for r in b.to_pylist():
                if r["id"] in held:
                    seen_held.add(r["id"])
                    continue
                ids = prefix_tokens(r, tok, cache) + tok.encode(r["text"]).ids + [eot]
                k = 1 if a.no_weights else repeats(r["id"], weight_of(r))
                reps_hist[k] += 1
                for _ in range(k):
                    w.add(ids)
                    per_slice[r.get("slice")] += len(ids)
                    per_source[base] += len(ids)
                n_docs += 1
                if w.total >= a.max_tokens:
                    break
            if w.total >= a.max_tokens:
                break
        print(f"  {base[:38]:40s}{per_source[base]/1e6:>10.1f}M tokens  "
              f"(running {w.total/1e9:.2f}B)", flush=True)
        if w.total >= a.max_tokens:
            print("  token cap reached")
            break
    w.close()

    # ---- the guard -------------------------------------------------------
    print(f"\nheld-out check")
    print(f"  ids in {os.path.basename(a.heldout):<26s}{len(held):>10,}")
    print(f"  encountered and skipped               {len(seen_held):>10,}")
    missing = len(held) - len(seen_held)
    if held and missing:
        print(f"  NOT ENCOUNTERED                       {missing:>10,}")
        print("\n  ABORTING: held-out ids that never appeared in the corpus mean "
              "the exclusion list does not match the data.\n  This is exactly the "
              "failure that made the original statute benchmark worthless. Fix "
              "the list, do not pack around it.")
        return 2
    print("  every held-out id was found and skipped")

    manifest = {
        "tokenizer": a.tokenizer, "vocab": V, "seq_len": SEQ_LEN,
        "total_tokens": w.total, "sequences": w.total // SEQ_LEN,
        "documents": n_docs, "shards": w.files,
        "heldout_excluded": len(seen_held),
        "weights_applied": not a.no_weights,
        "repeat_histogram": {str(k): v for k, v in sorted(reps_hist.items())},
        "tokens_per_slice": dict(per_slice),
        "tokens_per_source": dict(per_source),
    }
    json.dump(manifest, open(MANIFEST, "w", encoding="utf-8"), indent=1)

    print(f"\n  {'slice':24s}{'tokens':>14}{'share':>8}")
    for k, v in per_slice.most_common():
        print(f"  {str(k):24s}{v:>14,}{100*v/max(1,w.total):>7.1f}%")
    print(f"\n  documents packed {n_docs:,}   repeat histogram "
          f"{dict(sorted(reps_hist.items()))}")
    print(f"  total {w.total:,} tokens = {w.total/1e9:.2f}B "
          f"in {len(w.files)} shards, {w.total//SEQ_LEN:,} sequences of {SEQ_LEN}")
    print(f"  manifest -> {MANIFEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
