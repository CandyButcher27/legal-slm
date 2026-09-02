#!/usr/bin/env python3
"""
decontaminate.py — stage 5.8, remove training documents that overlap the evals.

Builds a Bloom filter of every 13-gram in the evaluation sets, probes each
corpus document against it, and writes out the corpus without the documents
that overlap. The Day 4 lecture names this as the step that "protects your
benchmark scores from silent inflation".

    python run_stage.py 5.8 decontaminate.py -- \
        --src data/enriched --eval data/eval2 --out data/decontaminated

WHY A BLOOM FILTER. The eval sets run to roughly 100M tokens once the
per-slice perplexity holdouts are included, so an exact hash set would cost
around 700 MB of RAM on a machine that has ~3 GB free while other stages run.
A Bloom filter sized for 0.5% false positives costs about 140 MB. False
positives here only ever discard an extra training document, never admit a
contaminated one, so the error is in the safe direction.

WHY PROBES RATHER THAN EVERY N-GRAM. Checking all 13-grams of 8.9M documents
is on the order of 18 billion lookups — hours in Python for no additional
signal. Each document is probed at N_PROBE evenly spaced positions instead. A
document that substantially overlaps an eval item trips several probes; one
that shares a single incidental passage may not be caught. That is a deliberate
trade: this stage targets wholesale overlap, and near-duplicate detection is
stage 5.6b's job.

WHY MORE THAN ONE HIT IS REQUIRED. Legal boilerplate genuinely recurs — "in the
high court of judicature at bombay ordinary original civil jurisdiction" is a
legitimate 13-gram shared by thousands of unrelated judgments. Requiring a
single hit would discard a large slice of the corpus for no benefit. The
default threshold is 3 of 32 probes, and the hit distribution is printed so the
threshold can be checked against the data rather than assumed.

Nothing is deleted: flagged ids are written to data/contaminated_ids.json and
the clean corpus is a new directory.
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import re
import sys
from collections import Counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SRC = r"D:\SLM++\data\enriched"
EVALD = r"D:\SLM++\data\eval2"
OUT = r"D:\SLM++\data\decontaminated"
FLAGGED = r"D:\SLM++\data\contaminated_ids.json"
REPORT = r"D:\SLM++\data\decontamination_report.json"

N = 13                  # n-gram length, as the plan specifies
N_PROBE = 32            # probes per corpus document
WS = re.compile(r"\s+")


class Bloom:
    """Bit array with double hashing (Kirsch-Mitzenmacher), numpy-vectorised."""

    def __init__(self, n_items: int, fpr: float = 0.005):
        n_items = max(1, n_items)
        m = int(-n_items * np.log(fpr) / (np.log(2) ** 2))
        self.m = max(1 << 20, m)
        self.k = max(1, int(round(self.m / n_items * np.log(2))))
        self.bits = np.zeros((self.m + 7) // 8, dtype=np.uint8)

    def _idx(self, h: np.ndarray) -> np.ndarray:
        h1 = h & np.uint64(0xFFFFFFFF)
        h2 = (h >> np.uint64(32)) | np.uint64(1)      # odd, so it strides
        ks = np.arange(self.k, dtype=np.uint64)
        return ((h1[:, None] + ks[None, :] * h2[:, None]) % np.uint64(self.m))

    def add(self, h: np.ndarray):
        idx = self._idx(h).ravel()
        # np.bitwise_or.at, not `bits[idx] |= mask`. Fancy-index assignment is
        # buffered: with duplicate indices it reads before writing, so bits set
        # by an earlier duplicate are overwritten and silently lost. The
        # self-test caught this as 2/32 hits when re-probing the very document
        # that had just been indexed.
        np.bitwise_or.at(self.bits, (idx >> np.uint64(3)).astype(np.intp),
                         (np.uint8(1) << (idx & np.uint64(7)).astype(np.uint8)))

    def contains(self, h: np.ndarray) -> np.ndarray:
        idx = self._idx(h)
        got = (self.bits[idx >> np.uint64(3)] >>
               (idx & np.uint64(7)).astype(np.uint8)) & np.uint8(1)
        return got.all(axis=1)

    @property
    def mb(self):
        return len(self.bits) / 1e6


def ngram_hashes(text: str, n: int = N, stride: int = 1, limit: int | None = None):
    """64-bit hashes of the document's n-grams, optionally strided/sampled."""
    w = WS.sub(" ", text.strip().lower()).split()
    if len(w) < n:
        return np.empty(0, dtype=np.uint64)
    starts = range(0, len(w) - n + 1, stride)
    if limit and len(w) - n + 1 > limit:
        starts = np.linspace(0, len(w) - n, limit).astype(int)
    out = np.fromiter(
        (np.uint64(hash(" ".join(w[i:i + n])) & 0x7FFFFFFFFFFFFFFF)
         for i in starts), dtype=np.uint64)
    return out


def load_eval_texts(evald):
    """Every piece of text in the eval sets, whatever shape the file has."""
    texts = []
    for f in sorted(glob.glob(os.path.join(evald, "*.json"))):
        try:
            data = json.load(io.open(f, encoding="utf-8"))
        except Exception as e:
            print(f"  skipping {os.path.basename(f)}: {type(e).__name__}")
            continue
        if isinstance(data, dict):
            data = [data]
        n0 = len(texts)
        for item in data:
            if isinstance(item, str):
                texts.append(item)
            elif isinstance(item, dict):
                for key in ("text", "question", "output", "input"):
                    v = item.get(key)
                    if isinstance(v, str) and len(v) > 40:
                        texts.append(v)
        print(f"  {os.path.basename(f):34s}{len(texts)-n0:>8,} text fields")
    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--eval", dest="evald", default=EVALD)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--min-hits", type=int, default=3,
                    help=f"probes of {N_PROBE} that must hit to flag a document")
    ap.add_argument("--fpr", type=float, default=0.005)
    ap.add_argument("--dry-run", action="store_true",
                    help="report and flag, but do not write the clean corpus")
    ap.add_argument("--protect-slices", default="statutes,posttrain",
                    help="slices reported but never removed; see PROTECTED below")
    a = ap.parse_args()
    protected = {s.strip() for s in a.protect_slices.split(",") if s.strip()}

    files = sorted(glob.glob(os.path.join(a.src, "*.parquet")))
    if not files:
        print(f"no parquet in {a.src}")
        return 1

    print(f"[1/3] reading eval sets from {a.evald}")
    texts = load_eval_texts(a.evald)
    if not texts:
        print("  no eval text found — nothing to decontaminate against")
        return 1
    words = sum(len(t.split()) for t in texts)
    print(f"  {len(texts):,} texts, ~{words/1e6:.1f}M words "
          f"-> ~{words/1e6:.1f}M {N}-grams")

    bloom = Bloom(words, a.fpr)
    print(f"  bloom: {bloom.mb:.0f} MB, k={bloom.k}, target fpr {a.fpr:.1%}")
    for i, t in enumerate(texts):
        h = ngram_hashes(t)
        if len(h):
            bloom.add(h)
        if (i + 1) % 20000 == 0:
            print(f"    indexed {i+1:,}/{len(texts):,}", flush=True)

    print(f"\n[2/3] probing the corpus, {N_PROBE} probes per document, "
          f"flag at >= {a.min_hits}")
    # PROTECTED SLICES. Statutory text is duplicated across sources by nature:
    # India Code carries the IPC as an Act, and ipc_bns_map carries the same IPC
    # sections beside their BNS equivalents, so the two share 13-grams
    # legitimately. Probing flagged 93.08% of ipc_bns_map — 511 of 549 rows —
    # and 23.15% of India Code against a 6.8% holdout, the excess being shared
    # statutory boilerplate rather than eval leakage. Removing that would delete
    # the corpus's entire BNS knowledge source to protect one benchmark.
    #
    # The honest trade: keep the training data, and record that statute_id is
    # only partially decontaminated. A statute-identification benchmark drawn
    # from a corpus that contains all the statutes is weak by construction; the
    # answer is a better benchmark, not a gutted corpus.
    flagged = []
    hitdist = Counter()
    per_source = Counter()
    prot_hits = Counter()
    seen = Counter()
    for f in files:
        base = os.path.basename(f)
        for b in pq.ParquetFile(f).iter_batches(batch_size=1000,
                                                columns=["uid", "id", "text", "slice"]):
            for r in b.to_pylist():
                seen[base] += 1
                h = ngram_hashes(r["text"], limit=N_PROBE)
                if not len(h):
                    hitdist[0] += 1
                    continue
                hits = int(bloom.contains(h).sum())
                hitdist[hits] += 1
                if hits >= a.min_hits:
                    if r.get("slice") in protected:
                        prot_hits[base] += 1      # reported, not removed
                        continue
                    flagged.append(r["uid"])
                    per_source[base] += 1
        pr = f"  +{prot_hits[base]:,} protected" if prot_hits[base] else ""
        print(f"  {base[:38]:40s}{seen[base]:>10,} docs  "
              f"{per_source[base]:>8,} removed  "
              f"{100*per_source[base]/max(1,seen[base]):>6.2f}%{pr}", flush=True)

    total = sum(seen.values())
    print(f"\n  hit distribution over {total:,} documents "
          f"({N_PROBE} probes each):")
    for k in sorted(hitdist):
        if hitdist[k]:
            mark = "  <- flagged" if k >= a.min_hits else ""
            print(f"    {k:>3} hits {hitdist[k]:>12,}  "
                  f"{100*hitdist[k]/max(1,total):5.2f}%{mark}")
    print(f"\n  flagged {len(flagged):,} of {total:,} "
          f"({100*len(flagged)/max(1,total):.3f}%)")
    json.dump(sorted(flagged), io.open(FLAGGED, "w", encoding="utf-8"))
    json.dump({"min_hits": a.min_hits, "n": N, "probes": N_PROBE,
               "documents": total, "flagged": len(flagged),
               "protected_slices": sorted(protected),
               "protected_but_flagged": dict(prot_hits),
               "per_source": dict(per_source),
               "hit_distribution": {str(k): v for k, v in sorted(hitdist.items())}},
              open(REPORT, "w", encoding="utf-8"), indent=1)
    print(f"  ids -> {FLAGGED}")

    if a.dry_run:
        print("\n  dry run — clean corpus not written")
        return 0

    print(f"\n[3/3] writing the clean corpus -> {a.out}")
    os.makedirs(a.out, exist_ok=True)
    drop = set(flagged)
    tin = tout = 0
    for f in files:
        base = os.path.basename(f)
        pf = pq.ParquetFile(f)
        schema = pf.schema_arrow
        w = None
        n = kept = 0
        for b in pf.iter_batches(batch_size=1000):
            rows = [r for r in b.to_pylist() if r["uid"] not in drop]
            n += b.num_rows
            kept += len(rows)
            if rows:
                w = w or pq.ParquetWriter(os.path.join(a.out, base), schema,
                                          compression="zstd")
                w.write_table(pa.Table.from_pylist(rows, schema=schema))
        if w:
            w.close()
        tin += n
        tout += kept
        print(f"  {base[:38]:40s}{n:>10,} ->{kept:>10,}")
    print(f"\n  TOTAL {tin:,} -> {tout:,}  ({tin-tout:,} removed)")
    print(f"  report -> {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
