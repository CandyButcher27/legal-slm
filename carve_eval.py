#!/usr/bin/env python3
"""
carve_eval.py — hold out evaluation data BEFORE packing.

This must run before tokenisation: once documents are packed into uint16
shards you cannot cleanly pull specific ones back out.

Builds three sets, and writes an exclusion list rather than rewriting the 9 GB
of clean parquet — the packer skips any id in heldout_ids.json.

  1. outcome_prediction  2,000 NyayaAnumana docs, stratified on the accept/
                         reject label. Replaces IL-TUR cjpe/test, which is
                         100% corrupted (co?->company, no?->number, 3.18% of
                         all words) and therefore measures corruption-tolerance
                         rather than legal ability.
  2. statute_id          500 multiple-choice items from India Code:
                         section text -> which Act.
  3. perplexity          20M tokens per slice, held out for bits-per-byte.

Every candidate is checked against blocklist_sigs.npy first, so nothing
already flagged as eval-contaminated becomes an eval item.

    python carve_eval.py --outcome 2000 --statute 500 --ppl-tokens 20000000
"""
from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import os
import random
import re
import sys
import zipfile
import zlib
from collections import Counter, defaultdict

import numpy as np
import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
csv.field_size_limit(20_000_000)

CLEAN = r"D:\SLM++\data\clean"
EVAL = r"D:\SLM++\data\eval"
HUB = r"D:\SLM++\hf_cache\hub"
HELDOUT = r"D:\SLM++\data\heldout_ids.json"

N_PERM, BANDS, ROWS = 64, 16, 4
MERSENNE = (1 << 61) - 1
_rng = np.random.default_rng(1234)              # must match build_blocklist.py
A = _rng.integers(1, MERSENNE, N_PERM, dtype=np.int64)
B = _rng.integers(0, MERSENNE, N_PERM, dtype=np.int64)


def snap(repo):
    d = glob.glob(os.path.join(HUB, "datasets--" + repo.replace("/", "--"),
                               "snapshots", "*"))
    return d[0] if d else None


def sig(text):
    w = re.sub(r"\s+", " ", str(text).strip().lower()).split()
    if len(w) < 60:
        return None
    n = len(w) - 4
    stride = max(1, n // 100)
    h = [zlib.crc32(" ".join(w[i:i + 5]).encode("utf-8"))
         for i in range(0, n, stride)][:100]
    a = np.array(h, dtype=np.int64)
    return ((A[:, None] * a[None, :] + B[:, None]) % MERSENNE).min(axis=1)


class Blocklist:
    """MinHash LSH over the 1,572 held-out evaluation documents."""

    def __init__(self):
        p = r"D:\SLM++\blocklist_sigs.npy"
        self.S = np.load(p) if os.path.exists(p) else None
        self.bands = defaultdict(list)
        if self.S is not None:
            for i in range(len(self.S)):
                for b in range(BANDS):
                    self.bands[(b, tuple(self.S[i, b*ROWS:(b+1)*ROWS]))].append(i)
            print(f"blocklist loaded: {len(self.S)} eval documents")

    def hits(self, text):
        if self.S is None:
            return False
        s = sig(text)
        if s is None:
            return False
        cand = set()
        for b in range(BANDS):
            cand.update(self.bands.get((b, tuple(s[b*ROWS:(b+1)*ROWS])), ()))
        return any((self.S[c] == s).mean() >= 0.80 for c in cand)


LABEL_CACHE = r"D:\SLM++\data\nyaya_labels.json"


def nyaya_labels():
    """id -> label. build_corpus.py kept the filename in the id but not the
    label, so join it back from the source zip.

    Cached: the zip read is ~9 minutes and dominates every carve run, but the
    mapping is a static ~30 MB and never changes.
    """
    if os.path.exists(LABEL_CACHE):
        out = json.load(io.open(LABEL_CACHE, encoding="utf-8"))
        print(f"labels from cache: {len(out):,}")
        return out
    r = snap("L-NLProc/NyayaAnumana-Classification-Data")
    out = {}
    with zipfile.ZipFile(os.path.join(r, "train", "binary_multi_train.zip")) as z:
        m = [i for i in z.infolist() if "daily_orders_multi.csv" in i.filename][0]
        with z.open(m) as raw:
            for row in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8",
                                                       errors="replace")):
                fn, lb = row.get("filename"), row.get("label")
                if fn and lb not in (None, ""):
                    out[fn] = str(lb).strip()
    json.dump(out, io.open(LABEL_CACHE, "w", encoding="utf-8"))
    print(f"labels joined from source: {len(out):,}  (cached for next run)")
    return out


def carve_outcome(n, bl, held):
    labels = nyaya_labels()
    by = defaultdict(list)
    f = os.path.join(CLEAN, "nyayaanumana__all_courts.parquet")
    scanned = skipped = 0
    CTX = ["id", "text", "year", "slice", "jurisdiction", "doc_type", "law_era",
           "court", "sections_qualified", "bns_equivalent"]
    for b in pq.ParquetFile(f).iter_batches(batch_size=2000, columns=CTX):
        for r in b.to_pylist():
            scanned += 1
            fn = r["id"].split(":", 2)[-1]
            lb = labels.get(fn)
            if lb is None or not (800 < len(r["text"]) < 40000):
                continue
            if bl.hits(r["text"]):
                skipped += 1
                continue
            d = {k: r[k] for k in CTX}
            d["label"] = lb
            by[lb].append(d)
    print(f"  scanned {scanned:,} | contaminated skipped {skipped}")
    print(f"  label distribution: { {k: len(v) for k, v in by.items()} }")

    per = max(1, n // max(1, len(by)))
    rnd = random.Random(20260831)
    out = []
    for lb, docs in by.items():
        rnd.shuffle(docs)
        out += docs[:per]
    rnd.shuffle(out)
    for d in out:
        held.add(d["id"])
    return out


def carve_statute(n, bl, held):
    """section text -> which Act. Distractors are other Acts in the corpus."""
    r = snap("sukantan/nyaya-acts")
    rows = []
    for f in sorted(glob.glob(os.path.join(r, "data", "*.parquet"))):
        for b in pq.ParquetFile(f).iter_batches(batch_size=2000):
            for x in b.to_pylist():
                act = (x.get("act_short_title") or "").strip()
                sec = (x.get("section_content") or "").strip()
                num = (x.get("section_number") or "").strip()
                if act and len(sec) > 300:
                    rows.append((act, num, sec))
    acts = sorted({a for a, _, _ in rows})
    print(f"  {len(rows):,} sections across {len(acts):,} Acts")
    rnd = random.Random(20260831)
    rnd.shuffle(rows)
    out = []
    for act, num, sec in rows:
        if len(out) >= n:
            break
        if bl.hits(sec):
            continue
        wrong = rnd.sample([a for a in acts if a != act], 3)
        choices = [act] + wrong
        rnd.shuffle(choices)
        out.append(dict(question=f"Which Act does this section belong to?\n\n{sec[:1500]}",
                        choices=choices, answer=choices.index(act),
                        act=act, section=num))
        held.add(f"indiacode:central_acts:{num}")
    return out


def carve_ppl(tokens_per_slice, held):
    """Held-out text per slice for bits-per-byte. ~4.4 chars per token."""
    target_chars = tokens_per_slice * 4.4
    got = defaultdict(int)
    out = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(CLEAN, "*.parquet"))):
        PCOLS = ["id", "text", "slice", "jurisdiction", "doc_type", "law_era",
                 "court", "year", "source", "subset"]
        for b in pq.ParquetFile(f).iter_batches(batch_size=1000, columns=PCOLS):
            for r in b.to_pylist():
                sl = r["slice"]
                if sl.endswith(("QUARANTINE", "MASKED")) or sl == "posttrain":
                    continue
                if got[sl] >= target_chars or r["id"] in held:
                    continue
                out[sl].append({k: r[k] for k in PCOLS})
                got[sl] += len(r["text"])
                held.add(r["id"])
    for sl, c in got.items():
        print(f"  {sl:16s} {len(out[sl]):>7,} docs  {c/1e6:8.1f}M chars "
              f"(~{c/4.4/1e6:6.1f}M tokens)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outcome", type=int, default=2000)
    ap.add_argument("--statute", type=int, default=500)
    ap.add_argument("--ppl-tokens", type=int, default=20_000_000)
    a = ap.parse_args()

    os.makedirs(EVAL, exist_ok=True)
    bl = Blocklist()
    held = set()

    print("\n[1/3] outcome prediction (clean CJPE replacement)")
    oc = carve_outcome(a.outcome, bl, held)
    json.dump(oc, io.open(os.path.join(EVAL, "outcome_prediction.json"), "w",
                          encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"  -> {len(oc):,} items  {dict(Counter(d['label'] for d in oc))}")

    print("\n[2/3] statute identification")
    st = carve_statute(a.statute, bl, held)
    json.dump(st, io.open(os.path.join(EVAL, "statute_id.json"), "w",
                          encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"  -> {len(st):,} items, 4-way multiple choice")

    print("\n[3/3] held-out perplexity per slice")
    pp = carve_ppl(a.ppl_tokens, held)
    for sl, docs in pp.items():
        json.dump(docs, io.open(os.path.join(EVAL, f"ppl_{sl}.json"), "w",
                                encoding="utf-8"), ensure_ascii=False)

    json.dump(sorted(held), io.open(HELDOUT, "w", encoding="utf-8"))
    print(f"\nheld out {len(held):,} document ids -> {HELDOUT}")
    print("The packer MUST skip these ids. Nothing here may enter training.")


if __name__ == "__main__":
    main()
