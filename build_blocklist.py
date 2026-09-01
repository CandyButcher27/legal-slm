#!/usr/bin/env python3
"""
build_blocklist.py — one global evaluation blocklist, applied to every source.

Why this exists: IL-TUR's CJPE test split was measured 100% inside ILDC's train
split, under different identifiers. Holding out each dataset's own test split
therefore does NOT protect the benchmark. Anything matching an eval document
must be dropped from EVERY pretraining source.

Two fingerprints per document, because one is not enough:

  text  - MinHash over 5-word shingles. Catches same-lineage copies.
  nums  - the set of 4-6 digit numbers (case numbers, years, section refs).
          Immune to the con/cou/com -> "company" corruption that mangles
          IL-TUR cjpe text, so it can match a corrupted document against its
          clean twin in another corpus, where text shingles score ~0.

    python build_blocklist.py --build      # fingerprint the eval sets
    python build_blocklist.py --scan       # check every pretraining source
    python build_blocklist.py --scan --limit 20000   # quick pass
"""
from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import os
import re
import sys
import zipfile
import zlib
from collections import Counter, defaultdict

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
csv.field_size_limit(20_000_000)

HUB = r"D:\SLM++\hf_cache\hub"
OUT = r"D:\SLM++\blocklist.json"

N_PERM, BANDS, ROWS = 64, 16, 4
MERSENNE = (1 << 61) - 1
_rng = np.random.default_rng(1234)          # fixed: fingerprints must be stable
A = _rng.integers(1, MERSENNE, N_PERM, dtype=np.int64)
B = _rng.integers(0, MERSENNE, N_PERM, dtype=np.int64)

NUM = re.compile(r"\b\d{4,6}\b")
JACCARD_TEXT = 0.80
JACCARD_NUMS = 0.55                          # numbers alone are a weaker signal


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


def nums(text):
    return set(NUM.findall(str(text)))


# ------------------------------------------------------------------ sources
def iter_parquet(root, pattern, field, limit=None):
    import pyarrow.parquet as pq
    n = 0
    for f in sorted(glob.glob(os.path.join(root, pattern))):
        for b in pq.ParquetFile(f).iter_batches(batch_size=1000):
            for row in b.to_pylist():
                t = row.get(field) or ""
                if isinstance(t, str) and len(t) > 500:
                    yield t
                    n += 1
                    if limit and n >= limit:
                        return


def iter_zip_csv(zip_path, member_match, field, limit=None):
    with zipfile.ZipFile(zip_path) as z:
        m = [i for i in z.infolist() if member_match in i.filename]
        if not m:
            return
        with z.open(m[0]) as raw:
            rd = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8",
                                                 errors="replace"))
            n = 0
            for row in rd:
                t = row.get(field) or ""
                if len(t) > 500:
                    yield t
                    n += 1
                    if limit and n >= limit:
                        return


def eval_documents():
    """The documents that must never appear in pretraining."""
    r = snap("Exploration-Lab/IL-TUR")
    if not r:
        return
    for split in ("test-*.parquet", "expert-*.parquet"):
        yield from iter_parquet(r, os.path.join("cjpe", split), "text")
    yield from iter_parquet(r, os.path.join("lsi", "test-*.parquet"), "text")
    yield from iter_parquet(r, os.path.join("summ", "test-*.parquet"), "document")


def pretraining_sources(limit):
    r = snap("L-NLProc/NyayaAnumana-Classification-Data")
    if r:
        yield ("NyayaAnumana",
               iter_zip_csv(os.path.join(r, "train", "binary_multi_train.zip"),
                            "daily_orders_multi.csv", "text", limit))
    r = snap("L-NLProc/InLegalLlama-training-data")
    if r:
        yield ("InLegalLlama-CPT", _zip_any(os.path.join(r, "For CPT", "Train_data.zip"), limit))
    r = snap("opennyaiorg/InJudgements_dataset")
    if r:
        yield ("InJudgements", iter_parquet(r, os.path.join("data", "*.parquet"),
                                            "Text", limit))
    r = snap("Immanuel30303/Indian-High-Court-Judgments-all")
    if r:
        yield ("HighCourt", iter_parquet(r, os.path.join("data", "*.parquet"),
                                         "output", limit))
    r = snap("Exploration-Lab/IL-TUR")
    if r:
        yield ("IL-TUR/cjpe-train",
               iter_parquet(r, os.path.join("cjpe", "multi_train-*.parquet"),
                            "text", limit))


def _zip_any(zip_path, limit=None):
    with zipfile.ZipFile(zip_path) as z:
        m = sorted([i for i in z.infolist() if not i.is_dir()],
                   key=lambda i: -i.file_size)[0]
        with z.open(m) as raw:
            rd = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8",
                                                 errors="replace"))
            n = 0
            for row in rd:
                t = max((v for v in row.values() if isinstance(v, str)),
                        key=len, default="")
                if len(t) > 500:
                    yield t
                    n += 1
                    if limit and n >= limit:
                        return


# ------------------------------------------------------------------ build
def build():
    sigs, numsets = [], []
    for t in eval_documents():
        s = sig(t)
        if s is not None:
            sigs.append(s)
            numsets.append(nums(t))
    S = np.array(sigs, dtype=np.int64)
    print(f"eval documents fingerprinted: {len(S)}")
    print(f"  median distinct numbers/doc: "
          f"{sorted(len(x) for x in numsets)[len(numsets)//2]}")
    np.save(r"D:\SLM++\blocklist_sigs.npy", S)
    with io.open(r"D:\SLM++\blocklist_nums.json", "w", encoding="utf-8") as fh:
        json.dump([sorted(x) for x in numsets], fh)
    print("saved blocklist_sigs.npy + blocklist_nums.json")
    return S, numsets


def load():
    S = np.load(r"D:\SLM++\blocklist_sigs.npy")
    numsets = [set(x) for x in
               json.load(io.open(r"D:\SLM++\blocklist_nums.json", encoding="utf-8"))]
    return S, numsets


def scan(limit):
    S, numsets = load()
    print(f"blocklist: {len(S)} eval documents\n")

    bands = defaultdict(list)
    for i in range(len(S)):
        for b in range(BANDS):
            bands[(b, tuple(S[i, b*ROWS:(b+1)*ROWS]))].append(i)
    ninv = defaultdict(list)
    for i, ns in enumerate(numsets):
        for n in ns:
            ninv[n].append(i)

    report = {}
    for name, stream in pretraining_sources(limit):
        seen = hit_text = hit_nums = 0
        for t in stream:
            seen += 1
            s = sig(t)
            if s is None:
                continue
            cand = set()
            for b in range(BANDS):
                cand.update(bands.get((b, tuple(s[b*ROWS:(b+1)*ROWS])), ()))
            if any((S[c] == s).mean() >= JACCARD_TEXT for c in cand):
                hit_text += 1
                continue
            ns = nums(t)
            if len(ns) >= 8:
                cnt = Counter()
                for n in ns:
                    if len(ninv.get(n, ())) < 300:
                        for i in ninv[n]:
                            cnt[i] += 1
                if cnt:
                    i, sh = cnt.most_common(1)[0]
                    if sh / max(1, len(ns | numsets[i])) >= JACCARD_NUMS:
                        hit_nums += 1
        report[name] = dict(scanned=seen, text_match=hit_text, num_match=hit_nums)
        tot = hit_text + hit_nums
        print(f"  {name:22s} scanned {seen:>8,} | text {hit_text:>6,} | "
              f"nums {hit_nums:>6,} | contaminated {tot:>6,} "
              f"({100*tot/max(1,seen):5.2f}%)")

    with io.open(OUT, "w", encoding="utf-8") as fh:
        json.dump(dict(eval_docs=len(S), thresholds=dict(text=JACCARD_TEXT,
                  nums=JACCARD_NUMS), sources=report), fh, indent=1)
    print(f"\nreport -> {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    if a.build or not os.path.exists(r"D:\SLM++\blocklist_sigs.npy"):
        build()
    if a.scan:
        scan(a.limit)
