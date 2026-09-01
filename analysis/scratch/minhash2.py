"""Cross-shard dedup rate, measured as a GROWTH CURVE over shard count.

Fixes the previous run's invalid extrapolation. Two changes:

1. Count removable DOCUMENTS (connected components of the near-dup graph:
   keep one representative per cluster), not pairs. Pair counts grow
   quadratically inside a cluster and cannot be scaled linearly.
2. Do not extrapolate from k=2. Measure the rate at k = 2, 4, 8, 12 shards and
   report how it actually grows, so the trend toward the full corpus is
   empirical rather than assumed.
"""
import re
import sys
import zlib
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

N_PERM, BANDS, ROWS = 64, 16, 4
MAX_SHINGLES, SHINGLE_W = 100, 5
MERSENNE = (1 << 61) - 1
rng = np.random.default_rng(42)
A = rng.integers(1, MERSENNE, N_PERM, dtype=np.int64)
B = rng.integers(0, MERSENNE, N_PERM, dtype=np.int64)


def signature(text):
    words = re.sub(r"\s+", " ", text.strip().lower()).split()
    if len(words) < SHINGLE_W + 1:
        return None
    n = len(words) - SHINGLE_W + 1
    stride = max(1, n // MAX_SHINGLES)
    hashes = [zlib.crc32(" ".join(words[i:i + SHINGLE_W]).encode("utf-8"))
              for i in range(0, n, stride)][:MAX_SHINGLES]
    if not hashes:
        return None
    h = np.array(hashes, dtype=np.int64)
    return ((A[:, None] * h[None, :] + B[:, None]) % MERSENNE).min(axis=1)


class Union:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def dedup_rate(sigs, tokens):
    """Fraction of docs (and of tokens) removed by keeping one per cluster."""
    n = len(sigs)
    uf = Union(n)
    for band in range(BANDS):
        buckets = defaultdict(list)
        for i, key in enumerate(map(tuple, sigs[:, band * ROWS:(band + 1) * ROWS])):
            buckets[key].append(i)
        for members in buckets.values():
            if len(members) < 2 or len(members) > 500:
                continue
            base = members[0]
            for other in members[1:]:
                if (sigs[base] == sigs[other]).mean() >= 0.8:
                    uf.union(base, other)
    roots = defaultdict(list)
    for i in range(n):
        roots[uf.find(i)].append(i)
    removed_docs = n - len(roots)
    removed_tokens = sum(sum(tokens[i] for i in grp[1:]) for grp in roots.values()
                         if len(grp) > 1)
    return removed_docs / n, removed_tokens / max(1, sum(tokens)), len(roots)


def run(lang, repo, rels, n_total, checkpoints):
    print(f"\n=== {lang}: loading {len(rels)} of {n_total} shards ===")
    sigs, toks = [], []
    marks = {}
    for si, rel in enumerate(rels):
        path = hf_hub_download(repo, rel, repo_type="dataset")
        texts = pq.read_table(path, columns=["text"]).column("text").to_pylist()
        for t in texts:
            if not t or len(t.strip()) < 50:
                continue
            s = signature(t)
            if s is None:
                continue
            sigs.append(s)
            toks.append(len(t) // 4)          # cheap proportional token proxy
        marks[si + 1] = len(sigs)
        print(f"  +shard {si}: cumulative {len(sigs):,} docs")
        sys.stdout.flush()

    sigs = np.array(sigs, dtype=np.int64)
    print(f"\n  {'shards':>7s}{'docs':>12s}{'dup docs%':>11s}{'dup tokens%':>13s}")
    for k in checkpoints:
        if k not in marks:
            continue
        cut = marks[k]
        d, t, _ = dedup_rate(sigs[:cut], toks[:cut])
        print(f"  {k:>7d}{cut:>12,}{100*d:>10.2f}%{100*t:>12.2f}%")
        sys.stdout.flush()


run("hin", "ai4bharat/sangraha",
    [f"verified/hin/data-{i}.parquet" for i in (31, 32, 33, 34, 60, 61, 62, 63)],
    100, [1, 2, 4, 8])
