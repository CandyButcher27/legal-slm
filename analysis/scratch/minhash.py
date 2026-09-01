"""Cross-shard near-duplicate rate via MinHash + LSH.

Design: take TWO complete shards per language (no document subsampling, which
would scale pair-detection by p^2 and wreck the rate). Count near-duplicate
pairs whose members sit in DIFFERENT shards. That gives a pairwise cross-shard
rate; multiply by (n_shards - 1) for the expected whole-corpus rate, assuming
duplicates scatter uniformly across shards.
"""
import re
import sys
import zlib
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

N_PERM = 64
BANDS, ROWS = 16, 4            # threshold ~ (1/16)^(1/4) ~= 0.5 Jaccard
MAX_SHINGLES = 100             # cap per doc: bounds crc32 cost
SHINGLE_W = 5                  # words per shingle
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
    hashes = [
        zlib.crc32(" ".join(words[i:i + SHINGLE_W]).encode("utf-8"))
        for i in range(0, n, stride)
    ][:MAX_SHINGLES]
    if not hashes:
        return None
    h = np.array(hashes, dtype=np.int64)
    # (N_PERM, n_shingles) -> min over shingles
    return ((A[:, None] * h[None, :] + B[:, None]) % MERSENNE).min(axis=1)


def run(lang, repo, shard_paths, n_shards_total):
    print(f"\n=== {lang}: {len(shard_paths)} shards of {n_shards_total} total ===")
    sigs, owner = [], []
    for si, rel in enumerate(shard_paths):
        path = hf_hub_download(repo, rel, repo_type="dataset")
        texts = pq.read_table(path, columns=["text"]).column("text").to_pylist()
        kept = 0
        for t in texts:
            if not t or len(t.strip()) < 50:
                continue
            s = signature(t)
            if s is None:
                continue
            sigs.append(s)
            owner.append(si)
            kept += 1
        print(f"  shard {si} ({rel.split('/')[-1]}): {len(texts):,} rows -> {kept:,} sketched")
        sys.stdout.flush()

    sigs = np.array(sigs, dtype=np.int64)
    owner = np.array(owner)
    total = len(sigs)
    print(f"  total sketched: {total:,}")

    # LSH banding
    pairs = set()
    for band in range(BANDS):
        buckets = defaultdict(list)
        chunk = sigs[:, band * ROWS:(band + 1) * ROWS]
        for i, key in enumerate(map(tuple, chunk)):
            buckets[key].append(i)
        for members in buckets.values():
            if len(members) < 2 or len(members) > 200:
                continue
            for x in range(len(members)):
                for y in range(x + 1, len(members)):
                    pairs.add((members[x], members[y]))

    # verify candidates by estimated Jaccard on the full signature
    cross = within = 0
    for i, j in pairs:
        if (sigs[i] == sigs[j]).mean() < 0.8:
            continue
        if owner[i] == owner[j]:
            within += 1
        else:
            cross += 1

    per_shard = total / len(shard_paths)
    cross_rate = 100.0 * cross / total
    within_rate = 100.0 * within / total
    print(f"  near-dup pairs: within-shard {within:,} ({within_rate:.3f}%) | "
          f"cross-shard {cross:,} ({cross_rate:.3f}%)")
    print(f"  pairwise cross-shard rate between 2 shards: {cross_rate:.3f}%")
    print(f"  EXTRAPOLATED to {n_shards_total} shards: "
          f"{cross_rate * (n_shards_total - 1):.2f}% cross-shard near-dups")
    return cross_rate


run("hin", "ai4bharat/sangraha",
    ["verified/hin/data-31.parquet", "verified/hin/data-32.parquet"], 100)
run("eng", "ai4bharat/sangraha",
    ["verified/eng/data-25.parquet", "verified/eng/data-26.parquet"], 50)
