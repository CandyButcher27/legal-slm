"""Cross-DATASET near-duplicate overlap among the Indian legal corpora.

Tests the claim that NyayaAnumana / ILDC / IL-TUR overlap rather than add.
Counts removable DOCUMENTS via Union-Find (not pairs), and reports which
source pairs the clusters span.
"""
import csv
import io
import re
import struct
import sys
import urllib.parse
import urllib.request
import warnings
import zlib
from collections import defaultdict

import numpy as np
import transformers
from huggingface_hub import get_token

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
transformers.logging.set_verbosity_error()
warnings.filterwarnings("ignore")
csv.field_size_limit(10_000_000)
TOKEN = get_token()

N_PERM, BANDS, ROWS = 64, 16, 4
MAX_SHINGLES, SHINGLE_W = 80, 5
MERSENNE = (1 << 61) - 1
rng = np.random.default_rng(7)
A = rng.integers(1, MERSENNE, N_PERM, dtype=np.int64)
B = rng.integers(0, MERSENNE, N_PERM, dtype=np.int64)


def signature(text):
    words = re.sub(r"\s+", " ", text.strip().lower()).split()
    if len(words) < 60:
        return None
    n = len(words) - SHINGLE_W + 1
    stride = max(1, n // MAX_SHINGLES)
    hs = [zlib.crc32(" ".join(words[i:i + SHINGLE_W]).encode("utf-8"))
          for i in range(0, n, stride)][:MAX_SHINGLES]
    h = np.array(hs, dtype=np.int64)
    return ((A[:, None] * h[None, :] + B[:, None]) % MERSENNE).min(axis=1).astype(np.int64)


def fetch(rid, member, start, end):
    url = (f"https://huggingface.co/datasets/{rid}/resolve/main/"
           + urllib.parse.quote(member))
    req = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {TOKEN}", "Range": f"bytes={start}-{end}"})
    return urllib.request.urlopen(req, timeout=600).read()


def zip_member(rid, zipname, zipsize, want_name):
    """Download and inflate one named member of a repo zip."""
    tail = fetch(rid, zipname, max(0, zipsize - 200_000), zipsize - 1)
    i = tail.rfind(b"PK\x05\x06")
    cd_size, cd_off = struct.unpack("<II", tail[i + 12:i + 20])
    k = tail.rfind(b"PK\x06\x06")
    if k >= 0:
        cd_size, cd_off = struct.unpack("<QQ", tail[k + 40:k + 56])
    cd = fetch(rid, zipname, cd_off, cd_off + cd_size - 1)
    p = 0
    while p + 46 <= len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        comp, unco = struct.unpack("<II", cd[p + 20:p + 28])
        nlen, elen, clen = struct.unpack("<HHH", cd[p + 28:p + 34])
        lho = struct.unpack("<I", cd[p + 42:p + 46])[0]
        name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
        extra = cd[p + 46 + nlen:p + 46 + nlen + elen]
        if 0xFFFFFFFF in (comp, unco, lho):
            q = 0
            while q + 4 <= len(extra):
                hid, hsz = struct.unpack("<HH", extra[q:q + 4])
                if hid == 0x0001:
                    vals = struct.unpack("<" + "Q" * (hsz // 8), extra[q + 4:q + 4 + hsz])
                    vi = 0
                    if unco == 0xFFFFFFFF:
                        unco = vals[vi]; vi += 1
                    if comp == 0xFFFFFFFF:
                        comp = vals[vi]; vi += 1
                    if lho == 0xFFFFFFFF:
                        lho = vals[vi]
                    break
                q += 4 + hsz
        if want_name in name:
            head = fetch(rid, zipname, lho, lho + 512)
            nl, el = struct.unpack("<HH", head[26:30])
            off = lho + 30 + nl + el
            raw = fetch(rid, zipname, off, off + comp - 1)
            return zlib.decompressobj(-zlib.MAX_WBITS).decompress(raw)
        p += 46 + nlen + elen + clen
    return None


sigs, src = [], []


def add(label, texts):
    kept = 0
    for t in texts:
        if not isinstance(t, str) or len(t) < 400:
            continue
        s = signature(t)
        if s is None:
            continue
        sigs.append(s)
        src.append(label)
        kept += 1
    print(f"  {label:22s} sketched {kept:,}")
    sys.stdout.flush()


print("loading sources ...")

# 1. NyayaAnumana - Supreme Court only slice (565 MB uncompressed)
RID = "L-NLProc/NyayaAnumana-Classification-Data"
from huggingface_hub import HfApi
zi = next(f for f in HfApi().dataset_info(RID, files_metadata=True).siblings
          if f.rfilename == "train/binary_multi_train.zip")
blob = zip_member(RID, zi.rfilename, zi.size, "CJPE_ext_SCI_multi_wo_RoD.csv")
if blob:
    rdr = csv.DictReader(io.StringIO(blob.decode("utf-8", "replace")))
    add("NyayaAnumana-SCI", (r.get("text", "") for r in rdr))
    del blob

from datasets import load_dataset

# 2. IL-TUR cjpe
for split in ("single_train", "multi_train", "test"):
    try:
        ds = load_dataset("Exploration-Lab/IL-TUR", "cjpe", split=split)
        add(f"IL-TUR/{split}", ds["text"])
    except Exception as e:
        print(f"  IL-TUR/{split} FAIL {type(e).__name__}: {str(e)[:70]}")

# 3. ILDC
try:
    ds = load_dataset("jayadityagandham9/ILDC_35k_COMPLETE", split="train")
    col = max(ds.column_names, key=lambda c: len(str(ds[0][c])))
    add("ILDC-35k", ds[col])
except Exception as e:
    print(f"  ILDC FAIL {type(e).__name__}: {str(e)[:70]}")

# 4. InJudgements
try:
    ds = load_dataset("opennyaiorg/InJudgements_dataset", split="train")
    col = max(ds.column_names, key=lambda c: len(str(ds[0][c])))
    add("InJudgements", ds[col])
except Exception as e:
    print(f"  InJudgements FAIL {type(e).__name__}: {str(e)[:70]}")

sigs = np.array(sigs, dtype=np.int64)
n = len(sigs)
print(f"\ntotal sketched: {n:,}")

parent = list(range(n))


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


for band in range(BANDS):
    buckets = defaultdict(list)
    for i, key in enumerate(map(tuple, sigs[:, band * ROWS:(band + 1) * ROWS])):
        buckets[key].append(i)
    for mem in buckets.values():
        if len(mem) < 2 or len(mem) > 400:
            continue
        base = mem[0]
        for o in mem[1:]:
            if (sigs[base] == sigs[o]).mean() >= 0.8:
                ra, rb = find(base), find(o)
                if ra != rb:
                    parent[rb] = ra

clusters = defaultdict(list)
for i in range(n):
    clusters[find(i)].append(i)

pair_counts = defaultdict(int)
multi = 0
for grp in clusters.values():
    if len(grp) < 2:
        continue
    labels = sorted({src[i] for i in grp})
    if len(labels) > 1:
        multi += 1
        pair_counts[" + ".join(labels)] += 1

print(f"clusters with >1 doc: {sum(1 for g in clusters.values() if len(g) > 1):,}")
print(f"  of which span MULTIPLE sources: {multi:,}")
print(f"\ndocs removable by dedupe: {n - len(clusters):,} ({100*(n-len(clusters))/n:.2f}%)")

print("\ncross-source cluster breakdown:")
for k, v in sorted(pair_counts.items(), key=lambda kv: -kv[1])[:15]:
    print(f"  {k:55s} {v:,}")

print("\nper-source: docs that also appear in ANOTHER source")
bysrc = defaultdict(lambda: [0, 0])
for grp in clusters.values():
    labels = {src[i] for i in grp}
    for i in grp:
        bysrc[src[i]][1] += 1
        if len(labels) > 1:
            bysrc[src[i]][0] += 1
for k, (dup, tot) in sorted(bysrc.items()):
    print(f"  {k:22s} {dup:>8,} / {tot:>8,}  ({100*dup/tot:5.1f}%)")
