"""Do NyayaRAG and InLegalLlama-CPT duplicate NyayaAnumana?

Reference set = NyayaAnumana SC slice (full) + a sample of the all-courts CSV.
Candidates    = samples from NyayaRAG base and InLegalLlama CPT train.
Reports, per candidate source, the share of docs with a >=0.8 Jaccard twin in
the reference. A partial reference can only UNDERSTATE overlap, never inflate it.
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
from huggingface_hub import HfApi, get_token

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")
csv.field_size_limit(20_000_000)
TOKEN = get_token()
api = HfApi()

N_PERM, BANDS, ROWS = 64, 16, 4
MAX_SHINGLES, SHINGLE_W = 80, 5
MERSENNE = (1 << 61) - 1
rng = np.random.default_rng(7)
A = rng.integers(1, MERSENNE, N_PERM, dtype=np.int64)
B = rng.integers(0, MERSENNE, N_PERM, dtype=np.int64)


def signature(text):
    w = re.sub(r"\s+", " ", text.strip().lower()).split()
    if len(w) < 60:
        return None
    n = len(w) - SHINGLE_W + 1
    stride = max(1, n // MAX_SHINGLES)
    hs = [zlib.crc32(" ".join(w[i:i + SHINGLE_W]).encode("utf-8"))
          for i in range(0, n, stride)][:MAX_SHINGLES]
    h = np.array(hs, dtype=np.int64)
    return ((A[:, None] * h[None, :] + B[:, None]) % MERSENNE).min(axis=1)


def fetch(rid, member, start, end):
    url = (f"https://huggingface.co/datasets/{rid}/resolve/main/"
           + urllib.parse.quote(member))
    req = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {TOKEN}", "Range": f"bytes={start}-{end}"})
    return urllib.request.urlopen(req, timeout=900).read()


def cdir(rid, zipname, zipsize):
    tail = fetch(rid, zipname, max(0, zipsize - 200_000), zipsize - 1)
    i = tail.rfind(b"PK\x05\x06")
    cd_size, cd_off = struct.unpack("<II", tail[i + 12:i + 20])
    k = tail.rfind(b"PK\x06\x06")
    if k >= 0:
        cd_size, cd_off = struct.unpack("<QQ", tail[k + 40:k + 56])
    cd = fetch(rid, zipname, cd_off, cd_off + cd_size - 1)
    out, p = [], 0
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
                    if unco == 0xFFFFFFFF: unco = vals[vi]; vi += 1
                    if comp == 0xFFFFFFFF: comp = vals[vi]; vi += 1
                    if lho == 0xFFFFFFFF: lho = vals[vi]
                    break
                q += 4 + hsz
        if not name.endswith("/"):
            out.append((name, comp, unco, lho))
        p += 46 + nlen + elen + clen
    return out


def member_bytes(rid, zipname, zipsize, match, cap=None):
    for name, comp, unco, lho in cdir(rid, zipname, zipsize):
        if match not in name:
            continue
        head = fetch(rid, zipname, lho, lho + 512)
        nl, el = struct.unpack("<HH", head[26:30])
        off = lho + 30 + nl + el
        want = comp - 1 if cap is None else min(comp - 1, cap)
        raw = fetch(rid, zipname, off, off + want)
        d = zlib.decompressobj(-zlib.MAX_WBITS)
        try:
            return name, d.decompress(raw)
        except Exception:
            return name, raw
    return None, None


def texts_any(blob, cap=None):
    """CSV or JSON/JSONL -> list of long text strings."""
    import json
    txt = blob.decode("utf-8", "replace")
    head = txt.lstrip()[:1]
    out = []
    if head in "[{":
        recs = []
        try:
            obj = json.loads(txt)
            recs = obj if isinstance(obj, list) else [obj]
        except Exception:
            for line in txt.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    recs.append(json.loads(line))
                except Exception:
                    pass
        for r in recs:
            if isinstance(r, dict):
                t = max((v for v in r.values() if isinstance(v, str)), key=len, default="")
            else:
                t = r if isinstance(r, str) else ""
            if len(t) > 400:
                out.append(t)
            if cap and len(out) >= cap:
                break
        return out
    return texts_from_csv(blob, cap)


def texts_from_csv(blob, cap=None):
    out = []
    try:
        rdr = csv.DictReader(io.StringIO(blob.decode("utf-8", "replace")))
        for r in rdr:
            t = max((v for v in r.values() if isinstance(v, str)), key=len, default="")
            if len(t) > 400:
                out.append(t)
            if cap and len(out) >= cap:
                break
    except Exception as e:
        print("    csv parse stopped:", type(e).__name__)
    return out


NY = "L-NLProc/NyayaAnumana-Classification-Data"
zi = {f.rfilename: f.size for f in api.dataset_info(NY, files_metadata=True).siblings}

print("building reference set from NyayaAnumana ...")
ref = []
_, b = member_bytes(NY, "train/binary_multi_train.zip",
                    zi["train/binary_multi_train.zip"], "CJPE_ext_SCI_multi_wo_RoD.csv")
if b:
    t = texts_from_csv(b); ref += t
    print(f"  SC slice (full)       : {len(t):,}")
    del b
_, b = member_bytes(NY, "train/binary_multi_train.zip",
                    zi["train/binary_multi_train.zip"],
                    "CJPE_ext_SCI_HCs_Tribunals_daily_orders_multi.csv", cap=400_000_000)
if b:
    t = texts_from_csv(b, cap=25000); ref += t
    print(f"  all-courts (sample)   : {len(t):,}")
    del b
print(f"  reference total       : {len(ref):,}")

cands = {}
print("\nloading candidates ...")
RAG = "L-NLProc/NyayaRAG"
zr = {f.rfilename: f.size for f in api.dataset_info(RAG, files_metadata=True).siblings}
name, b = member_bytes(RAG, "1.Base Dataset.zip", zr["1.Base Dataset.zip"], "", cap=250_000_000)
print(f"  NyayaRAG member: {name}")
if b:
    cands["NyayaRAG"] = texts_any(b, cap=6000) or []
    del b

LLA = "L-NLProc/InLegalLlama-training-data"
try:
    zl = {f.rfilename: f.size for f in api.dataset_info(LLA, files_metadata=True).siblings}
    name, b = member_bytes(LLA, "For CPT/Train_data.zip", zl["For CPT/Train_data.zip"], "", cap=250_000_000)
    print(f"  InLegalLlama member: {name}")
    if b:
        cands["InLegalLlama-CPT"] = texts_any(b, cap=6000) or []
        del b
except Exception as e:
    print(f"  InLegalLlama SKIPPED: {type(e).__name__} {str(e)[:60]} (terms not accepted)")

for k, v in cands.items():
    print(f"  {k:20s} {len(v):,} docs")

print("\nsketching ...")
sigs, lab = [], []
for t in ref:
    s = signature(t)
    if s is not None:
        sigs.append(s); lab.append("REF")
for k, v in cands.items():
    kept = 0
    for t in v:
        s = signature(t)
        if s is not None:
            sigs.append(s); lab.append(k); kept += 1
    print(f"  {k}: {kept:,} sketched")
sigs = np.array(sigs, dtype=np.int64)
print(f"  total {len(sigs):,}")

buckets_hit = defaultdict(set)
for band in range(BANDS):
    b_ = defaultdict(list)
    for i, key in enumerate(map(tuple, sigs[:, band * ROWS:(band + 1) * ROWS])):
        b_[key].append(i)
    for mem in b_.values():
        if len(mem) < 2 or len(mem) > 400:
            continue
        refs = [i for i in mem if lab[i] == "REF"]
        if not refs:
            continue
        for i in mem:
            if lab[i] == "REF":
                continue
            for r in refs:
                if (sigs[i] == sigs[r]).mean() >= 0.8:
                    buckets_hit[lab[i]].add(i)
                    break

print("\n=== overlap with NyayaAnumana ===")
for k in cands:
    tot = sum(1 for x in lab if x == k)
    hit = len(buckets_hit.get(k, ()))
    print(f"  {k:20s} {hit:>6,} / {tot:>6,} docs have a NyayaAnumana twin  ({100*hit/max(1,tot):5.1f}%)")
