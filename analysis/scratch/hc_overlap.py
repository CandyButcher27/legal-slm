"""Does the 3.10B High Court set overlap NyayaAnumana / InLegalLlama-CPT?

HC rows are short (~556 tok) while the reference corpora hold full judgments
(~2,500 tok), so Jaccard alone would miss a genuine subset relationship.
Reports BOTH: Jaccard >= 0.8 (near-identical) and containment >= 0.7 (the HC
row is a fragment of a reference judgment).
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
rng = np.random.default_rng(11)
A = rng.integers(1, MERSENNE, N_PERM, dtype=np.int64)
B = rng.integers(0, MERSENNE, N_PERM, dtype=np.int64)


def shingles(text):
    w = re.sub(r"\s+", " ", text.strip().lower()).split()
    if len(w) < 40:
        return None
    n = len(w) - SHINGLE_W + 1
    stride = max(1, n // MAX_SHINGLES)
    return [zlib.crc32(" ".join(w[i:i + SHINGLE_W]).encode("utf-8"))
            for i in range(0, n, stride)][:MAX_SHINGLES]


def sig(hs):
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
                    if unco == 0xFFFFFFFF:
                        unco = vals[vi]; vi += 1
                    if comp == 0xFFFFFFFF:
                        comp = vals[vi]; vi += 1
                    if lho == 0xFFFFFFFF:
                        lho = vals[vi]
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
        try:
            return name, zlib.decompressobj(-zlib.MAX_WBITS).decompress(raw)
        except Exception:
            return name, raw
    return None, None


def csv_texts(blob, cap):
    out = []
    for r in csv.DictReader(io.StringIO(blob.decode("utf-8", "replace"))):
        t = max((v for v in r.values() if isinstance(v, str)), key=len, default="")
        if len(t) > 300:
            out.append(t)
        if len(out) >= cap:
            break
    return out


ref_sh, ref_lab = [], []

print("reference: InLegalLlama-CPT (holds 100k HC documents) ...")
LLA = "L-NLProc/InLegalLlama-training-data"
zl = {f.rfilename: f.size for f in api.dataset_info(LLA, files_metadata=True).siblings}
_, b = member_bytes(LLA, "For CPT/Train_data.zip", zl["For CPT/Train_data.zip"],
                    "", cap=420_000_000)
if b:
    t = csv_texts(b, 60000)
    print(f"  {len(t):,} docs")
    for x in t:
        h = shingles(x)
        if h:
            ref_sh.append(h); ref_lab.append("InLegalLlama-CPT")
    del b, t

print("reference: NyayaAnumana all-courts ...")
NY = "L-NLProc/NyayaAnumana-Classification-Data"
zi = {f.rfilename: f.size for f in api.dataset_info(NY, files_metadata=True).siblings}
_, b = member_bytes(NY, "train/binary_multi_train.zip", zi["train/binary_multi_train.zip"],
                    "CJPE_ext_SCI_HCs_Tribunals_daily_orders_multi.csv", cap=420_000_000)
if b:
    t = csv_texts(b, 30000)
    print(f"  {len(t):,} docs")
    for x in t:
        h = shingles(x)
        if h:
            ref_sh.append(h); ref_lab.append("NyayaAnumana")
    del b, t

print("candidate: High Court set ...")
from datasets import load_dataset
ds = load_dataset("Immanuel30303/Indian-High-Court-Judgments-all", split="train",
                  streaming=True)
hc_sh = []
for r in ds:
    t = max((v for v in r.values() if isinstance(v, str)), key=len, default="")
    if len(t) < 300:
        continue
    h = shingles(t)
    if h:
        hc_sh.append(h)
    if len(hc_sh) >= 15000:
        break
print(f"  {len(hc_sh):,} docs sketched")

allsh = ref_sh + hc_sh
sigs = np.array([sig(h) for h in allsh], dtype=np.int64)
nref = len(ref_sh)
print(f"\ntotal sketched: {len(sigs):,}  (reference {nref:,} / HC {len(hc_sh):,})")

refsets = [set(h) for h in ref_sh]
jac_hit, cont_hit = set(), set()
for band in range(BANDS):
    bk = defaultdict(list)
    for i, key in enumerate(map(tuple, sigs[:, band * ROWS:(band + 1) * ROWS])):
        bk[key].append(i)
    for mem in bk.values():
        if len(mem) < 2 or len(mem) > 400:
            continue
        refs = [i for i in mem if i < nref]
        cands = [i for i in mem if i >= nref]
        if not refs or not cands:
            continue
        for c in cands:
            cs = set(allsh[c])
            for r in refs:
                if (sigs[c] == sigs[r]).mean() >= 0.8:
                    jac_hit.add(c)
                inter = len(cs & refsets[r])
                if inter / max(1, len(cs)) >= 0.7:
                    cont_hit.add(c)

n = len(hc_sh)
print("\n=== High Court set vs NyayaAnumana + InLegalLlama-CPT ===")
print(f"  near-identical (Jaccard >= 0.8) : {len(jac_hit):>6,} / {n:,}  "
      f"({100*len(jac_hit)/n:.2f}%)")
print(f"  fragment of a ref judgment (containment >= 0.7): {len(cont_hit):>6,} / {n:,}  "
      f"({100*len(cont_hit)/n:.2f}%)")
print(f"  either                          : {len(jac_hit | cont_hit):>6,} / {n:,}  "
      f"({100*len(jac_hit | cont_hit)/n:.2f}%)")
