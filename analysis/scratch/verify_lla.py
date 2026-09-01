"""Full-shingle + id check: is InLegalLlama-CPT really disjoint from NyayaAnumana?"""
import csv
import io
import re
import sys
import warnings
import zlib

import numpy as np

sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")
csv.field_size_limit(20_000_000)

import importlib.util
spec = importlib.util.spec_from_file_location("d", "dedup_lla.py")
# pull only the helpers, without running the module body
src = open("dedup_lla.py", encoding="utf-8").read().split('NY = "L-NLProc')[0]
ns = {}
exec(compile(src, "helpers", "exec"), ns)
member_bytes, api = ns["member_bytes"], ns["api"]

NY = "L-NLProc/NyayaAnumana-Classification-Data"
LLA = "L-NLProc/InLegalLlama-training-data"
zi = {f.rfilename: f.size for f in api.dataset_info(NY, files_metadata=True).siblings}
zl = {f.rfilename: f.size for f in api.dataset_info(LLA, files_metadata=True).siblings}


def rows_of(blob, cap):
    out = []
    for r in csv.DictReader(io.StringIO(blob.decode("utf-8", "replace"))):
        out.append(r)
        if len(out) >= cap:
            break
    return out


_, b = member_bytes(NY, "train/binary_multi_train.zip",
                    zi["train/binary_multi_train.zip"], "CJPE_ext_SCI_multi_wo_RoD.csv")
ny = rows_of(b, 4000)
del b
print("NyayaAnumana cols:", list(ny[0].keys()))
print("  id sample:", [r.get("filename", "")[:34] for r in ny[:4]])

_, b = member_bytes(LLA, "For CPT/Train_data.zip", zl["For CPT/Train_data.zip"],
                    "", cap=120_000_000)
lla = rows_of(b, 4000)
del b
print("InLegalLlama cols:", list(lla[0].keys()))
print("  id sample:", [str(list(r.values())[0])[:34] for r in lla[:4]])


def longest(r):
    return max((v for v in r.values() if isinstance(v, str)), key=len, default="")


nyt = [longest(r) for r in ny if len(longest(r)) > 400]
llt = [longest(r) for r in lla if len(longest(r)) > 400]
print(f"\nusable docs: Nyaya {len(nyt):,} | InLegalLlama {len(llt):,}")
print(f"mean chars : Nyaya {int(np.mean([len(t) for t in nyt]))} | "
      f"InLegalLlama {int(np.mean([len(t) for t in llt]))}")


def full_sh(t, cap=20000):
    w = re.sub(r"\s+", " ", t.strip().lower()).split()
    return {zlib.crc32(" ".join(w[i:i + 5]).encode("utf-8"))
            for i in range(min(len(w) - 4, cap))}


NYS = [full_sh(t) for t in nyt[:1200]]
LLS = [full_sh(t) for t in llt[:150]]
jac, cont = [], []
for a in LLS:
    best = bestc = 0.0
    for c in NYS:
        inter = len(a & c)
        if not inter:
            continue
        j = inter / len(a | c)
        if j > best:
            best = j
        cc = inter / len(a)
        if cc > bestc:
            bestc = cc
    jac.append(best)
    cont.append(bestc)
jac, cont = np.array(jac), np.array(cont)
print(f"\nFULL-shingle Jaccard  (150 InLegalLlama vs 1200 Nyaya):")
print(f"  median {np.median(jac):.3f} | max {jac.max():.3f} | "
      f">=0.5 {(jac >= 0.5).mean() * 100:.1f}% | >=0.2 {(jac >= 0.2).mean() * 100:.1f}%")
print(f"CONTAINMENT (InLegalLlama shingles inside a Nyaya doc):")
print(f"  median {np.median(cont):.3f} | max {cont.max():.3f} | "
      f">=0.8 {(cont >= 0.8).mean() * 100:.1f}% | >=0.5 {(cont >= 0.5).mean() * 100:.1f}%")
