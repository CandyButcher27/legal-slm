"""Does NyayaAnumana hold clean copies of the corrupted cjpe/test cases?

Text shingles cannot answer this: the corruption destroys them. Numbers survive
it untouched, so a numeric fingerprint can bridge the two lineages.
"""
import csv, glob, io, os, re, sys, zipfile
from collections import Counter, defaultdict

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
csv.field_size_limit(20_000_000)
import pyarrow.parquet as pq

HUB = r"D:\SLM++\hf_cache\hub"
def snap(r):
    return glob.glob(os.path.join(HUB, "datasets--" + r.replace("/", "--"), "snapshots", "*"))[0]

NUM = re.compile(r"\b\d{4,6}\b")

# ---- corrupted side: cjpe/test
r = snap("Exploration-Lab/IL-TUR")
test = []
for f in sorted(glob.glob(os.path.join(r, "cjpe", "test-*.parquet"))):
    for b in pq.ParquetFile(f).iter_batches(batch_size=2000):
        test += [x.get("text", "") for x in b.to_pylist()]
test = [t for t in test if len(t) > 800]
tfp = [set(NUM.findall(t)) for t in test]
print(f"cjpe/test documents: {len(test)}")

# ---- clean side: ALL of NyayaAnumana
r = snap("L-NLProc/NyayaAnumana-Classification-Data")
inv = defaultdict(list)
nyfp, nyname = [], []
with zipfile.ZipFile(os.path.join(r, "train", "binary_multi_train.zip")) as z:
    m = [i for i in z.infolist() if "daily_orders_multi.csv" in i.filename][0]
    with z.open(m) as raw:
        for row in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", errors="replace")):
            t = row.get("text", "")
            if len(t) < 800:
                continue
            s = set(NUM.findall(t))
            i = len(nyfp)
            nyfp.append(s)
            nyname.append(row.get("filename", ""))
            for n in s:
                inv[n].append(i)
            if i % 100000 == 0 and i:
                print(f"  indexed {i:,} NyayaAnumana docs")
print(f"NyayaAnumana documents indexed: {len(nyfp):,}\n")

hits = []
for ti, s in enumerate(tfp):
    if len(s) < 6:
        continue
    cand = Counter()
    for n in s:
        lst = inv.get(n)
        if lst and len(lst) < 500:
            for i in lst:
                cand[i] += 1
    if not cand:
        continue
    i, sh = cand.most_common(1)[0]
    j = sh / len(s | nyfp[i])
    if j >= 0.5:
        hits.append((ti, nyname[i], round(j, 2), sh))

print(f"cjpe/test docs with a clean NyayaAnumana twin (numeric Jaccard >= 0.5):")
print(f"  {len(hits)} / {len(tfp)}   ({100*len(hits)/len(tfp):.1f}%)")
for ti, nm, j, sh in hits[:8]:
    print(f"    test#{ti:<5} -> {nm:<28} jaccard {j}  shared {sh}")
