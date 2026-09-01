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

# ---- index the SMALL side; stream the large one (memory-safe)
inv = defaultdict(list)
for ti, s_ in enumerate(tfp):
    for n in s_:
        inv[n].append(ti)
print(f"indexed {len(inv):,} distinct numbers from the test set")

r = snap("L-NLProc/NyayaAnumana-Classification-Data")
best = {}
seen = 0
with zipfile.ZipFile(os.path.join(r, "train", "binary_multi_train.zip")) as z:
    m = [i for i in z.infolist() if "daily_orders_multi.csv" in i.filename][0]
    with z.open(m) as raw:
        for row in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", errors="replace")):
            t = row.get("text", "")
            if len(t) < 800:
                continue
            seen += 1
            s_ = set(NUM.findall(t))
            if len(s_) < 6:
                continue
            cand = Counter()
            for n in s_:
                for ti in inv.get(n, ()):
                    cand[ti] += 1
            for ti, sh in cand.items():
                j = sh / len(s_ | tfp[ti])
                if j >= 0.5 and j > best.get(ti, (0, ""))[0]:
                    best[ti] = (j, row.get("filename", ""), sh)
            if seen % 150000 == 0:
                print(f"  streamed {seen:,} NyayaAnumana docs, {len(best)} matches so far")
print(f"NyayaAnumana documents streamed: {seen:,}")
print()
print(f"cjpe/test docs with a clean NyayaAnumana twin (numeric Jaccard >= 0.5):")
print(f"  {len(best)} / {len(tfp)}   ({100*len(best)/len(tfp):.1f}%)")
for ti, (j, nm, sh) in list(sorted(best.items()))[:8]:
    print(f"    test#{ti:<5} -> {nm:<28} jaccard {j:.2f}  shared {sh}")
