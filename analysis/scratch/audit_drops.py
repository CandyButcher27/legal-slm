import sys, os, glob, json, random, io
from collections import Counter, defaultdict
sys.path.insert(0, r"D:\SLM++")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import pyarrow.parquet as pq
from filter_corpus import verdict, CLEAN

CAP = 20000
KEEP = 6
rnd = random.Random(7)
samples = defaultdict(list)
lost_chars, lost_docs = Counter(), Counter()
seen = Counter()

COLS = ["id","text","slice","doc_type","court","year"]
def rec(r):
    d = {k: r[k] for k in ("id","slice","doc_type","court","year")}
    d["words"] = len(r["text"].split()); d["chars"] = len(r["text"])
    d["text"] = r["text"][:1500]
    return d

FOCUS=("highcourt","open_australian","eurlex","cfr","vidhikdastaavej","courtlisteneropinions.0","indiacode","nyayaanumana","us_bills","state_code")
for f in sorted(glob.glob(os.path.join(CLEAN, "*.parquet"))):
    if not any(x in os.path.basename(f) for x in FOCUS): continue
    src = os.path.basename(f).split("__")[0]
    n = 0
    for b in pq.ParquetFile(f).iter_batches(batch_size=1000, columns=COLS):
        for r in b.to_pylist():
            n += 1
            bad = verdict(r["text"], r["slice"])
            if bad is None: continue
            k = (src, bad)
            lost_chars[k] += len(r["text"]); lost_docs[k] += 1
            if len(samples[k]) < KEEP: samples[k].append(rec(r))
            elif rnd.random() < 0.01: samples[k][rnd.randrange(KEEP)] = rec(r)
        if n >= CAP: break
    seen[src] = n
    print(f"  {src:26s}{n:>8,} scanned  {sum(v for (s,_),v in lost_docs.items() if s==src):>7,} dropped", flush=True)

json.dump({f"{s}|{r}": v for (s,r),v in samples.items()},
          io.open(r"D:\SLM++\data\drop_samples.json","w",encoding="utf-8"),
          ensure_ascii=False, indent=1)

print(f"\n{'source':22s}{'reason':10s}{'drop/50k':>10}{'mean chars':>12}{'mean words':>12}")
for (s,r),d in sorted(lost_docs.items(), key=lambda x:-x[1])[:45]:
    c = lost_chars[(s,r)]
    print(f"{s[:20]:22s}{r:10s}{d:>10,}{c/d:>12,.0f}{c/d/6:>12,.0f}")
