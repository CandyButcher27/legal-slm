import hashlib, re, warnings, transformers
transformers.logging.set_verbosity_error(); warnings.filterwarnings("ignore")
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

# Same shards as the first run, so the exact-dup numbers stay comparable.
SHARDS={"hin":"verified/hin/data-31.parquet",
        "mar":"verified/mar/data-25.parquet",
        "guj":"verified/guj/data-8.parquet"}

def norm(t):
    return re.sub(r"\s+"," ",t.strip().lower())

print(f"{'lang':5s}{'rows':>11s}{'empty%':>9s}{'exact%':>9s}{'norm%':>9s}{'extra%':>9s}")
for lg,rel in SHARDS.items():
    path=hf_hub_download("ai4bharat/sangraha", rel, repo_type="dataset")  # cache hit
    texts=pq.read_table(path, columns=["text"]).column("text").to_pylist()
    rows=len(texts)
    seen=set(); dups=0; nseen=set(); ndups=0; empties=0
    for t in texts:
        if not t or len(t.strip())<50:
            empties+=1; continue
        h=hashlib.md5(t.encode()).hexdigest()
        if h in seen: dups+=1
        seen.add(h)
        nh=hashlib.md5(norm(t).encode()).hexdigest()
        if nh in nseen: ndups+=1
        nseen.add(nh)
    e=100*empties/rows; ex=100*dups/rows; nm=100*ndups/rows
    print(f"{lg:5s}{rows:>11,}{e:>8.2f}%{ex:>8.2f}%{nm:>8.2f}%{nm-ex:>8.2f}%")
