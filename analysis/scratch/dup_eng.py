import hashlib, re, warnings, transformers
transformers.logging.set_verbosity_error(); warnings.filterwarnings("ignore")
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoTokenizer
TOK=AutoTokenizer.from_pretrained("openai-community/gpt2")

api=HfApi()
sib=api.dataset_info("ai4bharat/sangraha", files_metadata=True).siblings
shards=[f for f in sib if f.rfilename.startswith("verified/eng/")]
# pick a MIDDLE shard by index, not the smallest (last shards are often partial)
def idx(f):
    m=re.search(r"data-(\d+)\.parquet", f.rfilename); return int(m.group(1)) if m else -1
shards=sorted(shards, key=idx)
target=shards[len(shards)//2]
print(f"eng shards: {len(shards)} | using {target.rfilename} ({target.size/1e6:.0f} MB)")

path=hf_hub_download("ai4bharat/sangraha", target.rfilename, repo_type="dataset")
texts=pq.read_table(path, columns=["text"]).column("text").to_pylist()
rows=len(texts)

seen=set(); dups=0; empties=0
norm_seen=set(); norm_dups=0
for t in texts:
    if not t or len(t.strip())<50:
        empties+=1; continue
    h=hashlib.md5(t.encode()).hexdigest()
    if h in seen: dups+=1
    seen.add(h)
    # near-dup proxy: collapse whitespace + lowercase
    n=re.sub(r"\s+"," ",t.strip().lower())
    nh=hashlib.md5(n.encode()).hexdigest()
    if nh in norm_seen: norm_dups+=1
    norm_seen.add(nh)

step=max(1,rows//300)
sample=[t for t in texts[::step] if t and len(t.strip())>=50][:300]
tok=sum(len(TOK.encode(t,add_special_tokens=False)) for t in sample)
byt=sum(len(t.encode()) for t in sample)
avg=tok/len(sample)

print(f"  rows in shard      : {rows:,}")
print(f"  empty/short (<50ch): {empties:,} ({100*empties/rows:.2f}%)")
print(f"  exact duplicates   : {dups:,} ({100*dups/rows:.2f}%)")
print(f"  normalised dups    : {norm_dups:,} ({100*norm_dups/rows:.2f}%)")
print(f"  avg tok/row        : {avg:,.0f} | bytes/token {byt/tok:.2f}")
print(f"  => {rows*len(shards):,} rows x {avg:,.0f} = {rows*len(shards)*avg/1e9:.1f}B tokens")
