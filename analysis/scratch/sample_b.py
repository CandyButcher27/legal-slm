"""Option B verification on a real downloaded PMC shard."""
import hashlib
import json
import urllib.parse
import urllib.request
import warnings

import pyarrow as pa
import transformers
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoTokenizer

transformers.logging.set_verbosity_error()
warnings.filterwarnings("ignore")
TOK = AutoTokenizer.from_pretrained("openai-community/gpt2")
RID = "TomTBT/pmc_open_access_section"
SECTIONS = ["introduction", "methods", "results", "discussion", "conclusion", "body"]

api = HfApi()
sib = api.dataset_info(RID, files_metadata=True).siblings

# exact per-subset rows from the repo's own dataset_info.json
subsets = {}
for name in ("commercial", "non_commercial", "other"):
    url = f"https://huggingface.co/datasets/{RID}/resolve/main/data/{name}/dataset_info.json"
    d = json.load(urllib.request.urlopen(url, timeout=60))
    subsets[name] = d["splits"]["train"]["num_examples"]
print("exact rows:", {k: f"{v:,}" for k, v in subsets.items()})

shards = [f for f in sib if f.rfilename.endswith(".arrow") and "/commercial/" in f.rfilename]
target = sorted(shards, key=lambda f: f.size or 0)[0]
print(f"\ndownloading {target.rfilename} ({target.size/1e6:.0f} MB) ...")
path = hf_hub_download(RID, target.rfilename, repo_type="dataset")

with pa.memory_map(path, "rb") as source:
    table = pa.ipc.open_stream(source).read_all()
rows = table.num_rows
print(f"shard rows: {rows:,} | shards in commercial: {len(shards)}")
print(f"implied commercial rows: {rows*len(shards):,} vs exact {subsets['commercial']:,} "
      f"(ratio {rows*len(shards)/subsets['commercial']:.2f})")

cols = {c: table.column(c).to_pylist() for c in SECTIONS if c in table.schema.names}
step = max(1, rows // 300)
idx = list(range(0, rows, step))[:300]

tokens = nbytes = 0
per_field = {c: 0 for c in cols}
seen, dups, empties = set(), 0, 0
for i in idx:
    parts = []
    for c, vals in cols.items():
        v = vals[i] or ""
        if v:
            per_field[c] += len(TOK.encode(v, add_special_tokens=False))
            parts.append(v)
    text = " ".join(parts)
    if len(text.strip()) < 200:
        empties += 1
        continue
    tokens += len(TOK.encode(text, add_special_tokens=False))
    nbytes += len(text.encode("utf-8"))
    h = hashlib.md5(text.encode("utf-8")).hexdigest()
    if h in seen:
        dups += 1
    seen.add(h)

n = len(idx) - empties
avg = tokens / n
print(f"\nsampled {n} articles (of {len(idx)}; {empties} too short)")
print(f"  avg tokens/article : {avg:,.0f}")
print(f"  bytes/token        : {nbytes/tokens:.2f}")
print(f"  exact duplicates   : {dups} ({100*dups/max(1,n):.1f}%)")
print("  tokens by field    :", {c: f"{v/n:,.0f}" for c, v in per_field.items()})

print()
total = 0
for name, r in subsets.items():
    b = r * avg / 1e9
    total += b
    print(f"  {name:15s} {r:>10,} articles x {avg:,.0f} = {b:6.1f}B tokens")
print(f"  {'TOTAL':15s} {sum(subsets.values()):>10,} articles           = {total:6.1f}B tokens")
