"""Option A verification on real downloaded shards, not streamed heads."""
import hashlib
import warnings

import pyarrow.parquet as pq
import transformers
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoTokenizer

transformers.logging.set_verbosity_error()
warnings.filterwarnings("ignore")
TOK = AutoTokenizer.from_pretrained("openai-community/gpt2")

api = HfApi()
sib = api.dataset_info("ai4bharat/sangraha", files_metadata=True).siblings
EST = {"hin": 14_918_958, "mar": 4_886_368, "guj": 3_403_942}

print(f"{'lang':5s}{'shards':>7s}{'rows/shard':>12s}{'total rows':>14s}{'est rows':>13s}"
      f"{'ratio':>7s}{'tok/row':>9s}{'B/tok':>7s}{'dup%':>7s}{'B tokens':>10s}")
grand = 0
for lang in ("hin", "mar", "guj"):
    shards = [f for f in sib if f.rfilename.startswith(f"verified/{lang}/")]
    target = sorted(shards, key=lambda f: f.size or 0)[0]
    path = hf_hub_download("ai4bharat/sangraha", target.rfilename, repo_type="dataset")

    table = pq.read_table(path, columns=["text"])
    texts = table.column("text").to_pylist()
    rows = len(texts)

    # tokenise a bounded subsample; hash ALL rows for the duplicate rate
    step = max(1, rows // 400)
    sample = [t for t in texts[::step] if t][:400]
    tokens = sum(len(TOK.encode(t, add_special_tokens=False)) for t in sample)
    nbytes = sum(len(t.encode("utf-8")) for t in sample)
    avg = tokens / len(sample)
    seen = set()
    dups = 0
    empties = 0
    for t in texts:
        if not t or len(t.strip()) < 50:
            empties += 1
            continue
        h = hashlib.md5(t.encode("utf-8")).hexdigest()
        if h in seen:
            dups += 1
        seen.add(h)
    dup_pct = 100.0 * dups / max(1, rows)

    total_rows = rows * len(shards)
    btokens = total_rows * avg / 1e9
    grand += btokens
    ratio = total_rows / EST[lang]
    print(f"{lang:5s}{len(shards):>7d}{rows:>12,}{total_rows:>14,}{EST[lang]:>13,}"
          f"{ratio:>7.2f}{avg:>9,.0f}{nbytes/tokens:>7.2f}{dup_pct:>6.1f}%{btokens:>10.1f}")
    print(f"       empty/short rows in shard: {empties:,} ({100*empties/rows:.1f}%)"
          f" | shard {target.rfilename}")

print(f"\nOPTION A verified hi+mr+gu (from real shards): {grand:.1f}B tokens")
