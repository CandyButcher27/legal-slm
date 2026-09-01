"""Measure the plan's Tier A sources now that gated access is granted."""
import struct
import sys
import urllib.parse
import urllib.request
import warnings
import zlib

import transformers
from huggingface_hub import HfApi, get_token
from transformers import AutoTokenizer

transformers.logging.set_verbosity_error()
warnings.filterwarnings("ignore")
TOK = AutoTokenizer.from_pretrained("openai-community/gpt2")
TOKEN = get_token()
api = HfApi()


def zip_head(rid, member, nbytes=30_000_000):
    """Range-read the head of a repo .zip and inflate its first member."""
    url = (f"https://huggingface.co/datasets/{rid}/resolve/main/"
           + urllib.parse.quote(member))
    req = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {TOKEN}", "Range": f"bytes=0-{nbytes}"})
    blob = urllib.request.urlopen(req, timeout=300).read()
    if blob[:4] != b"PK\x03\x04":
        return None, None
    name_len, extra_len = struct.unpack("<HH", blob[26:30])
    name = blob[30:30 + name_len].decode("utf-8", "replace")
    method = struct.unpack("<H", blob[8:10])[0]
    raw = blob[30 + name_len + extra_len:]
    if method == 8:
        text = zlib.decompressobj(-zlib.MAX_WBITS).decompress(raw).decode("utf-8", "replace")
    else:
        text = raw.decode("utf-8", "replace")
    return name, (text, len(raw))


print("=== NyayaAnumana-Classification-Data (zips) ===")
info = api.dataset_info("L-NLProc/NyayaAnumana-Classification-Data", files_metadata=True)
zips = [f for f in info.siblings if f.rfilename.endswith(".zip")]
for f in sorted(zips, key=lambda f: -(f.size or 0)):
    print(f"  {f.rfilename:45s} {f.size/1e6:8.1f} MB")

target = sorted(zips, key=lambda f: -(f.size or 0))[0]
print(f"\n  sampling {target.rfilename} ...")
name, res = zip_head("L-NLProc/NyayaAnumana-Classification-Data", target.rfilename)
if res:
    text, comp = res
    ratio = len(text.encode("utf-8")) / comp
    # CSV: header + rows. Count rows crudely by newline, tokenise a slice.
    lines = text.split("\n")
    body = "\n".join(lines[1:-1])
    slice_ = body[:3_000_000]
    tk = len(TOK.encode(slice_, add_special_tokens=False))
    tok_per_byte = tk / len(slice_.encode("utf-8"))
    est_total_text = (target.size or 0) * ratio
    print(f"    member            : {name}")
    print(f"    header            : {lines[0][:120]}")
    print(f"    inflation ratio   : {ratio:.2f}x  ({comp/1e6:.0f} MB -> {len(text)/1e6:.0f} MB)")
    print(f"    tokens/byte       : {tok_per_byte:.3f}")
    print(f"    => this zip alone : {est_total_text*tok_per_byte/1e9:.2f}B tokens")
    all_zip_bytes = sum(f.size or 0 for f in zips)
    print(f"    => all 7 zips     : "
          f"{all_zip_bytes*ratio*tok_per_byte/1e9:.2f}B tokens (BEFORE dedupe of "
          f"binary/ternary overlap)")
sys.stdout.flush()


def stream_measure(rid, config=None, split="train", n=120):
    from datasets import load_dataset
    try:
        ds = load_dataset(rid, config, split=split, streaming=True)
    except Exception as e:
        print(f"  {rid} [{config}/{split}] FAIL {type(e).__name__}: {str(e)[:90]}")
        return
    rows = toks = 0
    keys = None
    for r in ds:
        if keys is None:
            keys = list(r.keys())
        t = max((v for v in r.values() if isinstance(v, str)), key=len, default="")
        if not t or len(t) < 50:
            continue
        toks += len(TOK.encode(t, add_special_tokens=False))
        rows += 1
        if rows >= n:
            break
    if rows:
        print(f"  {rid} [{config}/{split}]: {toks/rows:,.0f} tok/row | keys={keys[:5]}")
    return toks / rows if rows else None


print("\n=== IL-TUR ===")
for cfg, sp in (("cjpe", "multi_train"), ("lsi", "train"), ("bail", "train_all")):
    stream_measure("Exploration-Lab/IL-TUR", cfg, sp)

print("\n=== InJudgements ===")
stream_measure("opennyaiorg/InJudgements_dataset")
