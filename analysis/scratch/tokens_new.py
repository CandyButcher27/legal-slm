"""Measure tokens/row for the previously-unchecked catalogue datasets."""
import io
import struct
import sys
import urllib.request
import warnings
import zlib

import transformers
from transformers import AutoTokenizer

transformers.logging.set_verbosity_error()
warnings.filterwarnings("ignore")
TOK = AutoTokenizer.from_pretrained("openai-community/gpt2")


def measure(rid, config=None, split="train", fields=("text", "content", "Text", "input"),
            n=120):
    from datasets import load_dataset
    try:
        ds = load_dataset(rid, config, split=split, streaming=True)
    except Exception as e:
        print(f"  {rid:52s} STREAM FAIL {type(e).__name__}: {str(e)[:70]}")
        return None
    rows = toks = byts = 0
    keys = None
    for r in ds:
        if keys is None:
            keys = list(r.keys())
        t = next((r[f] for f in fields if isinstance(r.get(f), str) and r.get(f)), None)
        if t is None:
            t = max((v for v in r.values() if isinstance(v, str)), key=len, default="")
        if not t or len(t) < 50:
            continue
        toks += len(TOK.encode(t, add_special_tokens=False))
        byts += len(t.encode("utf-8"))
        rows += 1
        if rows >= n:
            break
    if not rows:
        print(f"  {rid:52s} no text; keys={keys}")
        return None
    print(f"  {rid:52s} {toks/rows:>8,.0f} tok/row  {byts/toks:.2f} B/tok  keys={keys[:5]}")
    return toks / rows


def zip_head_sample(rid, member_path, nbytes=25_000_000):
    """Range-read the start of a repo .zip and inflate its first member."""
    url = f"https://huggingface.co/datasets/{rid}/resolve/main/{member_path}"
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{nbytes}"})
    blob = urllib.request.urlopen(req, timeout=180).read()
    if blob[:4] != b"PK\x03\x04":
        print("    not a local file header")
        return None
    name_len, extra_len = struct.unpack("<HH", blob[26:30])
    name = blob[30:30 + name_len].decode("utf-8", "replace")
    start = 30 + name_len + extra_len
    method = struct.unpack("<H", blob[8:10])[0]
    raw = blob[start:]
    if method == 8:
        text = zlib.decompressobj(-zlib.MAX_WBITS).decompress(raw).decode("utf-8", "replace")
    else:
        text = raw.decode("utf-8", "replace")
    print(f"    member={name} method={method} inflated={len(text):,} chars "
          f"from {len(raw)/1e6:.0f} MB compressed")
    return text


print("=== streamable repos ===")
measure("Exploration-Lab/IL-TUR", "cjpe", split="multi_train")
measure("opennyaiorg/InJudgements_dataset")
measure("umarbutler/open-australian-legal-corpus")
measure("coastalcph/multi_eurlex", "en")
measure("pile-of-law/pile-of-law", "courtlistener_opinions", split="train")
measure("L-NLProc/VidhikDastaavej")
measure("L-NLProc/TathyaNyaya-and-FactLegalLlama-NyayaFacts-Datasets")

print("\n=== NyayaAnumana (zip, range-read) ===")
for member in ("test/ternary/ternary_test.zip", "train/binary_multi_train.zip"):
    print(f"  {member}")
    try:
        text = zip_head_sample("L-NLProc/NyayaAnumana-Classification-Data", member)
    except Exception as e:
        print(f"    FAILED {type(e).__name__}: {str(e)[:120]}")
        continue
    if not text:
        continue
    lines = text.split("\n")[1:-1]
    body = "\n".join(lines)
    t = len(TOK.encode(body[:2_000_000], add_special_tokens=False))
    ratio = t / len(body[:2_000_000].encode("utf-8"))
    print(f"    rows in sample: {len(lines):,} | tokens/byte of text {ratio:.3f}")
    print(f"    inflation ratio: {len(text.encode())/25e6:.2f}x")
    sys.stdout.flush()
