"""Estimate extractable tokens in the Supreme Court PDF archive."""
import io
import re
import tarfile
import urllib.request
import warnings

import pypdf
import transformers
from huggingface_hub import HfApi
from transformers import AutoTokenizer

transformers.logging.set_verbosity_error()
warnings.filterwarnings("ignore")
TOK = AutoTokenizer.from_pretrained("openai-community/gpt2")
BASE = "https://huggingface.co/datasets/labofsahil/Indian-Supreme-Court-Judgments/resolve/main"

api = HfApi()
sib = api.dataset_info("labofsahil/Indian-Supreme-Court-Judgments", files_metadata=True).siblings

tar_en = sum(f.size for f in sib if f.rfilename.endswith(".tar") and "/english/" in f.rfilename)
tar_rg = sum(f.size for f in sib if f.rfilename.endswith(".tar") and "/regional/" in f.rfilename)
zip_en = sum(f.size for f in sib if f.rfilename.endswith(".zip") and "english" in f.rfilename)
zip_rg = sum(f.size for f in sib if f.rfilename.endswith(".zip") and "regional" in f.rfilename)
print(f"tar  english {tar_en/1e9:6.2f} GB | regional {tar_rg/1e9:6.2f} GB")
print(f"zip  english {zip_en/1e9:6.2f} GB | regional {zip_rg/1e9:6.2f} GB")
print(f"  -> zip/tar ratio english {zip_en/tar_en:.3f} (near 1.0 => same content, two formats)")

# index.json gives exact file counts per year without downloading
import json
years = sorted({int(m.group(1)) for f in sib if (m := re.search(r"year=(\d{4})", f.rfilename))})
total_pdfs = 0
for y in years:
    try:
        u = f"{BASE}/data/tar/year={y}/english/english.index.json"
        total_pdfs += json.load(urllib.request.urlopen(u, timeout=60))["file_count"]
    except Exception:
        pass
print(f"\nEnglish PDFs across {len(years)} years: {total_pdfs:,}")

# Measure tokens per PDF byte on a sample of whole documents
print("\nsampling whole PDFs (all pages) ...")
sample_bytes = sample_tokens = n = 0
for y in (1955, 1975, 1995, 2005, 2015, 2023):
    try:
        req = urllib.request.Request(f"{BASE}/data/tar/year={y}/english/english.tar",
                                     headers={"Range": "bytes=0-6000000"})
        blob = urllib.request.urlopen(req, timeout=120).read()
        tf = tarfile.open(fileobj=io.BytesIO(blob), mode="r|")
        got = 0
        for m in tf:
            if not m.name.lower().endswith(".pdf") or m.size > 3_000_000:
                continue
            data = tf.extractfile(m).read()
            if len(data) != m.size:
                break
            text = "".join(p.extract_text() or "" for p in pypdf.PdfReader(io.BytesIO(data)).pages)
            t = len(TOK.encode(text, add_special_tokens=False))
            sample_bytes += len(data); sample_tokens += t; n += 1; got += 1
            if got >= 3:
                break
    except Exception as e:
        print(f"  {y}: {type(e).__name__}")
print(f"  {n} PDFs, {sample_bytes/1e6:.1f} MB -> {sample_tokens:,} tokens")
rate = sample_tokens / sample_bytes
print(f"  tokens per PDF byte: {rate:.4f}  (avg {sample_tokens/n:,.0f} tok/judgment)")

print(f"\nESTIMATE english corpus: {tar_en/1e9:.1f} GB x {rate:.4f} = "
      f"{tar_en*rate/1e9:.2f}B tokens")
print(f"  cross-check by count: {total_pdfs:,} PDFs x {sample_tokens/n:,.0f} tok = "
      f"{total_pdfs*(sample_tokens/n)/1e9:.2f}B tokens")
