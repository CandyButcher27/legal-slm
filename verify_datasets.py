"""
verify_datasets.py
------------------
Verify token availability for the three candidate SLM domains WITHOUT
downloading the full corpora.

  Option A : Indic conversational (Hi/Mr/Gu)      -> Sangraha
  Option B : Pharma / Biomedical (English)        -> PubMed abstracts, PMC full text
  Option C : Indian legal (IPC-era + BNS current) -> HF, + Kaggle/IEEE for BNS

Method:
  Tier 1: HF Hub metadata + datasets-server /size  (no data downloaded)
  Tier 2: stream a small sample, measure avg tokens/row, extrapolate
  Tier 3: row count from raw file bytes, when the server under-reports
  Tier 4: payload audit - does the repo hold TEXT, or PDFs/metadata?
  Local : count a CSV you downloaded yourself (Kaggle/IEEE BNS sets)

Run on a machine WITH internet:
    pip install "huggingface_hub>=1.0" datasets transformers pandas
    hf auth login          # only needed for gated repos; Sangraha is NOT gated
    python verify_datasets.py
"""

from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request

SAMPLE_ROWS = 300          # rows to stream for the avg-tokens estimate
DATASETS_SERVER = "https://datasets-server.huggingface.co"

# Windows consoles default to cp1252 and blow up on Devanagari/Gujarati.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _server(endpoint: str, repo_id: str) -> dict | None:
    """Query the public datasets-server. Returns None if unavailable."""
    url = f"{DATASETS_SERVER}/{endpoint}?dataset={urllib.parse.quote(repo_id, safe='')}"
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            payload = json.load(response)
    except Exception as error:
        print(f"  [!] {endpoint} query failed: {error}")
        return None
    if "error" in payload:
        print(f"  [!] {endpoint}: {payload['error'][:160]}")
        return None
    return payload


def tier1_metadata(repo_id: str) -> bool:
    """Print size, row counts, and loader type without downloading data."""
    from huggingface_hub import HfApi

    print(f"\n{'=' * 68}\n{repo_id}\n{'=' * 68}")
    try:
        info = HfApi().dataset_info(repo_id, files_metadata=True)
    except Exception as error:
        print(f"  [!] Could not access: {type(error).__name__}: {error}")
        print(f"      If gated, run `hf auth login` and accept the terms on")
        print(f"      https://huggingface.co/datasets/{repo_id}")
        return False

    siblings = info.siblings or []          # can be None -> never sum() it directly
    total_bytes = sum(f.size or 0 for f in siblings)
    scripts = [f.rfilename for f in siblings if f.rfilename.endswith(".py")]
    data_files = [f for f in siblings if not f.rfilename.endswith((".py", ".md", ".gitattributes"))]

    print(f"  Accessible: YES")
    print(f"  Files: {len(siblings)} ({len(data_files)} data files)")
    size_text = (f"{total_bytes / 1e9:.1f} GB" if total_bytes >= 1e9
                 else f"{total_bytes / 1e6:.1f} MB")
    print(f"  Repo size on disk: {size_text}  (COMPRESSED - not text bytes)")

    if scripts and not data_files:
        print(f"  [BLOCKER] This is a loading-script dataset ({scripts[0]}).")
        print(f"            `datasets` >= 3.0 refuses to run dataset scripts, so")
        print(f"            load_dataset() will raise RuntimeError. Size above is")
        print(f"            just the script - it says NOTHING about corpus size.")
        return False

    # Uncompressed size and row counts come from datasets-server, not file sizes.
    size = _server("size", repo_id)
    if size:
        if size.get("partial"):
            print(f"  [NOTE] datasets-server conversion is PARTIAL: trust")
            print(f"         'estimated_num_rows', NOT 'num_rows' (can be ~14x low).")
        splits = size["size"]["splits"]
        print(f"  {'config':<12}{'split':<10}{'rows(shown)':>14}{'rows(est)':>14}{'uncompressed':>14}")
        for s in splits[:12]:
            est = s.get("estimated_num_rows") or s["num_rows"]
            print(f"  {s['config']:<12}{s['split']:<10}{s['num_rows']:>14,}{est:>14,}"
                  f"{s['num_bytes_memory'] / 1e9:>12.1f}GB")
        if len(splits) > 12:
            print(f"  ... {len(splits) - 12} more splits")
    return True


def tier2_sample(repo_id, config=None, split="train", text_field="text"):
    """Stream a sample and measure avg tokens/row. Downloads only a few MB."""
    import warnings

    import transformers
    from datasets import load_dataset
    from transformers import AutoTokenizer

    transformers.logging.set_verbosity_error()   # silence the >1024-token warning spam
    warnings.filterwarnings("ignore")

    # Estimation only. Your real BPE will differ; Indic scripts fragment far
    # more under GPT-2's English BPE, so treat Indic numbers as an UPPER bound.
    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")

    print(f"\n  Streaming <={SAMPLE_ROWS} rows of {repo_id} [{config}/{split}] ...")
    try:
        dataset = load_dataset(repo_id, config, split=split, streaming=True)
    except Exception as error:
        print(f"  [!] stream failed: {type(error).__name__}: {error}")
        return None

    rows = tokens = text_bytes = 0
    keys_seen: list[str] = []
    for row in dataset:
        if not keys_seen:
            keys_seen = list(row.keys())
        text = row.get(text_field) or row.get("content") or row.get("abstract") or ""
        if not isinstance(text, str) or not text:
            continue                       # skips nested dicts, e.g. pubmed MedlineCitation
        tokens += len(tokenizer.encode(text, add_special_tokens=False))
        text_bytes += len(text.encode("utf-8"))
        rows += 1
        if rows >= SAMPLE_ROWS:
            break

    if rows == 0:
        print(f"  [!] No plain-text found in field '{text_field}'.")
        print(f"      Row keys are: {keys_seen or '<empty stream>'}")
        return None

    avg = tokens / rows
    print(f"  Avg tokens/row over {rows} rows: {avg:,.0f}")
    print(f"  Measured bytes/token: {text_bytes / tokens:.2f}"
          f"   (English ~4.3, Devanagari ~1.7 under GPT-2 BPE)")

    size = _server("size", repo_id)
    if size:
        for s in size["size"]["splits"]:
            if s["config"] == (config or "default") and s["split"] == split:
                est = s.get("estimated_num_rows") or s["num_rows"]
                total = est * avg
                scaled = (f"{total / 1e9:.2f}B" if total >= 1e9 else
                          f"{total / 1e6:.1f}M" if total >= 1e6 else f"{total:,.0f}")
                print(f"  => {est:,} rows x {avg:,.0f} tok/row = "
                      f"{scaled} tokens for this split")
                return avg
    print(f"  => multiply by this split's row count for the total")
    return avg


def tier3_rowcount_from_files(repo_id: str, suffix: str = ".jsonl") -> float | None:
    """Ground-truth row estimate: total data bytes / avg record bytes.

    datasets-server can silently under-report rows (it reports only what it
    converted, and 'estimated_num_rows' is sometimes just a copy of the partial
    count). For line-delimited repos this cross-check is cheap and honest: it
    range-requests ~400 KB of one shard, not the whole file.
    """
    from huggingface_hub import HfApi

    try:
        info = HfApi().dataset_info(repo_id, files_metadata=True)
    except Exception as error:
        print(f"  [!] rowcount cross-check failed: {error}")
        return None

    shards = [f for f in (info.siblings or []) if f.rfilename.endswith(suffix) and f.size]
    if not shards:
        print(f"  [!] no '{suffix}' shards to cross-check")
        return None

    total_bytes = sum(f.size for f in shards)
    sample = sorted(shards, key=lambda f: f.rfilename)[0]
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{sample.rfilename}"
    request = urllib.request.Request(url, headers={"Range": "bytes=0-400000"})
    try:
        blob = urllib.request.urlopen(request, timeout=60).read().decode("utf-8", "ignore")
    except Exception as error:
        print(f"  [!] range request failed: {error}")
        return None

    lines = [line for line in blob.splitlines()[:-1] if line.strip()]
    if not lines:
        return None
    avg_record = sum(len(line.encode("utf-8")) for line in lines) / len(lines)
    rows = total_bytes / avg_record
    print(f"  Cross-check from raw files: {len(shards)} shards, {total_bytes / 1e9:.1f} GB,")
    print(f"    ~{avg_record:,.0f} bytes/record over {len(lines)} sampled records")
    print(f"    => ~{rows:,.0f} rows  (compare against datasets-server above)")
    return rows


OPAQUE_SUFFIXES = (".pdf", ".tar", ".zip", ".gz", ".7z", ".jpg", ".png", ".tif")


def tier4_payload_audit(repo_id: str) -> bool:
    """Check whether a repo's bytes are actually text. Returns False if not.

    A repo dominated by PDFs/archives is an OCR project, not a corpus:
    labofsahil/Indian-Supreme-Court-Judgments advertises 130 GB and is
    entirely PDFs inside tar/zip.
    """
    from huggingface_hub import HfApi

    try:
        info = HfApi().dataset_info(repo_id, files_metadata=True)
    except Exception as error:
        print(f"  [!] payload audit failed: {type(error).__name__}")
        return False

    opaque = text = 0
    for f in info.siblings or []:
        size = f.size or 0
        name = f.rfilename.lower()
        if name.endswith(OPAQUE_SUFFIXES):
            opaque += size
        elif name.endswith((".parquet", ".jsonl", ".json", ".csv", ".txt", ".arrow")):
            text += size

    total = opaque + text
    if total == 0:
        return True
    share = opaque / total
    print(f"  Payload: {text / 1e9:.2f} GB text-bearing vs {opaque / 1e9:.2f} GB opaque"
          f"  ({share:.0%} PDF/archive)")
    if share > 0.5:
        print("  [WARNING] Most of this repo is PDFs or archives. Byte-based token")
        print("            estimates are MEANINGLESS here - you would need an OCR /")
        print("            PDF-extraction pipeline before a single token is usable.")
        return False
    return True


def probe_schema(repo_id: str, config=None, split="train"):
    """Print the row schema and flag instruction-tuning shapes.

    A repo can be large and still be the wrong SHAPE: Immanuel30303's 5.5M-row
    High Court set is ['instruction', 'output'], i.e. SFT data, not a corpus.
    """
    import warnings

    import transformers
    from datasets import load_dataset

    transformers.logging.set_verbosity_error()
    warnings.filterwarnings("ignore")
    try:
        row = next(iter(load_dataset(repo_id, config, split=split, streaming=True)))
    except Exception as error:
        print(f"  [!] schema probe failed: {type(error).__name__}: {str(error)[:120]}")
        return None

    keys = list(row.keys())
    print(f"  Schema: {keys}")
    long_text = [k for k, v in row.items() if isinstance(v, str) and len(v) > 200]
    print(f"  Long-text fields: {long_text or 'NONE - metadata only, no usable text'}")
    if {"instruction", "output"} <= set(keys) or {"instruction", "response"} <= set(keys):
        print("  [NOTE] instruction/output schema -> SFT data, not raw pretraining")
        print("         text. Fine for post-training, not for a corpus.")
    return keys


def check_repo_kind(repo_id: str) -> str:
    """Distinguish dataset from model repos.

    law-ai/InLegalBERT is a MODEL. dataset_info() raises a 401 on it, which
    reads like a gating error and sends you to a terms page that does not
    exist. Its 27 GB training corpus is NOT published as an HF dataset.
    """
    from huggingface_hub import HfApi

    api = HfApi()
    try:
        api.dataset_info(repo_id)
        return "dataset"
    except Exception:
        pass
    try:
        api.model_info(repo_id)
        print(f"  [!] {repo_id} is a MODEL repo, not a dataset.")
        print("      Do not plan token budgets around it - a model card is not a corpus.")
        return "model"
    except Exception:
        print(f"  [!] {repo_id}: neither dataset nor model (wrong id, or truly gated).")
        return "missing"


def count_local_csv(path: str, text_cols=None):
    """Token-count a CSV you already downloaded (e.g. a BNS set from Kaggle)."""
    import warnings

    import pandas as pd
    import transformers
    from transformers import AutoTokenizer

    transformers.logging.set_verbosity_error()
    warnings.filterwarnings("ignore")

    print(f"\n--- {path} (local CSV) ---")
    try:
        frame = pd.read_csv(path)
    except Exception as error:
        print(f"  [not found] {error}")
        return None

    # Default to object columns, but skip id-like ones that add no language.
    columns = text_cols or [
        c for c in frame.columns
        if frame[c].dtype == object
        and not c.lower().endswith(("id", "_no", "href", "url", "date"))
    ]
    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
    joined = frame[columns].astype(str).agg(" ".join, axis=1)
    total = sum(len(tokenizer.encode(t, add_special_tokens=False)) for t in joined)
    print(f"  rows={len(frame):,} | text cols={columns}")
    print(f"  TOTAL = {total:,} tokens ({total / 1e6:.2f}M)")
    return total


def hub_search(query: str, limit: int = 10):
    from huggingface_hub import HfApi

    hits = [d.id for d in HfApi().list_datasets(search=query, limit=limit)]
    print(f"  '{query}' -> {hits if hits else 'NO DATASETS'}")
    return hits


def option_c_legal() -> None:
    print("\n########## OPTION C: INDIAN LEGAL ##########")

    print("\n>>> C1. HISTORICAL / IPC-ERA (volume, but repealed law)")

    # Advertises 130 GB. It is PDFs in tar/zip; the parquet is metadata only
    # (title, judge, citation, raw_html) with ZERO judgment text.
    if tier1_metadata("labofsahil/Indian-Supreme-Court-Judgments"):
        tier4_payload_audit("labofsahil/Indian-Supreme-Court-Judgments")
        probe_schema("labofsahil/Indian-Supreme-Court-Judgments")

    # 5.5M rows / ~4.8B tokens, but instruction/output shaped.
    if tier1_metadata("Immanuel30303/Indian-High-Court-Judgments-all"):
        probe_schema("Immanuel30303/Indian-High-Court-Judgments-all")
        tier2_sample("Immanuel30303/Indian-High-Court-Judgments-all", text_field="output")

    # Real statute text: 53,788 sections of Indian central acts (India Code).
    if tier1_metadata("sukantan/nyaya-acts"):
        tier2_sample("sukantan/nyaya-acts", text_field="section_content")

    for repo in ("jayadityagandham9/ILDC_35k_COMPLETE",
                 "ninadn/indian-legal",
                 "sujantkumarkv/indian_legal_corpus"):
        tier1_metadata(repo)

    check_repo_kind("law-ai/InLegalBERT")

    print("\n>>> C2. CURRENT LAW / BNS (the freshness problem)")
    print("  Hub coverage of the 2024 criminal codes:")
    for query in ("Bharatiya Nyaya Sanhita", "Nyaya Sanhita",
                  "Bharatiya Sakshya", "Nagarik Suraksha"):
        hub_search(query, limit=5)
    print("\n  Verified 2026-08: essentially absent from HF. Only real hit:")
    tier1_metadata("iamhimanshu95/bns-statutory-triage-sft")   # 9.5 MB, IPC<->BNS mapping

    print(BNS_MANUAL)
    print(LEGAL_GAP)


BNS_MANUAL = """
  MANUAL SOURCES (account needed; download, then count_local_csv):
    Kaggle : nandr39/bharatiya-nyaya-sanhita-dataset-bns
             kaggle datasets download -d nandr39/bharatiya-nyaya-sanhita-dataset-bns
    IEEE   : https://ieee-dataport.org/documents/bns-indian-law
    Bare acts (EN+HI, IPC<->BNS mapping): courtbook.in/bare-acts/bns
  Then:  count_local_csv("bns_sections.csv")"""

LEGAL_GAP = """
  MEASURED GAP (2026-08):
    IPC-era / historical text on HF   ~5B tokens  (mostly instruction-shaped)
    BNS current-law text              ~2M tokens
    ratio ~2,500:1
  => Legal works only as: pretrain on historical corpus for legal language,
     then post-train on BNS statute + IPC<->BNS mapping + synthetic BNS QA.
     At ~20 tokens/parameter, ~5B tokens caps you near a 250M model."""


def main() -> None:
    print("\n########## OPTION A: INDIC (Hi/Mr/Gu) ##########")
    # Sangraha is the anchor. config = verified | unverified | synthetic,
    # split = language code. Verified against the Hub: NOT gated, keys are
    # ['doc_id', 'type', 'text'].
    if tier1_metadata("ai4bharat/sangraha"):
        for language in ("hin", "mar", "guj"):
            tier2_sample("ai4bharat/sangraha", config="verified", split=language)

    print("\n########## OPTION B: PHARMA / BIOMEDICAL (English) ##########")
    # ncbi/pubmed and pmc/open_access are loading-script repos and are DEAD on
    # datasets>=3.0. MedRAG/pubmed is the same PubMed abstracts as plain JSONL.
    tier1_metadata("ncbi/pubmed")           # kept to demonstrate the blocker
    if tier1_metadata("MedRAG/pubmed"):
        # datasets-server says 2.2M rows here; the raw files say ~28M. Trust the files.
        tier3_rowcount_from_files("MedRAG/pubmed")
        tier2_sample("MedRAG/pubmed", split="train", text_field="content")

    print("\nTo find other biomed sets:")
    print('  from huggingface_hub import HfApi')
    print('  for d in HfApi().list_datasets(search="pmc open access", limit=15): print(d.id)')
    print('  # then check each for .py-only repos before planning around it')


if __name__ == "__main__":
    main()
