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
