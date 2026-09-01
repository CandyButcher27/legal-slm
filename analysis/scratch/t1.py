from huggingface_hub import HfApi
api = HfApi()

# --- exactly what tier1_metadata does ---
for rid in ["ncbi/pubmed", "ai4bharat/sangraha"]:
    print("="*50); print(rid)
    try:
        info = api.dataset_info(rid, files_metadata=True)
    except Exception as e:
        print("  dataset_info FAILED:", type(e).__name__, str(e)[:200]); continue
    sib = info.siblings
    print("  siblings type:", type(sib).__name__, "value:", "None" if sib is None else f"{len(sib)} files")
    if sib is None:
        print("  >>> sum() over None would raise TypeError")
        continue
    total = sum((f.size or 0) for f in sib if f.size)
    print(f"  total_bytes={total} -> {total/1e9:.3f} GB")
