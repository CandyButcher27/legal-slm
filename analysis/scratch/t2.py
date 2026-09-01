from datasets import load_dataset
print("--- pubmed (script-based) ---")
try:
    ds = load_dataset("ncbi/pubmed", None, split="train", streaming=True)
    print("  OK", ds)
except Exception as e:
    print("  FAILED:", type(e).__name__, "|", str(e)[:300])

print("--- sangraha verified/hin ---")
try:
    ds = load_dataset("ai4bharat/sangraha", "verified", split="hin", streaming=True)
    row = next(iter(ds))
    print("  OK. row keys:", list(row.keys()))
    print("  text len:", len(str(row.get("text",""))[:100]), "preview:", repr(str(row.get("text",""))[:60]))
except Exception as e:
    print("  FAILED:", type(e).__name__, "|", str(e)[:300])
