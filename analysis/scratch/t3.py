# -*- coding: utf-8 -*-
from huggingface_hub import HfApi
api = HfApi()
print("--- does list_datasets(search=) still work in hub 1.x? ---")
try:
    for d in api.list_datasets(search="pubmed", limit=12):
        print("   ", d.id)
except Exception as e:
    print("  FAILED:", type(e).__name__, str(e)[:200])
print("--- pmc open access ---")
try:
    for d in api.list_datasets(search="pmc open access", limit=8):
        print("   ", d.id)
except Exception as e:
    print("  FAILED:", type(e).__name__, str(e)[:200])
