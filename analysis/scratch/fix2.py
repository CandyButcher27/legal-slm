import warnings, transformers
transformers.logging.set_verbosity_error(); warnings.filterwarnings("ignore")
from datasets import load_dataset
from transformers import AutoTokenizer
from huggingface_hub import HfApi
TOK=AutoTokenizer.from_pretrained("openai-community/gpt2")
api=HfApi()

def meas(ds, label, fields=("text","content","corpus","Text")):
    rows=toks=byts=0; keys=None
    for r in ds:
        if keys is None: keys=list(r.keys())
        t=next((r[f] for f in fields if isinstance(r.get(f),str) and r.get(f)), None)
        if t is None: t=max((v for v in r.values() if isinstance(v,str)), key=len, default="")
        if not t or len(t)<50: continue
        toks+=len(TOK.encode(t,add_special_tokens=False)); byts+=len(t.encode()); rows+=1
        if rows>=100: break
    if rows: print(f"  {label:44s} {toks/rows:>9,.0f} tok/row  {byts/toks:.2f} B/tok  keys={keys[:4]}")
    else: print(f"  {label:44s} no text keys={keys}")
    return toks/rows if rows else None

# 1. open-australian: split is 'corpus'
try: meas(load_dataset("umarbutler/open-australian-legal-corpus", split="corpus", streaming=True), "open-australian-legal-corpus")
except Exception as e: print("  australian FAIL", str(e)[:100])

# 2. pile-of-law via data_files (script is dead, data files are not)
for sub in ("courtlistener_opinions","uscode","eurlex"):
    try:
        f=f"hf://datasets/pile-of-law/pile-of-law/data/train.{sub}.jsonl.xz"
        meas(load_dataset("json", data_files={"train":[f]}, split="train", streaming=True), f"pile-of-law/{sub}")
    except Exception as e: print(f"  pile-of-law/{sub} FAIL {type(e).__name__} {str(e)[:80]}")

# 3. multi_eurlex file layout
i=api.dataset_info("coastalcph/multi_eurlex", files_metadata=True)
print("  multi_eurlex files:", [s.rfilename for s in (i.siblings or [])][:6])
