import sys, warnings, transformers
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
transformers.logging.set_verbosity_error(); warnings.filterwarnings("ignore")
from datasets import load_dataset, get_dataset_config_names, get_dataset_split_names
from transformers import AutoTokenizer
TOK=AutoTokenizer.from_pretrained("openai-community/gpt2")

def meas(rid,cfg,split,n=100):
    try:
        ds=load_dataset(rid,cfg,split=split,streaming=True)
    except Exception as e:
        print(f"    [{cfg}/{split}] FAIL {type(e).__name__}: {str(e)[:70]}"); return
    rows=toks=0; keys=None
    for r in ds:
        if keys is None: keys=list(r.keys())
        t=max((v for v in r.values() if isinstance(v,str)), key=len, default="")
        if not t or len(t)<50: continue
        toks+=len(TOK.encode(t,add_special_tokens=False)); rows+=1
        if rows>=n: break
    if rows: print(f"    [{cfg}/{split}] {toks/rows:>9,.0f} tok/row over {rows} | keys={keys[:5]}")
    else:    print(f"    [{cfg}/{split}] no long text | keys={keys}")

print("=== IL-TUR configs ===")
try:
    cfgs=get_dataset_config_names("Exploration-Lab/IL-TUR")
    print("  configs:", cfgs)
    for c in cfgs:
        try: sp=get_dataset_split_names("Exploration-Lab/IL-TUR", c)
        except Exception as e: print(f"    {c}: splits err {str(e)[:50]}"); continue
        print(f"  {c}: splits={sp}")
        tr=[s for s in sp if "train" in s]
        if tr: meas("Exploration-Lab/IL-TUR", c, tr[0])
except Exception as e: print("  FAIL", str(e)[:150])

print("\n=== InJudgements ===")
meas("opennyaiorg/InJudgements_dataset", None, "train")
