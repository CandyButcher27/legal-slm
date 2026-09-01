import warnings, transformers
transformers.logging.set_verbosity_error(); warnings.filterwarnings("ignore")
from datasets import load_dataset
from transformers import AutoTokenizer
TOK=AutoTokenizer.from_pretrained("openai-community/gpt2")
for lg in ("eng",):
    ds=load_dataset("ai4bharat/sangraha","verified",split=lg,streaming=True)
    n=t=b=0
    for r in ds:
        s=r.get("text") or ""
        if not s: continue
        t+=len(TOK.encode(s,add_special_tokens=False)); b+=len(s.encode()); n+=1
        if n>=150: break
    print(f"sangraha verified/{lg}: n={n} avg_tok/row={t/n:,.0f} bytes/token={b/t:.2f}")
    print(f"  => 15,020,563 rows x {t/n:,.0f} = {15020563*(t/n)/1e9:.1f}B tokens")
