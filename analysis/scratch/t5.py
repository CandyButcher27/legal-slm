import transformers, warnings
transformers.logging.set_verbosity_error(); warnings.filterwarnings("ignore")
from datasets import load_dataset
from transformers import AutoTokenizer
TOK=AutoTokenizer.from_pretrained("gpt2")
N=120
def probe(rid,cfg,split,field,label):
    try:
        ds=load_dataset(rid,cfg,split=split,streaming=True)
        n=t=b=0
        for row in ds:
            txt=row.get(field) or ""
            if not isinstance(txt,str) or not txt: continue
            t+=len(TOK.encode(txt)); b+=len(txt.encode("utf-8")); n+=1
            if n>=N: break
        print(f"{label}: n={n} avg_tok/row={t/n:,.0f} avg_bytes/row={b/n:,.0f} BYTES PER TOKEN={b/t:.2f}")
    except Exception as e:
        print(f"{label}: FAILED {type(e).__name__} {str(e)[:120]}")
probe("ai4bharat/sangraha","verified","hin","text","sangraha hin")
probe("MedRAG/pubmed",None,"train","content","MedRAG/pubmed")
