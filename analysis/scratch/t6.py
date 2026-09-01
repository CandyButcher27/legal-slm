import transformers, warnings, json, urllib.request
transformers.logging.set_verbosity_error(); warnings.filterwarnings("ignore")
from datasets import load_dataset
from transformers import AutoTokenizer
TOK=AutoTokenizer.from_pretrained("gpt2")
u="https://datasets-server.huggingface.co/size?dataset=ai4bharat%2Fsangraha"
rows={ (s['config'],s['split']): (s['num_rows'], s.get('estimated_num_rows') or s['num_rows'])
       for s in json.load(urllib.request.urlopen(u))['size']['splits'] }
N=60; tot=0
print(f"{'split':6s} {'naive num_rows':>15s} {'estimated_num_rows':>19s} {'tok/row':>8s} {'B tokens':>9s}")
for lg in ["hin","mar","guj"]:
    ds=load_dataset("ai4bharat/sangraha","verified",split=lg,streaming=True)
    n=t=0
    for row in ds:
        s=row.get("text") or ""
        if not s: continue
        t+=len(TOK.encode(s)); n+=1
        if n>=N: break
    avg=t/n; naive,est=rows[("verified",lg)]
    bt=est*avg/1e9; tot+=bt
    print(f"{lg:6s} {naive:>15,} {est:>19,} {avg:>8,.0f} {bt:>9.1f}")
print(f"{'TOTAL verified hi+mr+gu':45s} {tot:>18.1f}B tokens")
