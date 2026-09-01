import sys,os,glob,json,random,io
from collections import Counter,defaultdict
sys.path.insert(0,r"D:\SLM++"); sys.stdout.reconfigure(encoding="utf-8",errors="replace")
import pyarrow.parquet as pq
from filter_corpus import MIN_WORDS,DEFAULT_MIN,MAX_WORDS,MIN_ALPHA,MIN_UNIQ_LINES,WORDLEN,CLEAN

def cheap(text,sl):
    w=text.split(); n=len(w)
    if n<MIN_WORDS.get(sl,DEFAULT_MIN): return "short"
    if n>MAX_WORDS: return "long"
    if sum(c.isalpha() for c in text)/max(len(text),1)<MIN_ALPHA: return "alpha"
    L=[l for l in text.splitlines() if l.strip()]
    if L and len(set(L))/len(L)<MIN_UNIQ_LINES: return "duplines"
    m=sum(map(len,w))/n
    if not (WORDLEN[0]<=m<=WORDLEN[1]): return "wordlen"
    return None

FOCUS=("highcourt","open_australian","eurlex__","cfr","vidhik","courtlisteneropinions.0","indiacode","nyayaanumana","us_bills","state_code")
CAP=int(sys.argv[1]); KEEP=8; rnd=random.Random(7)
S=defaultdict(list); D=Counter(); C=Counter()
COLS=["id","text","slice","doc_type","court","year"]
def rec(r,w,n):
    d={k:r[k] for k in ("id","slice","doc_type","court","year")}
    d.update(words=w,chars=n,text=r["text"][:1600]); return d
for f in sorted(glob.glob(os.path.join(CLEAN,"*.parquet"))):
    b_=os.path.basename(f)
    if not any(x in b_ for x in FOCUS): continue
    src=b_.split("__")[0]; nn=0
    for b in pq.ParquetFile(f).iter_batches(batch_size=500,columns=COLS):
        for r in b.to_pylist():
            nn+=1; t=r["text"]; bad=cheap(t,r["slice"])
            if not bad: continue
            k=(src,bad); D[k]+=1; C[k]+=len(t)
            if len(S[k])<KEEP: S[k].append(rec(r,len(t.split()),len(t)))
            elif rnd.random()<0.02: S[k][rnd.randrange(KEEP)]=rec(r,len(t.split()),len(t))
        if nn>=CAP: break
    print(f"  {src:22s}{nn:>7,} scanned",flush=True)
json.dump({f"{s}|{r}":v for (s,r),v in S.items()},io.open(r"D:\SLM++\data\drop_samples.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
print(f"\n{'source':20s}{'reason':10s}{'n':>8}{'mean words':>12}")
for (s,r),d in sorted(D.items(),key=lambda x:-x[1]):
    print(f"{s[:18]:20s}{r:10s}{d:>8,}{C[(s,r)]/d/6:>12,.0f}")
