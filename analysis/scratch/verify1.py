"""Rule out the stride confound: full-shingle Jaccard, no sampling."""
import sys, io, csv, re, zlib, warnings
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore"); csv.field_size_limit(10_000_000)
import numpy as np
from huggingface_hub import HfApi
from datasets import load_dataset
exec(open("legal_minhash.py").read().split("sigs, src = []")[0].split('print("loading')[0])

RID="L-NLProc/NyayaAnumana-Classification-Data"
zi=next(f for f in HfApi().dataset_info(RID,files_metadata=True).siblings
        if f.rfilename=="train/binary_multi_train.zip")
rows=list(csv.DictReader(io.StringIO(
    zip_member(RID, zi.rfilename, zi.size, "CJPE_ext_SCI_multi_wo_RoD.csv").decode("utf-8","replace"))))
ny=[(r.get("filename",""), r.get("text","")) for r in rows if len(r.get("text",""))>400]
print("NyayaAnumana ids sample:", [n for n,_ in ny[:5]])

ds=load_dataset("jayadityagandham9/ILDC_35k_COMPLETE", split="train")
print("ILDC id sample:", ds["id"][:5])
il=[(str(i), t) for i,t in zip(ds["id"], ds["text"]) if isinstance(t,str) and len(t)>400]

# --- (a) ID intersection
nyids={n for n,_ in ny}; ilids={i for i,_ in il}
print(f"\nID sets: Nyaya {len(nyids):,} | ILDC {len(ilids):,} | exact id intersection {len(nyids&ilids):,}")

# --- (b) FULL-shingle Jaccard (no striding) on 150 docs vs 1500 docs
def full_shingles(t, cap=20000):
    w=re.sub(r"\s+"," ",t.strip().lower()).split()
    return {zlib.crc32(" ".join(w[i:i+5]).encode()) for i in range(min(len(w)-4, cap))}

NY=[full_shingles(t) for _,t in ny[:150]]
IL=[full_shingles(t) for _,t in il[:1500]]
best=[]
for a in NY:
    b=max((len(a&c)/len(a|c)) for c in IL) if IL else 0
    best.append(b)
best=np.array(best)
print(f"\nFULL-shingle best-match Jaccard (150 Nyaya vs 1500 ILDC):")
print(f"  median {np.median(best):.3f} | max {best.max():.3f} | >=0.5: {(best>=0.5).mean()*100:.1f}%  >=0.2: {(best>=0.2).mean()*100:.1f}%")

# --- (c) containment: is Nyaya text a SUBSET of an ILDC doc?
cont=[]
for a in NY:
    c=max((len(a&d)/len(a)) for d in IL) if IL else 0
    cont.append(c)
cont=np.array(cont)
print(f"\nCONTAINMENT (Nyaya shingles found inside some ILDC doc):")
print(f"  median {np.median(cont):.3f} | max {cont.max():.3f} | >=0.8: {(cont>=0.8).mean()*100:.1f}%  >=0.5: {(cont>=0.5).mean()*100:.1f}%")
