"""Is NyayaAnumana-SCI really disjoint from ILDC, or just preprocessed differently?"""
import sys, io, csv, re, zlib, struct, warnings, urllib.request, urllib.parse
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore"); csv.field_size_limit(10_000_000)
import numpy as np
from huggingface_hub import get_token, HfApi
from datasets import load_dataset
exec(open("legal_minhash.py").read().split("sigs, src = []")[0].split("print(\"loading")[0])

RID="L-NLProc/NyayaAnumana-Classification-Data"
zi=next(f for f in HfApi().dataset_info(RID,files_metadata=True).siblings
        if f.rfilename=="train/binary_multi_train.zip")
blob=zip_member(RID, zi.rfilename, zi.size, "CJPE_ext_SCI_multi_wo_RoD.csv")
rows=list(csv.DictReader(io.StringIO(blob.decode("utf-8","replace"))))
del blob
ny=[r.get("text","") for r in rows if len(r.get("text",""))>400][:6000]
nyname=[r.get("filename","") for r in rows][:6000]
print("NyayaAnumana sample:", len(ny), "| sample filenames:", nyname[:3])
print("  mean chars:", int(np.mean([len(t) for t in ny])))

ds=load_dataset("jayadityagandham9/ILDC_35k_COMPLETE", split="train")
col=max(ds.column_names, key=lambda c: len(str(ds[0][c])))
print("ILDC cols:", ds.column_names, "| text col:", col)
il=[t for t in ds[col][:6000] if isinstance(t,str) and len(t)>400]
print("ILDC sample:", len(il), "| mean chars:", int(np.mean([len(t) for t in il])))

SN=np.array([signature(t) for t in ny if signature(t) is not None])
SI=np.array([signature(t) for t in il if signature(t) is not None])
print("sig arrays:", SN.shape, SI.shape)

# brute-force best-match Jaccard for 300 NyayaAnumana docs against all ILDC
best=[]
for i in range(0, min(300, len(SN))):
    j=(SN[i]==SI).mean(axis=1).max()
    best.append(j)
best=np.array(best)
for th in (0.9,0.8,0.6,0.5,0.4,0.3,0.2):
    print(f"  NyayaAnumana docs with a >= {th:.1f} Jaccard match in ILDC: {(best>=th).mean()*100:5.1f}%")
print("  median best-match Jaccard:", round(float(np.median(best)),3))
