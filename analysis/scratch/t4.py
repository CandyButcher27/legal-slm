from huggingface_hub import HfApi
api=HfApi()
cands=["MedRAG/pubmed","pmc/open_access","TomTBT/pmc_open_access_section",
       "armanc/pubmed-rct20k","katielink/pubmed_abstracts","ncbi/MedCPT"]
for rid in cands:
    try:
        i=api.dataset_info(rid, files_metadata=True)
        sib=i.siblings or []
        exts={}
        for s in sib:
            e=s.rfilename.rsplit(".",1)[-1] if "." in s.rfilename else "-"
            exts[e]=exts.get(e,0)+1
        tot=sum((s.size or 0) for s in sib)
        script = any(s.rfilename.endswith(".py") for s in sib)
        print(f"{rid:35s} files={len(sib):5d} size={tot/1e9:8.2f}GB script={script} exts={dict(list(exts.items())[:5])}")
    except Exception as e:
        print(f"{rid:35s} ERR {type(e).__name__}: {str(e)[:80]}")
