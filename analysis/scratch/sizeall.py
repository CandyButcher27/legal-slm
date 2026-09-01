"""Size every dataset in the Legal_SLM_Plan catalogue that we have not checked."""
import json
import urllib.parse
import urllib.request

from huggingface_hub import HfApi

api = HfApi()
REPOS = [
    # Tier A - Indian legal
    "L-NLProc/NyayaAnumana-Classification-Data",
    "L-NLProc/NyayaAnumana-Explanation-Data",
    "L-NLProc/InLegalLlama-training-data",
    "L-NLProc/PredEx",
    "L-NLProc/TathyaNyaya-and-FactLegalLlama-NyayaFacts-Datasets",
    "L-NLProc/TathyaNyaya-and-FactLegalLlama-NyayaScrape-Datasets",
    "L-NLProc/LegalSeg_CSV",
    "L-NLProc/VidhikDastaavej",
    "Exploration-Lab/IL-TUR",
    "opennyaiorg/InJudgements_dataset",
    "opennyaiorg/aalap_instruction_dataset",
    "opennyaiorg/InLegalNER",
    # Tier B - global legal
    "free-law/Caselaw_Access_Project",
    "TeraflopAI/Caselaw_Access_Project",
    "pile-of-law/pile-of-law",
    "coastalcph/multi_eurlex",
    "umarbutler/open-australian-legal-corpus",
    # Tier C - general text
    "HuggingFaceTB/smollm-corpus",
    "HuggingFaceFW/fineweb-edu",
    "HuggingFaceTB/cosmopedia",
    "wikimedia/wikipedia",
    # Tier D - eval / SFT
    "nguha/legalbench",
    "coastalcph/lex_glue",
    "cais/mmlu",
    "HuggingFaceTB/smoltalk",
]

OPAQUE = (".pdf", ".tar", ".zip", ".gz", ".7z", ".jpg", ".png", ".tif")


def server_size(rid):
    url = ("https://datasets-server.huggingface.co/size?dataset="
           + urllib.parse.quote(rid, safe=""))
    try:
        d = json.load(urllib.request.urlopen(url, timeout=60))
    except Exception as e:
        return None, f"server {type(e).__name__}"
    if "error" in d:
        return None, d["error"][:40]
    rows = mem = 0
    for s in d["size"]["splits"]:
        rows += s.get("estimated_num_rows") or s["num_rows"]
        mem += s["num_bytes_memory"]
    return (rows, mem, d.get("partial")), None


print(f"{'repo':56s}{'disk GB':>9s}{'rows':>13s}{'uncomp GB':>11s}{'part':>6s}  note")
for rid in REPOS:
    disk = gated = None
    note = ""
    try:
        info = api.dataset_info(rid, files_metadata=True)
        sib = info.siblings or []
        disk = sum(f.size or 0 for f in sib)
        if any(f.rfilename.lower().endswith(OPAQUE) for f in sib):
            op = sum(f.size or 0 for f in sib if f.rfilename.lower().endswith(OPAQUE))
            if op > disk * 0.5:
                note = "OPAQUE(pdf/archive)"
        if getattr(info, "gated", None):
            note = (note + " GATED").strip()
    except Exception as e:
        print(f"{rid:56s}{'-':>9s}{'-':>13s}{'-':>11s}{'-':>6s}  "
              f"INACCESSIBLE ({type(e).__name__})")
        continue

    res, err = server_size(rid)
    if res:
        rows, mem, partial = res
        print(f"{rid:56s}{disk/1e9:>9.2f}{rows:>13,}{mem/1e9:>11.2f}"
              f"{str(bool(partial)):>6s}  {note}")
    else:
        print(f"{rid:56s}{disk/1e9:>9.2f}{'?':>13s}{'?':>11s}{'-':>6s}  {note} [{err}]")
