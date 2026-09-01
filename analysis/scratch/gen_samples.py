"""Produce one fully-populated schema v1 row per source, from real data."""
import ast, csv, glob, io, json, lzma, os, re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
csv.field_size_limit(20_000_000)
import pyarrow.parquet as pq

HUB = r"D:\SLM++\hf_cache\hub"
def snap(r):
    d = glob.glob(os.path.join(HUB, "datasets--" + r.replace("/", "--"), "snapshots", "*"))
    return d[0] if d else None

# ---- IPC -> BNS lookup
mp = snap("nandhakumarg/IPC_and_BNS_transformation")
IPC2BNS = {}
for row in csv.DictReader(io.open(os.path.join(mp, "IPC and BNS transformation .csv"),
                                  encoding="utf-8", errors="replace")):
    try:
        d = ast.literal_eval(row["response"])
        IPC2BNS[str(d.get("IPC Section", "")).strip()] = str(d.get("BNS Section", "")).strip()
    except Exception:
        pass

NAMED = re.compile(r"section[s]?\s+(\d{1,3}[A-Z]{0,2})[^.\n]{0,30}?"
                   r"(?:IPC|Indian Penal Code)", re.I)
ALL = re.compile(r"section[s]?\s+(\d{1,3}[A-Z]{0,2})\b|article\s+(\d{1,3}[A-Z]?)", re.I)
YEAR = re.compile(r"\b(19[4-9]\d|20[0-2]\d)\b")

def secs(t):
    a = sorted({x or ("Art." + y) for x, y in ALL.findall(t)})[:6]
    q = sorted({"IPC:" + s for s in set(NAMED.findall(t))})[:6]
    b = sorted({("BNS:REPEALED" if "repeal" in IPC2BNS[s.split(":")[1]].lower()
                 else "BNS:" + IPC2BNS[s.split(":")[1]])
                for s in q if s.split(":")[1] in IPC2BNS})[:6]
    return a, q, b

def year_of(t):
    from collections import Counter
    m = [int(y) for y in YEAR.findall(t[:3000]) if 1940 <= int(y) <= 2026]
    if not m: return None
    c = Counter(m); top = c.most_common(1)[0][1]
    return max(y for y, n in c.items() if n == top)

rows = []

# 1) Indian judgment with a BNS mapping
labels = {}
r = snap("L-NLProc/NyayaAnumana-Classification-Data")
import zipfile
with zipfile.ZipFile(os.path.join(r, "train", "binary_multi_train.zip")) as z:
    m = [i for i in z.infolist() if "daily_orders_multi.csv" in i.filename][0]
    with z.open(m) as raw:
        for x in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", errors="replace")):
            t = x.get("text", "")
            a, q, b = secs(t)
            if len(b) >= 2 and 3000 < len(t) < 30000:
                rows.append(dict(
                    id=f"nyayaanumana:all_courts:{x['filename']}", text=t,
                    source="nyayaanumana", subset="all_courts", slice="indian_legal",
                    jurisdiction="IN", doc_type="judgment", court=None,
                    year=year_of(t), law_era="ipc", sections=a, sections_qualified=q,
                    bns_equivalent=b, outcome=("accept" if x.get("label") == "1" else "reject"),
                    quality_score=None, url=None, license="research (see card)"))
                break

# 2) InJudgements - has real court + url
r = snap("opennyaiorg/InJudgements_dataset")
for b_ in pq.ParquetFile(sorted(glob.glob(os.path.join(r, "data", "*.parquet")))[0]) \
        .iter_batches(batch_size=40):
    for x in b_.to_pylist():
        t = x.get("Text", "")
        if 3000 < len(t) < 30000:
            a, q, bb = secs(t)
            rows.append(dict(
                id="injudgements:kanoon:0", text=t, source="injudgements",
                subset="kanoon", slice="indian_legal", jurisdiction="IN",
                doc_type="judgment",
                court=x.get("Court_Name_Normalized") or x.get("Court_Name"),
                year=year_of(t), law_era="ipc", sections=a, sections_qualified=q,
                bns_equivalent=bb, outcome=None, quality_score=None,
                url=x.get("Doc_url"), license="see card"))
            break
    break

# 3) India Code statute
r = snap("sukantan/nyaya-acts")
for b_ in pq.ParquetFile(sorted(glob.glob(os.path.join(r, "data", "*.parquet")))[0]) \
        .iter_batches(batch_size=60):
    for x in b_.to_pylist():
        sc = x.get("section_content") or ""
        if len(sc) > 800:
            t = f"{x.get('act_short_title','')}\n{x.get('section_title','')}\n{sc}"
            a, q, bb = secs(t)
            rows.append(dict(
                id=f"indiacode:central_acts:{x.get('section_number')}", text=t,
                source="indiacode", subset="central_acts", slice="statutes",
                jurisdiction="IN", doc_type="statute", court=None, year=year_of(t),
                law_era="ipc", sections=a, sections_qualified=q, bns_equivalent=bb,
                outcome=None, quality_score=None, url=x.get("section_href"),
                license="public domain (India Code)"))
            break
    break

# 4) Pile of Law - global legal
r = snap("pile-of-law/pile-of-law")
f = [p for p in sorted(glob.glob(os.path.join(r, "data", "*.xz"))) if "uscode" in p]
if f:
    with lzma.open(f[0], "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            rec = json.loads(line)
            t = rec.get("text", "")
            if 2000 < len(t) < 20000:
                rows.append(dict(
                    id="pile_of_law:uscode:0", text=t, source="pile_of_law",
                    subset="uscode", slice="global_legal", jurisdiction="US",
                    doc_type="statute", court=None, year=None, law_era="na",
                    sections=[], sections_qualified=[], bns_equivalent=[],
                    outcome=None, quality_score=None, url=rec.get("url"),
                    license="see card"))
                break

# 5) Open Australian
r = snap("umarbutler/open-australian-legal-corpus")
with io.open(os.path.join(r, "corpus.jsonl"), encoding="utf-8", errors="replace") as fh:
    for line in fh:
        rec = json.loads(line)
        t = rec.get("text", "")
        if 2000 < len(t) < 20000:
            rows.append(dict(
                id="open_australian:decision:0", text=t, source="open_australian",
                subset=rec.get("jurisdiction"), slice="global_legal",
                jurisdiction="AU",
                doc_type={"decision": "judgment", "primary_legislation": "statute",
                          "secondary_legislation": "statute",
                          "bill": "bill"}.get(rec.get("type"), "other"),
                court=None, year=None, law_era="na", sections=[],
                sections_qualified=[], bns_equivalent=[], outcome=None,
                quality_score=None, url=rec.get("url"), license="see card"))
            break

# 6) FineWeb-Edu
r = snap("HuggingFaceFW/fineweb-edu")
f = sorted(glob.glob(os.path.join(r, "**", "*.parquet"), recursive=True))[0]
for b_ in pq.ParquetFile(f).iter_batches(batch_size=60):
    for x in b_.to_pylist():
        t = x.get("text", "")
        if 1500 < len(t) < 12000:
            rows.append(dict(
                id=f"fineweb_edu:sample10BT:{x.get('id','0')[:18]}", text=t,
                source="fineweb_edu", subset="sample-10BT", slice="general",
                jurisdiction=None, doc_type="web", court=None, year=None,
                law_era="na", sections=[], sections_qualified=[],
                bns_equivalent=[], outcome=None,
                quality_score=float(x.get("int_score") or 0), url=x.get("url"),
                license="ODC-By"))
            break
    break

# 7) generated augmentation row
d302 = next(d for d in
            [ast.literal_eval(r_["response"]) for r_ in
             csv.DictReader(io.open(os.path.join(mp, "IPC and BNS transformation .csv"),
                                    encoding="utf-8", errors="replace"))
             if r_.get("response", "").startswith("{")]
            if str(d.get("IPC Section", "")).strip() == "302")
aug = (f"Section 302 of the Indian Penal Code, 1860 "
       f"({d302.get('IPC Heading')}) corresponds to Section "
       f"{d302.get('BNS Section')} of the Bharatiya Nyaya Sanhita, 2023 "
       f"({d302.get('BNS Heading')}).\n\n"
       + " ".join(str(d302.get("BNS description", "")).split())[:600])
rows.append(dict(id="aug_ipc_bns:mapping:302", text=aug, source="aug_ipc_bns",
                 subset="mapping", slice="posttrain", jurisdiction="IN",
                 doc_type="commentary", court=None, year=2023, law_era="both",
                 sections=["302"], sections_qualified=["IPC:302"],
                 bns_equivalent=["BNS:103"], outcome=None, quality_score=None,
                 url=None, license="see card"))

json.dump(rows, io.open("schema_samples.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(f"generated {len(rows)} fully-populated rows")
for r_ in rows:
    print(f"  {r_['slice']:14s} {r_['source']:18s} {len(r_['text']):>7,} chars  "
          f"secq={len(r_['sections_qualified'])} bns={len(r_['bns_equivalent'])}")
