#!/usr/bin/env python3
"""
build_corpus_v2.py — schema v1 (17 fields) for ALL tiers.

Two jobs:
  --migrate   add the 8 new fields to the existing Tier A parquet in place
              (jurisdiction, doc_type, law_era, outcome, sections,
               sections_qualified, bns_equivalent, quality_score)
  --tierbc    convert Pile of Law / HFforLegal / Open Australian / FineWeb-Edu
              from their native formats into the same schema

Tier A migration re-reads only the 9 GB of parquet, not the source archives.
Outcome labels are joined back from the NyayaAnumana zip by filename, because
v0 kept the filename inside `id` but dropped the label.
"""
from __future__ import annotations

import argparse
import ast
import csv
import glob
import io
import json
import lzma
import os
import re
import sys
import zipfile
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
csv.field_size_limit(20_000_000)

HUB = r"D:\SLM++\hf_cache\hub"
CLEAN = r"D:\SLM++\data\clean"

SCHEMA = pa.schema([
    ("id", pa.string()), ("text", pa.string()),
    ("source", pa.string()), ("subset", pa.string()), ("slice", pa.string()),
    ("jurisdiction", pa.string()), ("doc_type", pa.string()),
    ("court", pa.string()), ("year", pa.int32()), ("law_era", pa.string()),
    ("outcome", pa.string()),
    ("sections", pa.list_(pa.string())),
    ("sections_qualified", pa.list_(pa.string())),
    ("bns_equivalent", pa.list_(pa.string())),
    ("quality_score", pa.float32()),
    ("url", pa.string()), ("license", pa.string()),
])

# ---------------------------------------------------------------- extraction
ALLSEC = re.compile(r"section[s]?\s+(\d{1,3}[A-Z]{0,2})\b|article\s+(\d{1,3}[A-Z]?)\b", re.I)
# strict: section number and an Act identifier in the same clause, EITHER order
Q_AFTER = re.compile(r"section[s]?\s+(\d{1,3}[A-Z]{0,2})[^.\n]{0,34}?"
                     r"(?:IPC|I\.P\.C|Indian Penal Code|Penal Code)", re.I)
Q_BEFORE = re.compile(r"(?:IPC|Indian Penal Code)[^.\n]{0,34}?section[s]?\s+(\d{1,3}[A-Z]{0,2})", re.I)
Q_ABBREV = re.compile(r"\b(?:u/?s\.?|s\.)\s*(\d{1,3}[A-Z]{0,2})[^.\n]{0,22}?"
                      r"(?:IPC|Penal Code)", re.I)
YEAR = re.compile(r"\b(19[4-9]\d|20[0-2]\d)\b")
THIS_YEAR = 2026


def load_ipc2bns():
    d = glob.glob(os.path.join(HUB, "datasets--nandhakumarg--IPC_and_BNS_transformation",
                               "snapshots", "*"))
    if not d:
        return {}
    out = {}
    for row in csv.DictReader(io.open(os.path.join(d[0], "IPC and BNS transformation .csv"),
                                      encoding="utf-8", errors="replace")):
        try:
            r = ast.literal_eval(row["response"])
        except Exception:
            continue
        i, b = str(r.get("IPC Section", "")).strip(), str(r.get("BNS Section", "")).strip()
        if i and b:
            out[i] = b
    return out


IPC2BNS = load_ipc2bns()


def sections_of(text):
    allsec = sorted({a or ("Art." + b) for a, b in ALLSEC.findall(text)})[:40]
    q = set(Q_AFTER.findall(text)) | set(Q_BEFORE.findall(text)) | set(Q_ABBREV.findall(text))
    qual = sorted("IPC:" + s for s in q)[:40]
    bns = sorted({("BNS:REPEALED" if "repeal" in IPC2BNS[s].lower() else "BNS:" + IPC2BNS[s])
                  for s in q if s in IPC2BNS})[:40]
    return allsec, qual, bns


def year_of(text):
    m = [int(y) for y in YEAR.findall(text[:3000]) if 1940 <= int(y) <= THIS_YEAR]
    if not m:
        return None
    c = Counter(m)
    top = c.most_common(1)[0][1]
    return max(y for y, n in c.items() if n == top)


# ---------------------------------------------------------------- migrate A
SRC_META = {
    "nyayaanumana":   ("IN", "judgment",   "ipc"),
    "highcourt":      ("IN", "judgment",   "ipc"),
    "inlegalllama":   ("IN", "judgment",   "ipc"),
    "injudgements":   ("IN", "judgment",   "ipc"),
    "iltur":          ("IN", "judgment",   "ipc"),
    "tathyanyaya":    ("IN", "judgment",   "ipc"),
    "indiacode":      ("IN", "statute",    "ipc"),
    "vidhikdastaavej":("IN", "contract",   "na"),
    "ipc_bns_map":    ("IN", "commentary", "both"),
    "bns_scenarios":  ("IN", "instruction","bns"),
}


def nyaya_labels():
    d = glob.glob(os.path.join(HUB, "datasets--L-NLProc--NyayaAnumana-Classification-Data",
                               "snapshots", "*"))
    if not d:
        return {}
    out = {}
    with zipfile.ZipFile(os.path.join(d[0], "train", "binary_multi_train.zip")) as z:
        m = [i for i in z.infolist() if "daily_orders_multi.csv" in i.filename][0]
        with z.open(m) as raw:
            for row in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8",
                                                       errors="replace")):
                fn, lb = row.get("filename"), row.get("label")
                if fn and lb not in (None, ""):
                    out[fn] = "accept" if str(lb).strip() == "1" else "reject"
    return out


def migrate():
    labels = nyaya_labels()
    print(f"outcome labels available: {len(labels):,}\n")
    for f in sorted(glob.glob(os.path.join(CLEAN, "*.parquet"))):
        base = os.path.basename(f)
        src = base.split("__")[0]
        jur, dtype, era = SRC_META.get(src, (None, "other", "na"))
        tmp = f + ".tmp"
        w = None
        n = nq = nb = nout = 0
        for b in pq.ParquetFile(f).iter_batches(batch_size=2000):
            rows = []
            for r in b.to_pylist():
                t = r["text"]
                allsec, qual, bns = sections_of(t)
                fn = r["id"].split(":", 2)[-1]
                oc = labels.get(fn) if src == "nyayaanumana" else None
                yr = r.get("year")
                rows.append(dict(
                    id=r["id"], text=t, source=r["source"], subset=r["subset"],
                    slice=r["slice"], jurisdiction=jur, doc_type=dtype,
                    court=r.get("court"), year=yr,
                    law_era=("bns" if (yr or 0) >= 2024 and era == "ipc" else era),
                    outcome=oc, sections=allsec, sections_qualified=qual,
                    bns_equivalent=bns, quality_score=None,
                    url=r.get("url"), license=r["license"]))
                n += 1
                nq += bool(qual); nb += bool(bns); nout += bool(oc)
            tbl = pa.Table.from_pylist(rows, schema=SCHEMA)
            w = w or pq.ParquetWriter(tmp, SCHEMA, compression="zstd")
            w.write_table(tbl)
        if w:
            w.close()
            os.replace(tmp, f)
        print(f"  {base[:38]:40s}{n:>9,} docs | qualified {100*nq/max(1,n):5.1f}% "
              f"| bns {100*nb/max(1,n):5.1f}% | outcome {nout:,}")


# ---------------------------------------------------------------- tier B/C
def snap(repo):
    d = glob.glob(os.path.join(HUB, "datasets--" + repo.replace("/", "--"), "snapshots", "*"))
    return d[0] if d else None


POL_JUR = {"uscode": "US", "us_bills": "US", "cfr": "US", "state_code": "US",
           "courtlisteneropinions": "US", "eurlex": "EU", "echr": "EU",
           "canadian_decisions": "CA", "constitutions": "WORLD"}
POL_TYPE = {"uscode": "statute", "us_bills": "bill", "cfr": "statute",
            "state_code": "statute", "courtlisteneropinions": "judgment",
            "eurlex": "statute", "echr": "judgment",
            "canadian_decisions": "judgment", "constitutions": "statute"}
AU_TYPE = {"decision": "judgment", "primary_legislation": "statute",
           "secondary_legislation": "statute", "bill": "bill"}


def row(**kw):
    base = dict(court=None, year=None, law_era="na", outcome=None,
                sections=[], sections_qualified=[], bns_equivalent=[],
                quality_score=None, url=None, license="see card")
    base.update(kw)
    return base


def tier_bc(cap_tokens):
    """cap_tokens: rough per-source ceiling, chars/4.4."""
    cap = cap_tokens * 4.4
    jobs = []

    r = snap("pile-of-law/pile-of-law")
    if r:
        for f in sorted(glob.glob(os.path.join(r, "data", "*.xz"))):
            sub = re.sub(r"^train\.|\.jsonl\.xz$", "", os.path.basename(f))
            stem = re.sub(r"\.\d+$", "", sub)
            jobs.append(("pile_of_law", sub, f, "xz", stem))

    r = snap("umarbutler/open-australian-legal-corpus")
    if r:
        jobs.append(("open_australian", "corpus",
                     os.path.join(r, "corpus.jsonl"), "jsonl", None))

    r = snap("HFforLegal/case-law")
    if r:
        for f in sorted(glob.glob(os.path.join(r, "**", "*.arrow"), recursive=True)):
            jobs.append(("hfforlegal", "us", f, "arrow", None))

    r = snap("HuggingFaceFW/fineweb-edu")
    if r:
        for f in sorted(glob.glob(os.path.join(r, "**", "*.parquet"), recursive=True)):
            jobs.append(("fineweb_edu", "sample-10BT", f, "parquet", None))

    got = Counter()
    writers = {}
    for source, sub, path, kind, stem in jobs:
        if got[source] >= cap:
            continue
        out = os.path.join(CLEAN, f"{source}__{sub}.parquet")
        buf = []
        for rec in _read(path, kind):
            t = (rec.get("text") or rec.get("document") or "").strip()
            if len(t) < 400:
                continue
            # Pile of Law uscode/state_code records are entire legal codes
            # (~1.1M tokens each). The plan says split, not drop.
            for t in _split(t):
                if source == "pile_of_law":
                    d = row(id=f"pile_of_law:{sub}:{len(buf)}", text=t, source=source,
                            subset=sub, slice="global_legal",
                            jurisdiction=POL_JUR.get(stem, "US"),
                            doc_type=POL_TYPE.get(stem, "statute"), url=rec.get("url"))
                elif source == "open_australian":
                    d = row(id=f"open_australian:{rec.get('jurisdiction','au')}:{len(buf)}",
                            text=t, source=source, subset=rec.get("jurisdiction") or "au",
                            slice="global_legal", jurisdiction="AU",
                            doc_type=AU_TYPE.get(rec.get("type"), "other"), url=rec.get("url"))
                elif source == "hfforlegal":
                    d = row(id=f"hfforlegal:us:{len(buf)}", text=t, source=source, subset="us",
                            slice="global_legal", jurisdiction="US", doc_type="judgment",
                            court=rec.get("issuer"), url=None)
                else:
                    d = row(id=f"fineweb_edu:s10BT:{str(rec.get('id',''))[:20]}", text=t,
                            source=source, subset="sample-10BT", slice="general",
                            jurisdiction=None, doc_type="web",
                            quality_score=float(rec.get("int_score") or 0),
                            url=rec.get("url"), license="ODC-By")
                buf.append(d)
                got[source] += len(t)
                if _bufchars(buf) > 120_000_000 or len(buf) >= 4000:
                    _flush(writers, out, buf); buf = []
                if got[source] >= cap:
                    break
        if buf:
            _flush(writers, out, buf)
    for w in writers.values():
        w.close()
    for s, c in got.items():
        print(f"  {s:20s}{c/1e9:7.2f} GB chars  ~{c/4.4/1e6:8.1f}M tokens")


MAX_DOC_CHARS = 400_000          # ~90k words; plan says split, not drop


def _split(t):
    """Yield chunks of at most MAX_DOC_CHARS, preferring paragraph breaks."""
    if len(t) <= MAX_DOC_CHARS:
        yield t
        return
    i = 0
    while i < len(t):
        j = min(i + MAX_DOC_CHARS, len(t))
        if j < len(t):
            k = t.rfind("\n\n", i + MAX_DOC_CHARS // 2, j)
            if k > i:
                j = k
        yield t[i:j]
        i = j


def _bufchars(buf):
    return sum(len(d["text"]) for d in buf)


def _flush(writers, out, buf):
    t = pa.Table.from_pylist(buf, schema=SCHEMA)
    if out not in writers:
        writers[out] = pq.ParquetWriter(out, SCHEMA, compression="zstd")
    writers[out].write_table(t)


def _read(path, kind):
    if kind == "xz":
        with lzma.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    yield json.loads(line)
                except Exception:
                    pass
    elif kind == "jsonl":
        with io.open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    yield json.loads(line)
                except Exception:
                    pass
    elif kind == "arrow":
        with pa.memory_map(path, "rb") as src:
            for b in pa.ipc.open_stream(src):
                yield from b.to_pylist()
    else:
        for b in pq.ParquetFile(path).iter_batches(batch_size=1000):
            yield from b.to_pylist()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--migrate", action="store_true")
    ap.add_argument("--tierbc", action="store_true")
    ap.add_argument("--cap-tokens", type=int, default=3_000_000_000)
    a = ap.parse_args()
    if a.migrate:
        print("[5.1] migrating Tier A to schema v1 (17 fields)\n")
        migrate()
    if a.tierbc:
        print(f"\n[5.1] converting Tier B/C  (cap {a.cap_tokens/1e9:.1f}B tokens/source)\n")
        tier_bc(a.cap_tokens)
