#!/usr/bin/env python3
"""
enrich_court.py — stage 5.7, court level, canonical court name, and case key.

Reads data/dedup/*.parquet, writes data/enriched/*.parquet. Input untouched.
Adds three fields to the schema:

    court_level   supreme | high | unknown     <- the structural token
    court         canonical court name         <- metadata, overwrites in place
    case_key      TYPE|NUMBER|YEAR from the caption

WHY THIS EXISTS. The `court` field is populated on only two sources —
injudgements and hfforlegal, 100% each, ~0% everywhere else — so a
<COURT_*> structural token built from the schema alone would be absent from
about 95% of documents and would teach the model almost nothing. The
information is in the corpus, just not in the column: extracting it takes
Indian-source coverage to a measured 92.3%.

THREE ROUTES, IN PRIORITY ORDER. None is sufficient alone:

    existing court field   injudgements, hfforlegal        100%
    id prefix              nyayaanumana                    100%
    caption closed-list    highcourt 92.9%, iltur 55.2%, inlegalllama 36.6%

A CLOSED LIST, NOT AN OPEN PATTERN. A general "HIGH COURT OF <name>" regex
scored 12.5% on the High Court set and produced garbage such as "Gujarat At
Ahmedabad First A", because stage 5.1 collapsed the whitespace the pattern
relied on as a delimiter. Matching against the ~25 named Indian High Courts
scored 92.9% on the same text. There is a small fixed set of courts; exploit it.

CANONICALISATION IS NOT OPTIONAL. The corpus carries Orissa/Odisha,
Gauhati/Guwahati, Punjab & Haryana / Punjab and Haryana, and NyayaAnumana's own
id prefix misspells Gauhati as "Guahati". Without a canonical map these become
separate tokens splitting one court's data.

NO TRIBUNAL HEURISTIC. An earlier pass matched TRIBUNAL|COMMISSION anywhere in
the opening and reported 3,685 tribunal documents in InLegalLlama; those are
Supreme Court and High Court judgments *about* tribunal decisions. Matching a
mention is not identifying the issuing court, and a wrong label is worse than
`unknown`.

    python run_stage.py 5.7 enrich_court.py -- --src data/dedup
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SRC = r"D:\SLM++\data\dedup"
OUT = r"D:\SLM++\data\enriched"

HIGH_COURTS = [
    "Allahabad", "Andhra Pradesh", "Bombay", "Calcutta", "Chhattisgarh",
    "Delhi", "Gauhati", "Guwahati", "Guahati", "Gujarat", "Himachal Pradesh",
    "Jammu and Kashmir", "Jammu & Kashmir", "Jharkhand", "Karnataka", "Kerala",
    "Madhya Pradesh", "Madras", "Manipur", "Meghalaya", "Orissa", "Odisha",
    "Patna", "Punjab and Haryana", "Punjab & Haryana", "Rajasthan", "Sikkim",
    "Telangana", "Tripura", "Uttarakhand", "Uttaranchal",
    # variants observed in NyayaAnumana id prefixes and Indian Kanoon court
    # names; without these they fell through to `unknown` or worse
    "Punjab-Haryana", "Punjab", "Haryana", "Andhra", "Chattisgarh",
    "Himachal", "Uttar Pradesh", "Bombay at Goa", "Kolkata",
]
CANON = {
    "Guwahati": "Gauhati", "Guahati": "Gauhati",
    "Odisha": "Orissa",
    "Jammu & Kashmir": "Jammu and Kashmir",
    "Punjab & Haryana": "Punjab and Haryana",
    "Uttaranchal": "Uttarakhand",
    "Mp": "Madhya Pradesh", "Kolkata": "Calcutta", "Bangalore": "Karnataka",
    "Mumbai": "Bombay", "Chennai": "Madras", "Cuttack": "Orissa",
    "Ahmedabad": "Gujarat", "Jammu": "Jammu and Kashmir",
    "Punjab-Haryana": "Punjab and Haryana", "Punjab": "Punjab and Haryana",
    "Haryana": "Punjab and Haryana", "Andhra": "Andhra Pradesh",
    "Chattisgarh": "Chhattisgarh", "Himachal": "Himachal Pradesh",
    "Uttar Pradesh": "Allahabad", "Bombay at Goa": "Bombay",
    # NyayaAnumana id prefixes, as spelled in the data
    "Gujarati": "Gujarat", "Punjab Harayana": "Punjab and Haryana",
    "Karnataka": "Karnataka", "Bomhc": "Bombay",
    "Chattishc": "Chhattisgarh", "Jodhpur": "Rajasthan",
}
_alt = "|".join(re.escape(h) for h in HIGH_COURTS)
HC_AFTER = re.compile(r"HIGH\s+COURT\b.{0,60}?\b(" + _alt + r")\b", re.I | re.S)
HC_BEFORE = re.compile(r"\b(" + _alt + r")\b.{0,40}?\bHIGH\s+COURT\b", re.I | re.S)
SC_RE = re.compile(r"SUPREME\s+COURT\s+OF\s+INDIA", re.I)
ID_PREFIX = re.compile(r"(SupremeCourt|[A-Z][A-Za-z]+)_")
CAPTION = re.compile(
    r"([A-Z][A-Za-z\.\(\)\-\s]{2,45}?)\s*(?:No|NO|Nos)\.?\s*[:\s]*"
    r"(\d{1,6})\s*(?:of|OF|/)\s*(\d{4})")

HEAD = 1500          # captions live at the very start; scanning more adds noise


def canon(name: str) -> str:
    n = re.sub(r"\s+", " ", name).strip().title()
    n = n.replace(" And ", " and ").replace(" Of ", " of ")
    return CANON.get(n, n)


# Only these document types can have an issuing court. Without this gate the
# caption matcher assigns courts to statutes, because Acts frequently mention
# "the High Court of Delhi" in their own text — 231 India Code sections were
# labelled that way on the first smoke test. Same failure as the tribunal
# heuristic: a mention is not the issuing court.
COURT_BEARING = {"judgment"}

# Used only for court strings that are NOT NyayaAnumana ids — those go through
# level_from_id, which reads the id structure and needs no name hints. These
# hints are a fallback for free-text court fields from other sources.
TRIBUNAL_HINTS = ("tribunal", "appellate", "income", "customs", "custom",
                  "consumer", "central", "cegat", "cestat", "nclat", "nclt",
                  "sat", "forum", "commission", "authority", "board")

_HC_WORD = [(h, re.compile(r"\b" + re.escape(h) + r"\b", re.I))
            for h in HIGH_COURTS]


_TRAIL = re.compile(r"_\d+_\d+(\(\d+\))?$")
_HC_TOK = re.compile(r"(?:^|_)HC(?:_|$)", re.I)
_HC_WORDS = re.compile(r"High_Court", re.I)


def level_from_id(tail: str):
    """Classify a NyayaAnumana id. Returns (level, name) or (None, None).

    THE ID STRUCTURE IS THE SIGNAL, not the prefix's resemblance to a court
    name. Across 577,528 documents there are 56 distinct id shapes and the
    pattern is unambiguous: `<Court>_HC_<year>_<n>` is a High Court,
    `SupremeCourt_<year>_<n>` is the Supreme Court, and the rest name a
    tribunal outright — Income_Tax_Appellate 55,999, Consumer_Disputes 35,714,
    Custom_Excise_and_Gold 23,541.

    Reading the prefix as a name got this wrong twice. Treating every non-
    "SupremeCourt" prefix as a High Court promoted 139k tribunal rulings; then
    filtering those by name sent `Gujarati_HC` — 27,097 genuine Gujarat High
    Court judgments — to `unknown`, because "Gujarati" looks like a language.
    The `_HC` token settles it without guessing.
    """
    shape = _TRAIL.sub("", tail)
    if not shape:
        return None, None
    if re.search(r"supreme", shape, re.I):
        return "supreme", "Supreme Court"
    if re.search(r"District_Court", shape, re.I):
        return "district", canon(shape.split("_District_Court")[0]
                                 .replace("_", " ")) + " District Court"
    if _HC_TOK.search(shape) or _HC_WORDS.search(shape):
        head = re.split(r"_HC|_High_Court", shape, flags=re.I)[0]
        return "high", canon(head.replace("_", " "))
    return "tribunal", canon(shape.replace("_", " "))


def level_from_name(name: str):
    """Map any raw court string to (court_level, canonical name).

    Substring matching on word boundaries, not equality. The first version
    compared the whole field against the closed list, so Indian Kanoon's
    "Delhi High Court" and "Calcutta High Court" failed to match the list entry
    "Delhi" and fell through to `unknown` — 6,129 of injudgements' 9,561
    documents. The word boundary matters too: it stops "Gujarati", a language
    tag, from matching the court "Gujarat".
    """
    if not name:
        return "unknown", None
    s = str(name)
    if re.search(r"supreme", s, re.I):
        return "supreme", "Supreme Court"
    if re.search(r"district", s, re.I):
        return "district", canon(s)
    for raw, rx in _HC_WORD:
        if rx.search(s):
            return "high", canon(raw)
    if any(t in s.lower() for t in TRIBUNAL_HINTS):
        return "tribunal", canon(s)
    return "unknown", canon(s)


def court_of(text: str, doc_id: str, existing: str | None,
             doc_type: str | None = None, jurisdiction: str | None = None):
    """Return (court_level, court_name). Priority: field, id prefix, caption.

    court_level describes position in the INDIAN hierarchy. Anything from
    another jurisdiction is `foreign`, with its real name preserved.

    The first version matched /supreme/ in the court field regardless of
    jurisdiction, so "Georgia Supreme Court", "Alabama Supreme Court" and 498k
    other US state cases became court="Supreme Court", court_level="supreme".
    That destroyed the real court name, and — because pack_corpus.py upsamples
    court_level=="supreme" at 2-3x — it would have applied the Supreme Court of
    India's weighting to half a million US state judgments.
    """
    if doc_type is not None and doc_type not in COURT_BEARING:
        return "not_applicable", None
    if jurisdiction and jurisdiction.lower()[:2] != "in":
        return "foreign", canon(existing) if existing else None
    if existing:
        return level_from_name(existing)

    # ONLY NyayaAnumana encodes the court in its id. Applying level_from_id to
    # every source labelled 4.19M High Court documents as `tribunal` with the
    # court named "5994", because highcourt ids are highcourt:hc:<rownum> and
    # the shape matched nothing. Worse, because it always returned a level, the
    # caption matcher below became dead code and that source lost the 92.9%
    # coverage the captions were giving it.
    if doc_id.startswith("nyayaanumana:"):
        lvl, name = level_from_id(doc_id.split(":")[-1])
        if lvl:
            return lvl, name

    head = text[:HEAD]
    if SC_RE.search(head):
        return "supreme", "Supreme Court"
    for rx in (HC_AFTER, HC_BEFORE):
        m = rx.search(head)
        if m:
            return "high", canon(m.group(1))
    return "unknown", None


def case_key_of(text: str):
    m = CAPTION.search(text[:900])
    if not m:
        return None
    typ = re.sub(r"[^A-Z]", "", m.group(1).upper())[-14:]
    return f"{typ}|{m.group(2)}|{m.group(3)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.src, "*.parquet")))
    if not files:
        print(f"no parquet in {a.src} — has dedup finished?")
        return 1
    os.makedirs(a.out, exist_ok=True)

    print(f"{'source':34s}{'docs':>10}{'court':>9}{'%':>7}{'case_key':>10}{'%':>7}  top courts")
    print("-" * 104)
    grand = Counter()

    for f in files:
        base = os.path.basename(f)
        pf = pq.ParquetFile(f)
        schema = pf.schema_arrow
        for name, typ in (("court_level", pa.string()), ("case_key", pa.string()),
                          ("uid", pa.string())):
            if name not in schema.names:
                schema = schema.append(pa.field(name, typ))
        src_stem = base[:-len(".parquet")]

        w = None
        n = nc = nk = 0
        courts = Counter()
        levels = Counter()
        for b in pf.iter_batches(batch_size=1000):
            rows = []
            for r in b.to_pylist():
                lvl, name = court_of(r["text"], r["id"], r.get("court"),
                                     r.get("doc_type"), r.get("jurisdiction"))
                # A GLOBALLY UNIQUE KEY. `id` is not unique: build_corpus_v2
                # numbers several sources by the write-buffer length, which
                # resets on every flush, so ids cycle. 1,489,813 rows (16.4% of
                # the corpus) share an id with another row —
                # "hfforlegal:us:1307" appears 139 times. Excluding a held-out
                # document by `id` would therefore remove up to 139 unrelated
                # documents and still not uniquely identify the eval item.
                # (source, row) is unique by construction.
                r["uid"] = f"{src_stem}#{n:08d}"
                r["court_level"] = lvl
                r["court"] = name
                r["case_key"] = (case_key_of(r["text"])
                                 if r.get("doc_type") in COURT_BEARING else None)
                if lvl not in ("unknown", "not_applicable", "foreign"):
                    nc += 1
                    courts[name] += 1
                levels[lvl] += 1
                if r["case_key"]:
                    nk += 1
                rows.append(r)
                n += 1
            if rows:
                w = w or pq.ParquetWriter(os.path.join(a.out, base), schema,
                                          compression="zstd")
                w.write_table(pa.Table.from_pylist(rows, schema=schema))
            if a.limit and n >= a.limit:
                break
        if w:
            w.close()
        grand.update(levels)
        top = ", ".join(k for k, _ in courts.most_common(3) if k)
        print(f"  {base[:32]:32s}{n:>10,}{nc:>9,}{100*nc/max(1,n):>6.1f}%"
              f"{nk:>10,}{100*nk/max(1,n):>6.1f}%  {top[:34]}", flush=True)

    tot = sum(grand.values())
    print("-" * 104)
    print(f"  court_level distribution over {tot:,} documents:")
    for k, v in grand.most_common():
        print(f"    {k:10s}{v:>12,}  {100*v/max(1,tot):5.1f}%")
    print(f"\n  enriched -> {a.out}")
    print("  court_level is the structural token; `court` stays metadata "
          "(too many sparse values to tokenise).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
