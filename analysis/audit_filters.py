#!/usr/bin/env python3
"""
audit_filters.py — the measurements behind stage 5.5b and the 5.6 plan.

Every number quoted in the filter_corpus_v2.py docstring, in PIPELINE.md and in
the plan document comes from one of the sub-commands here. They were originally
run inline; they are written out so the findings can be re-derived rather than
taken on trust.

    python analysis/audit_filters.py drops        # what stage 5.5 discarded
    python analysis/audit_filters.py whitespace   # the alpha denominator bug
    python analysis/audit_filters.py oov          # OCR-garbage threshold
    python analysis/audit_filters.py transfer     # does the OOV gate cross jurisdictions
    python analysis/audit_filters.py duplicates   # exact duplication per source
    python analysis/audit_filters.py cases        # one case, many documents?
    python analysis/audit_filters.py lineage      # can appeals be linked upward
    python analysis/audit_filters.py recency      # year distribution, post-BNS coverage

All sub-commands take --cap to bound how many documents per file they read;
the defaults are what produced the recorded figures. Nothing here writes to the
corpus — these are read-only measurements.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CLEAN = r"D:\SLM++\data\clean"
VOCAB_PATH = r"D:\SLM++\data\ref_vocab.json"

TOK = re.compile(r"\S+")
WORDY = re.compile(r"^[A-Za-z]{3,}$")
STRIP = ".,;:()[]'\"\u2019\u2018\u201c\u201d-"
CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
CASE = re.compile(r"([A-Z][A-Za-z\.\(\)\-\s]{2,45}?)\s*(?:No|NO|Nos)\.?\s*[:\s]*"
                  r"(\d{1,6})\s*(?:of|OF|/)\s*(\d{4})")


def path(name):
    return os.path.join(CLEAN, name if name.endswith(".parquet") else name + ".parquet")


def batches(f, cols, cap):
    n = 0
    for b in pq.ParquetFile(f).iter_batches(batch_size=1000, columns=cols):
        for r in b.to_pylist():
            n += 1
            yield r
        if cap and n >= cap:
            return


def alpha_all(t):
    """v1: alphabetic share of ALL characters, whitespace included."""
    return sum(c.isalpha() for c in t) / max(len(t), 1)


def alpha_ns(t):
    """v2: alphabetic share of non-whitespace characters."""
    ns = [c for c in t if not c.isspace()]
    return sum(c.isalpha() for c in ns) / max(len(ns), 1)


def oov(t, vocab):
    a = [w.strip(STRIP) for w in TOK.findall(t)]
    a = [w for w in a if WORDY.match(w)]
    if len(a) < 10:
        return 0.0
    return sum(w.lower() not in vocab for w in a) / len(a)


def load_vocab():
    return set(json.load(io.open(VOCAB_PATH, encoding="utf-8")))


def case_key(t):
    m = CASE.search(t[:900])
    if not m:
        return None
    return (re.sub(r"[^A-Z]", "", m.group(1).upper())[-14:], m.group(2), m.group(3))


def norm(t):
    return re.sub(r"\s+", " ", t.strip().lower())


# --------------------------------------------------------------------------

def cmd_drops(a):
    """Per-source, per-reason census of what stage 5.5 removed.

    Reads the v1 report rather than re-filtering: the report is the census,
    and re-running the filter costs hours for the same numbers.
    """
    r = json.load(open(r"D:\SLM++\data\filter_report.json", encoding="utf-8"))
    tot_ci = sum(v["chars_in"] for v in r.values())
    tot_co = sum(v["chars_out"] for v in r.values())
    print(f"{'source':34s}{'in':>10}{'drop':>9}{'drop%':>7}   reasons")
    for k, v in sorted(r.items(), key=lambda x: -(x[1]["docs_in"] - x[1]["docs_kept"])):
        d = v["docs_in"] - v["docs_kept"]
        rs = " ".join(f"{x}:{y:,}" for x, y in
                      sorted(v["reasons"].items(), key=lambda z: -z[1]))
        print(f"{k[:32].replace('.parquet',''):34s}{v['docs_in']:>10,}{d:>9,}"
              f"{100*d/max(1,v['docs_in']):>6.1f}%   {rs}")
    print(f"\nchars {tot_ci/1e9:.1f}G -> {tot_co/1e9:.1f}G  "
          f"lost {(tot_ci-tot_co)/1e9:.2f}G (~{(tot_ci-tot_co)/4.4/1e9:.2f}B tokens)")
    print("\nchar loss by source:")
    for k, v in sorted(r.items(), key=lambda x: -(x[1]["chars_in"] - x[1]["chars_out"]))[:12]:
        l = v["chars_in"] - v["chars_out"]
        print(f"  {k[:34].replace('.parquet',''):36s}{l/1e6:>9.0f}M chars  "
              f"~{l/4.4/1e6:>7.0f}M tok  ({100*l/max(1,v['chars_in']):.1f}% of source)")


def cmd_whitespace(a):
    """The alpha denominator bug: how much of the v1 alpha drop was indentation.

    Recorded result: CFR 42.2% whitespace / 87% recoverable, CourtListener
    43.9% / 99%, open_australian 97%, EURLEX 56%, High Court 56%.
    """
    for name, cap in (("pile_of_law__cfr", 1605),
                      ("pile_of_law__eurlex", 20000),
                      ("pile_of_law__courtlisteneropinions.1", 20000),
                      ("open_australian__corpus", 20000),
                      ("highcourt__hc", 25000)):
        n = drop = keep = 0
        ws = 0.0
        rw = 0
        for r in batches(path(name), ["text"], cap):
            n += 1
            t = r["text"]
            if alpha_all(t) >= 0.60:
                continue
            drop += 1
            ws += 1 - len([c for c in t if not c.isspace()]) / max(len(t), 1)
            if alpha_ns(t) >= 0.60:
                keep += 1
                rw += len(t.split())
        print(f"{name[:34]:36s} scanned {n:>7,}  alpha-drops {drop:>6,}  "
              f"mean whitespace {100*ws/max(1,drop):5.1f}%  "
              f"recoverable {keep:,} ({100*keep/max(1,drop):3.0f}%) = {rw/1e6:.2f}M words")


def cmd_oov(a):
    """Calibrate the OCR-garbage threshold on High Court documents.

    Recorded result: short docs p50 0.013, p90 0.072, p99 1.000 — bimodal, and
    every document sampled in the 0.15-0.30 band was a scanner failure.
    """
    V = load_vocab()
    short, long_ = [], []
    for r in batches(path("highcourt__hc"), ["id", "text"], a.cap):
        t = r["text"]
        (short if len(t.split()) < 150 else long_).append((oov(t, V), r["id"], t[:300]))
    for lab, S in (("short (<150w)", short), ("long (>=150w)", long_)):
        v = sorted(x[0] for x in S)
        q = lambda p: v[int(p * (len(v) - 1))]
        print(f"{lab:15s} n={len(S):>6,}  p50={q(.50):.3f} p75={q(.75):.3f} "
              f"p90={q(.90):.3f} p95={q(.95):.3f} p99={q(.99):.3f}")
    for th in (0.15, 0.20, 0.25, 0.30):
        print(f"  oov>={th:.2f} condemns  short "
              f"{100*sum(1 for x in short if x[0]>=th)/max(1,len(short)):5.1f}%   "
              f"long {100*sum(1 for x in long_ if x[0]>=th)/max(1,len(long_)):5.1f}%")
    band = [x for x in short if 0.15 <= x[0] < 0.30]
    random.seed(4)
    print(f"\nborderline band 0.15<=oov<0.30 ({len(band)} docs):")
    for o, i, t in random.sample(band, min(4, len(band))):
        print(f"\n  oov={o:.2f} {i}\n  {t[:160]!r}")


def cmd_transfer(a):
    """Does an Indian-built vocabulary misfire on other jurisdictions?

    Recorded result: Australian 0.1% flagged, US 0.5%, NyayaAnumana 0.0%,
    EURLEX 5.0%, FineWeb 3.1% — which is why v2 builds vocabulary per source.
    """
    V = load_vocab()
    for name in ("open_australian__corpus", "pile_of_law__courtlisteneropinions.1",
                 "pile_of_law__eurlex", "nyayaanumana__all_courts",
                 "fineweb_edu__sample-10BT"):
        vals = [oov(r["text"], V) for r in batches(path(name), ["text"], a.cap)]
        vals.sort()
        q = lambda p: vals[int(p * (len(vals) - 1))]
        print(f"{name[:34]:36s} p50={q(.5):.3f} p90={q(.9):.3f} p95={q(.95):.3f}  "
              f">=0.15: {100*sum(v>=0.15 for v in vals)/len(vals):5.1f}%")


def cmd_duplicates(a):
    """Exact duplication per source, whitespace/case-normalised.

    Recorded result: High Court 16.2% of documents, 34.5% of characters — the
    duplicates are the long documents, which is why this dominates stage 5.6.
    """
    print(f"{'source':36s}{'scanned':>10}{'dup docs':>10}{'dup%':>7}{'dup chars%':>12}")
    for name in (a.only.split(",") if a.only else
                 ["highcourt__hc", "nyayaanumana__all_courts", "inlegalllama__cpt",
                  "injudgements__kanoon", "indiacode__central_acts",
                  "open_australian__corpus"]):
        seen = set()
        n = dup = chars = dc = 0
        for r in batches(path(name), ["text"], a.cap):
            n += 1
            t = r["text"]
            chars += len(t)
            h = hashlib.sha1(norm(t).encode("utf-8", "replace")).hexdigest()
            if h in seen:
                dup += 1
                dc += len(t)
            seen.add(h)
        print(f"{name[:34]:36s}{n:>10,}{dup:>10,}{100*dup/max(1,n):>6.1f}%"
              f"{100*dc/max(1,chars):>11.1f}%")


def cmd_cases(a):
    """Is 'one case, many documents' real, or is it duplication?

    Recorded result: of 5,223 multi-document case keys, 69.9% are byte-identical
    copies and only 30.1% are genuinely distinct documents (a judgment plus a
    shorter order). The caption parses on 89% of High Court documents.
    """
    keys = defaultdict(list)
    n = parsed = 0
    for r in batches(path("highcourt__hc"), ["id", "text"], a.cap):
        n += 1
        k = case_key(r["text"])
        if not k:
            continue
        parsed += 1
        h = hashlib.sha1(norm(r["text"]).encode("utf-8", "replace")).hexdigest()
        keys[k].append((h, len(r["text"].split()), r["id"]))
    multi = {k: v for k, v in keys.items() if len(v) > 1}
    same = sum(1 for v in multi.values() if len({h for h, _, _ in v}) == 1)
    print(f"scanned {n:,} | caption parsed {parsed:,} ({100*parsed/max(1,n):.0f}%)")
    print(f"distinct case keys {len(keys):,} | multi-document {len(multi):,}")
    print(f"   all copies IDENTICAL      : {same:,} ({100*same/max(1,len(multi)):.1f}%)")
    print(f"   genuinely DIFFERENT texts : {len(multi)-same:,} "
          f"({100*(len(multi)-same)/max(1,len(multi)):.1f}%)")
    random.seed(2)
    gen = [(k, v) for k, v in multi.items()
           if len({h for h, _, _ in v}) > 1 and len(v) <= 6]
    for k, v in random.sample(gen, min(2, len(gen))):
        print(f"\ncase {k}: {len(v)} docs, {len({h for h,_,_ in v})} distinct")
        for h, w, did in sorted(v, key=lambda x: -x[1]):
            print(f"   {did:22s}{w:>6}w  sha={h[:8]}")


def cmd_lineage(a):
    """Can an appeal be linked from the Supreme Court down to the High Court?

    Recorded result: 86.5% of SC judgments mention a High Court, 75.6% carry
    appeal-from language, 69.6% carry both — and the phrasing yields court,
    case type, number and year, which is a joinable key.
    """
    SCC = re.compile(r"\(\s*(\d{4})\s*\)\s*\d+\s*S\.?C\.?C\.?\s*\d+")
    AIR = re.compile(r"A\.?I\.?R\.?\s*(\d{4})\s*(SC|S\.C\.)\s*\d+")
    APPEAL = re.compile(r"(?:Civil|Criminal)\s+Appeal\s+No\.?\s*\d+", re.I)
    HC = re.compile(r"(?:High Court|H\.C\.)", re.I)
    ARISING = re.compile(r"aris(?:ing|es)\s+out\s+of|impugned\s+judgment|"
                         r"judgment\s+(?:and\s+order\s+)?(?:dated|of)", re.I)
    sc = []
    for r in batches(path("nyayaanumana__all_courts"), ["id", "text", "year"], None):
        if r["id"].split(":")[-1].startswith("SupremeCourt"):
            sc.append(r)
            if len(sc) >= a.cap:
                break
    st = Counter()
    links = 0
    for r in sc:
        t = r["text"]
        d, e = bool(HC.search(t)), bool(ARISING.search(t))
        st["mentions a High Court"] += d
        st["appeal-from language"] += e
        st["has own appeal no."] += bool(APPEAL.search(t))
        st["cites SCC reporter"] += bool(SCC.search(t))
        st["cites AIR reporter"] += bool(AIR.search(t))
        links += d and e
    print(f"Supreme Court documents examined: {len(sc):,}\n")
    for k, v in st.most_common():
        print(f"   {k:26s}{v:>7,}  {100*v/max(1,len(sc)):5.1f}%")
    print(f"\n   linkable upward chain: {links:,} ({100*links/max(1,len(sc)):.1f}%)")


def cmd_recency(a):
    """Year distribution, and how much post-BNS material exists.

    Recorded result: 406 documents of 597,427 are dated 2024 or later (0.07%).
    The BNS came into force on 1 July 2024, so the corpus contains essentially
    no judicial interpretation of it. This is an acquisition gap, not a
    pipeline gap.
    """
    def bucket(y):
        return ("<1990" if y < 1990 else "1990s" if y < 2000 else "2000s" if y < 2010
                else "2010s" if y < 2020 else "2020-23" if y < 2024 else "2024+")
    KEYS = ("<1990", "1990s", "2000s", "2010s", "2020-23", "2024+")
    tot = Counter()
    print(f"{'source':26s}" + "".join(f"{k:>9}" for k in KEYS))
    for name in ("nyayaanumana__all_courts", "highcourt__hc", "inlegalllama__cpt",
                 "injudgements__kanoon", "iltur__cjpe_train",
                 "indiacode__central_acts"):
        c = Counter()
        for r in batches(path(name), ["year"], a.cap):
            if r["year"]:
                c[bucket(r["year"])] += 1
                tot[bucket(r["year"])] += 1
        d = sum(c.values()) or 1
        print(f"{name[:24]:26s}" + "".join(f"{100*c[k]/d:>8.1f}%" for k in KEYS))
    d = sum(tot.values()) or 1
    print(f"\n{'ALL INDIAN (sampled)':26s}" + "".join(f"{100*tot[k]/d:>8.1f}%" for k in KEYS))
    print(f"\ndocuments dated 2024 or later: {tot['2024+']:,} of {d:,}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["drops", "whitespace", "oov", "transfer",
                                    "duplicates", "cases", "lineage", "recency"])
    ap.add_argument("--cap", type=int, default=None,
                    help="documents per file; defaults are the recorded values")
    ap.add_argument("--only", default=None, help="duplicates: comma-separated sources")
    a = ap.parse_args()
    if a.cap is None:
        a.cap = {"oov": 30000, "transfer": 6000, "duplicates": 150000,
                 "cases": 150000, "lineage": 8000, "recency": 200000}.get(a.cmd, 20000)
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
