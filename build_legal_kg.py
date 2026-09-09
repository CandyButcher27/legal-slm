#!/usr/bin/env python3
"""
build_legal_kg.py — a small, high-precision knowledge graph of the 2023 codes.
                                                                    [stage A4a]

    python build_legal_kg.py --out data/r2/kg.json

WHY A KG AT ALL, FOR THIS DOMAIN

Most domains cannot justify one: entities are open-ended, relations are
inferred, and provenance is guesswork. Indian criminal law is the opposite.
The entity set is CLOSED and enumerable -- 1,059 current sections across BNS,
BNSS and BSA. The relations are STATED rather than inferred: a section names
its own punishment, its chapter, and the sections it cross-references, and the
563-row IPC/BNS table states the replacements. Every fact traces to a published
Act, so provenance is a section id rather than a confidence score.

It also has the property the curation guide calls decisive: TEMPORAL VALIDITY.
The 2023 codes replaced the 1860/1872/1973 ones on a known date. Round 1 tried
to carry that in a `<|era:bns|>` control token and the model drifted into IPC
within two sentences of a BNS prompt. A graph edge is not a hint.

PUNISHMENT IS A RANGE, NOT A VALUE
----------------------------------

The single most important design decision here, and the one an earlier draft
got wrong. A statute fixes the ENVELOPE; the judge chooses inside it.

    BNS 303(2) theft     imprisonment up to 3 years, or fine, or both
    BNS 64   rape        not less than 10 years, extending to life
    BNS 103(1) murder    death OR imprisonment for life -- the choice governed
                         by the rarest-of-rare doctrine, not by s.103

So `punished_by` stores kind, min, max, the fine treatment and any proviso.
Recording "three years" as the punishment for theft would be a ceiling stated
as a sentence, which is false law, and it is exactly the error the model
already makes in the other direction ("imprisonment for life" for theft).

The consequence for anything consuming this graph is that it can only check
BOUNDS. A term above the maximum is a violation; below a mandatory minimum with
no proviso is a violation; the wrong KIND of imprisonment is a violation.
Anything inside the range is not checkable, because it is the court's. That
makes a checker built on this SOUND BUT INCOMPLETE, which is the right trade
for a legal tool: it never accuses a lawful answer.

EXTRACTED VS INFERRED ARE KEPT APART, as the guide requires. Everything here is
extracted -- from the section's own text, or from the verified mapping table.
Nothing is inferred, and `method` records which pattern produced each fact so a
precision audit can be scoped to one extractor.

WHAT IT DELIBERATELY DOES NOT MODEL: sentencing procedure (concurrent vs
consecutive running, probation, remission, plea bargaining, juvenile law) lives
in BNSS and in separate Acts, not in the section text. And India has no formal
sentencing guidelines, so there is no authoritative fact about where inside a
range a given case lands. The graph bounds; it does not predict.
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import re
import sys
from datetime import datetime

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CODES = {
    "bns": ("The Bharatiya Nyaya Sanhita, 2023", "2023-07-01", "ipc"),
    "bnss": ("The Bharatiya Nagarik Suraksha Sanhita, 2023", "2023-07-01", "crpc"),
    "bsa": ("The Bharatiya Sakshya Adhiniyam, 2023", "2023-07-01", "evid"),
    # The repealed codes, added 2026-09-09 by build_old_codes.py (stage A0).
    # Without them `replaced_by` pointed at `ipc:302` and 522 other subjects
    # that were not entities in this graph, and `derive_mappings.py` had no
    # CrPC or Evidence text to align against -- nor any IPC text to validate
    # the alignment on before trusting it. They replace nothing, so the third
    # field is None; that they are themselves repealed is recoverable from the
    # 2023 entry that names them.
    "ipc": ("The Indian Penal Code, 1860", "1862-01-01", None),
    "crpc": ("The Code of Criminal Procedure, 1973", "1974-04-01", None),
    "evid": ("The Indian Evidence Act, 1872", "1872-09-01", None),
}

WORDNUM = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "fourteen": 14, "fifteen": 15, "twenty": 20, "twenty-five": 25,
}


def num(s):
    s = s.strip().lower().replace(" ", "-")
    if s.isdigit():
        return int(s)
    return WORDNUM.get(s)


# ---- punishment -----------------------------------------------------------
# Ordered: the first pattern that matches wins, so the most specific forms are
# listed first. Precision over recall throughout -- a section whose clause is
# not matched simply has no punished_by edge, which is a gap. A WRONG edge
# would be false law repeated at training weight, which is not recoverable.
# FINE ALONE IS A PENALTY. Nine BNS sections state no imprisonment at all --
# public nuisance under s.292 is "punished with fine which may extend to one
# thousand rupees" -- and with `fine` absent from this alternation the clause
# matched nothing, so those sections looked like definitions carrying no
# sentence. They are offences, and a model asked what s.292 provides should be
# scorable against the right answer. `fine` is LAST so it never wins over an
# imprisonment term in a section that states both.
KIND = (r"(?P<kind>death|imprisonment for life|rigorous imprisonment|"
        r"simple imprisonment|imprisonment of either description|"
        r"imprisonment|fine)")
CLAUSE = re.compile(r"punish\w*\s+with\s+" + KIND + r"(?P<rest>[^.]{0,240})",
                    re.I | re.S)
MAXT = re.compile(r"may extend to\s+([\w-]+(?:\s+[\w-]+)?)\s+(years?|months?)", re.I)
MINT = re.compile(r"(?:shall )?not be less than\s+([\w-]+(?:\s+[\w-]+)?)\s+"
                  r"(years?|months?)", re.I)
LIFE_MAX = re.compile(r"may extend to imprisonment for life|extend to "
                      r"imprisonment for life", re.I)
FINE_ADD = re.compile(r"(shall )?also be liable to fine|and (with|to) fine", re.I)
FINE_ALT = re.compile(r"or with fine|or fine", re.I)
PROVISO = re.compile(r"for adequate and special reasons", re.I)
ALT_DEATH = re.compile(r"death or (with )?imprisonment for life", re.I)
# The general "A or B" sentencing choice, of which death-or-life is one
# case. BNS 140 reads "imprisonment for life or rigorous imprisonment for a
# term which may extend to ten years": recording kind=life AND max=10 years
# is self-contradictory, and a bounds checker built on it would reject
# lawful answers. Store both limbs and let max be the severer one.
ALT_GEN = re.compile(
    r"(?P<a>death|imprisonment for life)\s+or\s+(?:with\s+)?"
    r"(?P<b>rigorous imprisonment|simple imprisonment|"
    r"imprisonment of either description|imprisonment)", re.I)


def punishment(text):
    """Structured sentencing envelope, or None when no clause is recognised."""
    m = CLAUSE.search(text)
    if not m:
        return None
    # NORMALISE WHITESPACE FIRST. The source wraps mid-clause -- BNS 103 reads
    # "punished with death or" then a newline then "imprisonment for life" --
    # so every pattern containing a literal space silently failed. That is how
    # murder came out as a mandatory death sentence with no life alternative.
    rest = " ".join((m.group("rest") or "").split())
    kind = m.group("kind").lower()
    out = {"kind": kind, "min": None, "max": None, "fine": "none",
           "alternatives": [], "proviso": bool(PROVISO.search(rest)),
           "method": "clause_regex_v1"}
    # "punished with death or with imprisonment for life" -- the CLAUSE regex
    # stops at the first kind it sees and reports `death`, losing the fact that
    # s.103 offers a CHOICE. That choice is the whole of the rarest-of-rare
    # doctrine and is not made by the section, so dropping it would state a
    # mandatory death sentence for murder. Look at the matched span itself.
    span = " ".join(text[m.start():m.start() + 200].split())
    if ALT_DEATH.search(span):
        out["alternatives"] = ["death", "imprisonment for life"]
        out["max"] = "death"
        out["min"] = None
    else:
        g = ALT_GEN.search(span)
        if g:
            out["alternatives"] = [g.group("a").lower(), g.group("b").lower()]
            out["max"] = ("death" if "death" in g.group("a").lower()
                          else "life")
            out["alt_term"] = True   # the numeric term below bounds limb B only
    if kind == "imprisonment for life":
        out["max"] = "life"
    if kind == "death":
        out["max"] = "death"
    if kind == "fine":
        # "fine which may extend to one thousand rupees": the envelope is a
        # sum, not a term, so max stays None and the amount is recorded
        # separately rather than being coerced into a sentence length.
        out["fine"] = "only"
        # `rest` starts AFTER the matched kind, so it reads "which may extend
        # to one thousand rupees" -- a pattern anchored on the word "fine"
        # could never match it, and the amount came back empty while the code
        # looked right.
        amt = re.search(r"may extend to ([\w\s-]{1,40}?)\s+rupees", rest, re.I)
        if amt:
            out["fine_max_rupees"] = " ".join(amt.group(1).split())
        return out
    mx = MAXT.search(rest)
    if mx and num(mx.group(1)) is not None:
        term = {"value": num(mx.group(1)), "unit": mx.group(2).rstrip("s")}
        if out["alternatives"]:
            out["alt_max"] = term          # bounds the lesser limb only
        else:
            out["max"] = term
    elif LIFE_MAX.search(rest):
        out["max"] = "life"
    mn = MINT.search(rest)
    if mn and num(mn.group(1)) is not None:
        out["min"] = {"value": num(mn.group(1)), "unit": mn.group(2).rstrip("s")}
    if FINE_ADD.search(rest):
        out["fine"] = "additional"
    elif FINE_ALT.search(rest):
        out["fine"] = "alternative"
    return out


# ---- cross references -----------------------------------------------------
XREF = re.compile(r"\bsection\s+(\d+[A-Z]?)\b", re.I)


def build(clean_dir, ipc_map_path):
    ents, rels = {}, []

    def rel(s, p, o, method, **kw):
        rels.append(dict(subject=s, predicate=p, object=o,
                         source=s, method=method, **kw))

    for path in sorted(glob.glob(os.path.join(clean_dir, "*__sections.parquet"))):
        import pyarrow.parquet as pq
        code = os.path.basename(path).split("__")[0]
        title, in_force, repealed = CODES[code]
        d = pq.read_table(path).to_pydict()
        for i, t in zip(d["id"], d["text"]):
            sec = i.split(":")[-1]
            lines = t.split("\n")
            heading = lines[1].strip() if len(lines) > 1 else ""
            chapter = lines[2].strip() if len(lines) > 2 else ""
            body = "\n".join(lines[3:]).strip()
            key = f"{code}:{sec}"
            ents[key] = {"code": code, "act": title, "section": sec,
                         "heading": heading, "chapter": chapter,
                         "in_force_from": in_force, "replaces_code": repealed,
                         "chars": len(body)}
            if chapter:
                rel(key, "in_chapter", chapter, "line2_of_record")
            p = punishment(body)
            if p:
                rel(key, "punished_by", p, p.pop("method"))
            for x in {m.group(1) for m in XREF.finditer(body)}:
                if x != sec:
                    rel(key, "cross_references", f"{code}:{x}", "xref_regex_v1")

    # ---- replaced_by, from the verified mapping table ---------------------
    # Not derived by similarity: these 563 rows were checked against ten
    # known-correct pairs (302->103, 420->318(4), 376->64, 120B->61(2), ...).
    # `bns_equivalent` in the corpus is NOT usable here -- its two list columns
    # are independently sorted, so element i of one has never corresponded to
    # element i of the other.
    n_map = 0
    if ipc_map_path and os.path.exists(ipc_map_path):
        m = json.load(io.open(ipc_map_path, encoding="utf-8"))
        for ipc, bns in m.items():
            rel(f"ipc:{ipc}", "replaced_by", f"bns:{bns}", "verified_map_563")
            n_map += 1
    return ents, rels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default=os.path.join("data", "r2", "clean"))
    ap.add_argument("--ipc-map", default=os.path.join("data", "r2", "ipc_bns.json"),
                    help="{ipc_section: bns_section} from the verified table")
    ap.add_argument("--out", default=os.path.join("data", "r2", "kg.json"))
    a = ap.parse_args()

    ents, rels = build(a.clean, a.ipc_map)
    by_pred = {}
    for r in rels:
        by_pred[r["predicate"]] = by_pred.get(r["predicate"], 0) + 1

    doc = {"generated": datetime.now().isoformat(timespec="seconds"),
           "entities": ents, "relations": rels,
           "counts": {"entities": len(ents), "relations": len(rels),
                      "by_predicate": by_pred},
           "provenance": "every fact carries the section id it came from",
           "extracted_vs_inferred": "all facts are EXTRACTED; none inferred",
           "punishment_is_a_range": (
               "punished_by is an envelope (kind/min/max/fine/alternatives), "
               "never a sentence. A consumer may check bounds only; anything "
               "inside the range is the court's discretion and is not "
               "checkable from the statute.")}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(doc, io.open(a.out, "w", encoding="utf-8"), ensure_ascii=False,
              indent=1)

    print(f"  entities  {len(ents):>6}")
    for p, n in sorted(by_pred.items(), key=lambda x: -x[1]):
        print(f"  {p:20s} {n:>6}")
    have = sum(1 for r in rels if r["predicate"] == "punished_by")
    print(f"\n  punishment coverage {have}/{len(ents)} "
          f"({100*have/max(1,len(ents)):.0f}% of sections)")
    print(f"  wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
