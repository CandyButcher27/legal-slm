#!/usr/bin/env python3
"""
derive_mappings.py — CrPC->BNSS and Evidence->BSA, validated before trusted. [A2]

    python derive_mappings.py --kg data/r2/kg/kg_base.json \
                              --out data/r2/derived_mappings.json

THE GAP

`data/r2/ipc_bns.json` holds 523 verified IPC->BNS pairs, checked against ten
known-correct mappings (302->103, 420->318(4), 376->64, 120B->61(2), 193->229,
21->2(28), 34->3(5), 406->316(2), 498A->85, 307->109). Nothing equivalent
exists for the other two codes. The graph therefore knows that IPC s.302 became
BNS s.103 and has no idea that CrPC s.41 became BNSS s.35, which is the single
most-cited procedural provision in the corpus.

The corpus column `bns_equivalent` cannot supply this and must not be used:
`build_corpus_v2.sections_of` builds its two list columns with independent
sorts and different filters, so element i of one has never corresponded to
element i of the other.

WHY THIS IS AN EXPERIMENT AND NOT A BUILD STEP

A missing mapping costs an annotation. A WRONG one is false law repeated at
training weight -- "Section 41 CrPC is now Section 172 BNSS" stated confidently
in generated training data -- and once packed it cannot be removed without a
re-pack. So the method is scored on a problem whose answer is already known
before it is allowed near the problem whose answer is not.

The validation set is IPC->BNS. Of the 523 verified pairs, 499 have both ends
present as entities; the 24 others cite IPC sections that India Code itself
omits (s.500 among them, verified against the raw parquet). Precision is
measured on those 499.

Three scorings are tried and the winner is chosen by measurement rather than
assumed, because it is genuinely unobvious which should win: headings were
often preserved verbatim across the reform ("Punishment for murder" is the
heading of both IPC 302 and BNS 103), but many were reworded, and bodies carry
far more signal while also carrying far more shared boilerplate.

    body      TF-IDF cosine over the section body
    heading   TF-IDF cosine over the section heading
    combined  the mean of the two

EVALUATED ON BASE SECTIONS. The verified table records sub-clause targets --
420 maps to `bns:318(4)` -- but the graph holds only base sections, so a
prediction of `bns:318` is correct. Scoring against the full sub-clause string
would report failures that are an artifact of granularity.

THE GATE, AND WHY IT FAILS SOFT

Emission requires precision at or above --min-precision on the retained pairs.
Below it, the file is written with EMPTY mappings and a loud warning, and the
exit status stays 0: this runs inside an unattended overnight chain, and a hard
exit at 2am would lose Stages B and C to a result that is merely disappointing
rather than dangerous. `--strict` restores the non-zero exit for interactive
use. Nothing downstream reads a mapping that was not emitted, so an empty file
degrades the run rather than corrupting it.
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import math
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# old code -> new code, and where the ground truth for validation lives
PAIRS = [("ipc", "bns"), ("crpc", "bnss"), ("evid", "bsa")]

TOKEN = re.compile(r"[a-z]+")
# Footnote and amendment scaffolding that appears in India Code text but not in
# the 2023 records, so it is noise that only ever depresses a true match.
STOP = {
    "the", "of", "or", "and", "to", "in", "a", "any", "be", "shall", "for",
    "with", "by", "is", "as", "such", "he", "which", "that", "on", "not",
    "under", "this", "act", "code", "section", "sub", "clause", "may", "if",
    "it", "his", "her", "them", "has", "have", "been", "was", "were", "at",
    "an", "from", "other", "otherwise", "case", "cases", "person", "persons",
    "ins", "subs", "w", "e", "f", "s", "no", "vide", "notification", "dated",
}


def toks(s):
    return [w for w in TOKEN.findall(s.lower()) if w not in STOP and len(w) > 2]


def tfidf(docs):
    """docs: {key: text} -> {key: {term: weight}}, L2-normalised."""
    tf, df = {}, collections.Counter()
    for k, text in docs.items():
        c = collections.Counter(toks(text))
        tf[k] = c
        df.update(c.keys())
    n = max(1, len(docs))
    out = {}
    for k, c in tf.items():
        v = {t: (1 + math.log(f)) * math.log(n / (1 + df[t]))
             for t, f in c.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        out[k] = {t: x / norm for t, x in v.items()}
    return out


def best_matches(src, tgt):
    """For each src key, the two highest-cosine tgt keys. Inverted index, so
    the cost is driven by shared terms rather than by |src| x |tgt|."""
    inv = collections.defaultdict(list)
    for k, v in tgt.items():
        for t, w in v.items():
            inv[t].append((k, w))
    res = {}
    for k, v in src.items():
        acc = collections.defaultdict(float)
        for t, w in v.items():
            for k2, w2 in inv.get(t, ()):
                acc[k2] += w * w2
        top = sorted(acc.items(), key=lambda x: -x[1])[:2]
        if top:
            s1, v1 = top[0]
            v2 = top[1][1] if len(top) > 1 else 0.0
            res[k] = (s1, v1, v1 - v2)   # target, score, margin over runner-up
    return res


def base(sec):
    """`bns:318(4)` and `318(4)` -> `318`; granularity, not identity."""
    return sec.split(":")[-1].split("(")[0].split()[0].strip()


def score_config(pred, gold):
    """precision@1 over the pairs we have ground truth for."""
    ok = sum(1 for k, g in gold.items()
             if k in pred and base(pred[k][0]) == base(g))
    n = sum(1 for k in gold if k in pred)
    return ok, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", default=os.path.join("data", "r2", "kg", "kg_base.json"))
    ap.add_argument("--out", default=os.path.join("data", "r2",
                                                  "derived_mappings.json"))
    ap.add_argument("--min-precision", type=float, default=0.95)
    # 0.30 is the knee of the measured curve, not a guess. Precision on the
    # IPC->BNS validation set runs 88.2% at margin 0, 93.7% at 0.10, 96.7% at
    # 0.20, 97.8% at 0.30 -- and then stops improving (97.7% at 0.40, 96.6% at
    # 0.60) while coverage falls away. Everything above 0.30 costs mappings and
    # buys nothing.
    ap.add_argument("--min-margin", type=float, default=0.30,
                    help="discard a prediction whose lead over the runner-up "
                         "is below this; raises precision, lowers coverage")
    ap.add_argument("--strict", action="store_true",
                    help="exit non-zero when the gate fails (interactive use; "
                         "the chain relies on the default soft failure)")
    a = ap.parse_args()

    kg = json.load(io.open(a.kg, encoding="utf-8"))
    ents = kg["entities"]
    gold_all = {r["subject"]: r["object"] for r in kg["relations"]
                if r["predicate"] == "replaced_by"}

    have = collections.Counter(e["code"] for e in ents.values())
    print(f"  graph: {len(ents):,} entities  " +
          "  ".join(f"{c} {have.get(c, 0)}" for c, _ in PAIRS) +
          "  " + "  ".join(f"{n} {have.get(n, 0)}" for _, n in PAIRS))
    for c, n in PAIRS:
        if not have.get(c) or not have.get(n):
            print(f"  FAIL {c}->{n}: one side is empty. Run build_old_codes.py "
                  f"(stage A0) first.")
            return 1

    # Bodies are not stored on the entity (it keeps only `chars`), so the body
    # variant reads them back from the section parquets the graph was built
    # from. Line 3 onward, matching build_legal_kg's own record contract.
    bodies = {}
    import glob
    for p in sorted(glob.glob(os.path.join(os.path.dirname(a.kg) or ".",
                                           "..", "clean",
                                           "*__sections.parquet"))):
        import pyarrow.parquet as pq
        code = os.path.basename(p).split("__")[0]
        d = pq.read_table(p, columns=["id", "text"]).to_pydict()
        for i, t in zip(d["id"], d["text"]):
            lines = t.split("\n")
            bodies[f"{code}:{i.split(':')[-1]}"] = "\n".join(lines[3:]).strip()
    print(f"  bodies loaded for {len(bodies):,} sections")

    def field_docs(code, field):
        if field == "body":
            return {k: bodies.get(k, "") for k, e in ents.items()
                    if e["code"] == code}
        return {k: e["heading"] for k, e in ents.items() if e["code"] == code}

    # ---- validate on IPC->BNS ------------------------------------------
    gold = {k: v for k, v in gold_all.items()
            if k in ents and base(v) in {base(x) for x in ents
                                         if x.startswith("bns:")}}
    print(f"\n  validation set: {len(gold)} of {len(gold_all)} verified pairs "
          f"have both ends in the graph")

    cache, results = {}, {}
    for field in ("body", "heading"):
        for code in [c for p in PAIRS for c in p]:
            cache[(code, field)] = tfidf(field_docs(code, field))
    for name in ("body", "heading", "combined"):
        if name == "combined":
            b = best_matches(cache[("ipc", "body")], cache[("bns", "body")])
            h = best_matches(cache[("ipc", "heading")], cache[("bns", "heading")])
            pred = {}
            for k in set(b) | set(h):
                cand = collections.defaultdict(float)
                if k in b:
                    cand[b[k][0]] += b[k][1]
                if k in h:
                    cand[h[k][0]] += h[k][1]
                t = max(cand.items(), key=lambda x: x[1])
                pred[k] = (t[0], t[1] / 2, min(b.get(k, (0, 0, 9))[2],
                                               h.get(k, (0, 0, 9))[2]))
        else:
            pred = best_matches(cache[("ipc", name)], cache[("bns", name)])
        ok, n = score_config(pred, gold)
        results[name] = (pred, ok, n)
        print(f"    {name:9s} precision@1 {ok:>3}/{n:<3} = "
              f"{100*ok/max(1,n):5.1f}%")

    winner = max(results, key=lambda k: results[k][1] / max(1, results[k][2]))
    pred, ok, n = results[winner]
    prec = ok / max(1, n)
    print(f"\n  best: {winner}  {100*prec:.1f}%")

    # margin sweep, so the operating point is chosen from data
    print("\n  margin   kept   precision")
    for m in (0.0, 0.10, 0.20, 0.30, 0.40, 0.50):
        kept = {k: v for k, v in pred.items() if v[2] >= m}
        o2, n2 = score_config(kept, gold)
        print(f"   {m:5.2f}   {n2:>4}   {100*o2/max(1,n2):5.1f}%")

    if a.min_margin:
        pred = {k: v for k, v in pred.items() if v[2] >= a.min_margin}
        ok, n = score_config(pred, gold)
        prec = ok / max(1, n)
        print(f"\n  at --min-margin {a.min_margin}: {100*prec:.1f}% "
              f"on {n} pairs")

    out = {"method": winner, "min_margin": a.min_margin,
           "validation": {"pairs": n, "correct": ok, "precision": round(prec, 4),
                          "gate": a.min_precision},
           "mappings": {}}

    # ---- the gate --------------------------------------------------------
    if prec < a.min_precision:
        print(f"\n  GATE FAILED: {100*prec:.1f}% < {100*a.min_precision:.0f}% "
              f"required.\n  Writing EMPTY mappings. A missing mapping costs "
              f"an annotation; a wrong one\n  teaches false law at training "
              f"weight and cannot be removed after a pack.")
        out["gate_failed"] = True
        json.dump(out, io.open(a.out, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print(f"  wrote {a.out}")
        return 1 if a.strict else 0

    # ---- apply to the unknown pairs --------------------------------------
    print()
    for code, new in PAIRS:
        if code == "ipc":
            continue
        if winner == "combined":
            b = best_matches(cache[(code, "body")], cache[(new, "body")])
            h = best_matches(cache[(code, "heading")], cache[(new, "heading")])
            p = {}
            for k in set(b) | set(h):
                cand = collections.defaultdict(float)
                if k in b:
                    cand[b[k][0]] += b[k][1]
                if k in h:
                    cand[h[k][0]] += h[k][1]
                t = max(cand.items(), key=lambda x: x[1])
                p[k] = (t[0], t[1] / 2, min(b.get(k, (0, 0, 9))[2],
                                            h.get(k, (0, 0, 9))[2]))
        else:
            p = best_matches(cache[(code, winner)], cache[(new, winner)])
        p = {k: v for k, v in p.items() if v[2] >= a.min_margin}
        out["mappings"][f"{code}_{new}"] = {
            k.split(":")[-1]: {"to": v[0].split(":")[-1],
                               "score": round(v[1], 4),
                               "margin": round(v[2], 4)}
            for k, v in sorted(p.items())}
        print(f"  {code}->{new}: {len(p)} of {have[code]} sections mapped "
              f"({100*len(p)/max(1,have[code]):.0f}% coverage)")

    json.dump(out, io.open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\n  wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
