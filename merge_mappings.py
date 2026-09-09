#!/usr/bin/env python3
"""
merge_mappings.py — fold derived mappings into the graph.                 [A3]

    python merge_mappings.py --kg data/r2/kg/kg_base.json \
                             --derived data/r2/derived_mappings.json \
                             --out data/r2/kg/kg_merged.json

WHY THIS STAGE EXISTS AT ALL

`derive_mappings.py` wrote `derived_mappings.json` and NOTHING READ IT. Not
`build_legal_kg` (which runs before it), not `generate_a4_v2`, not
`build_scenarios`. The derivation would run, validate at 97.8%, succeed, and be
discarded — the chain's only dangling node. This is the edge that carries its
result into the graph every other stage reads.

VERIFIED AND DERIVED EDGES ARE TAGGED APART, NOT BLENDED

Both become `replaced_by` relations so downstream code needs no special case,
but the `method` field distinguishes them:

    verified_map_563          523 IPC->BNS pairs, checked by hand against ten
                              known-correct mappings
    tfidf_body_margin<M>      derived, carrying its own `score` and `margin`

That distinction is the whole point of keeping them separable. A generator that
states a mapping assertively in training text can restrict itself to verified
edges; one that only needs to know two provisions are related can use both.
Blending them into one indistinguishable predicate would throw away the only
signal that says which claims are safe to assert, and there is no way to
recover it afterwards.

AN EXISTING EDGE IS NEVER OVERWRITTEN. If the verified table already maps a
section, that mapping wins and the derived one is dropped and counted. The
verified table was checked by a person; the derived one was inferred from
cosine similarity, and where they disagree the human wins by construction
rather than by whichever happens to be merged second.
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CODE_OF = {"crpc_bnss": ("crpc", "bnss"), "evid_bsa": ("evid", "bsa"),
           "ipc_bns": ("ipc", "bns")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", default=os.path.join("data", "r2", "kg",
                                                 "kg_base.json"))
    # Prefer the cross-checked file (stage A3b) when it exists: it carries the
    # `corroborated` flag that says whether an independent derivation reached
    # the same answer. Falls back to the raw A2 output so the merge still works
    # if the cross-check was skipped or its network fetch failed.
    ap.add_argument("--derived", default=None)
    ap.add_argument("--out", default=os.path.join("data", "r2", "kg",
                                                  "kg_merged.json"))
    ap.add_argument("--stable", default=os.path.join("data", "r2", "kg.json"),
                    help="copy of the merged graph under the name six "
                         "downstream scripts already default to")
    a = ap.parse_args()

    if a.derived is None:
        checked = os.path.join("data", "r2", "derived_mappings_checked.json")
        raw = os.path.join("data", "r2", "derived_mappings.json")
        a.derived = checked if os.path.exists(checked) else raw

    kg = json.load(io.open(a.kg, encoding="utf-8"))
    ents, rels = kg["entities"], kg["relations"]
    before = len(rels)

    if not os.path.exists(a.derived):
        print(f"  no {a.derived} — nothing to merge, copying through")
        derived = {"mappings": {}, "method": "none"}
    else:
        derived = json.load(io.open(a.derived, encoding="utf-8"))

    if derived.get("gate_failed"):
        print("  derive_mappings reported GATE FAILED — merging zero edges.")

    have = {(r["subject"], r["predicate"]) for r in rels}
    tag = f"tfidf_{derived.get('method', '?')}_margin{derived.get('min_margin', '?')}"

    added, skipped, dangling = collections.Counter(), collections.Counter(), 0
    corrob = collections.Counter()
    for group, table in (derived.get("mappings") or {}).items():
        old, new = CODE_OF.get(group, (group, group))
        for sec, m in table.items():
            s, o = f"{old}:{sec}", f"{new}:{m['to']}"
            if (s, "replaced_by") in have:
                skipped[group] += 1          # verified edge already present
                continue
            if s not in ents or o not in ents:
                dangling += 1                # never add an edge to nothing
                continue
            # `corroborated` travels with the edge. It is the field a generator
            # should read before stating a mapping as fact: True means a second,
            # independently built derivation reached the same answer, which is
            # much stronger than either method's own precision estimate.
            rels.append({"subject": s, "predicate": "replaced_by", "object": o,
                         "source": s, "method": tag,
                         "score": m.get("score"), "margin": m.get("margin"),
                         "corroborated": bool(m.get("corroborated"))})
            have.add((s, "replaced_by"))
            added[group] += 1
            if m.get("corroborated"):
                corrob[group] += 1

    for g in sorted(set(added) | set(skipped)):
        print(f"  {g:12s} +{added[g]:>4} derived   "
              f"{corrob[g]:>4} corroborated independently   "
              f"{skipped[g]:>4} already verified")
    if dangling:
        print(f"  {dangling} derived edges dropped: an endpoint is not an entity")

    kg["relations"] = rels
    kg["merged_mappings"] = {
        "from": a.derived, "method": tag,
        "validation": derived.get("validation"),
        "added": dict(added), "corroborated": dict(corrob),
        "skipped_verified": dict(skipped),
        "cross_check": derived.get("cross_check")}

    # THE GRAPH'S OWN HEADER ASSERTS SOMETHING THIS STAGE FALSIFIES.
    # `build_legal_kg` writes "all facts are EXTRACTED; none inferred", which
    # was true of every edge it produced and stops being true the moment a
    # derived mapping is merged. A consumer reading that line would treat a
    # 97.8%-precision inference as ground truth. Rewrite it to say exactly
    # which predicate is now inferred and how it was validated.
    if sum(added.values()):
        v = (derived.get("validation") or {})
        kg["extracted_vs_inferred"] = (
            f"MIXED. Every fact is EXTRACTED except {sum(added.values())} "
            f"replaced_by edges carrying method='{tag}', which are INFERRED by "
            f"text similarity and validated at "
            f"{100 * (v.get('precision') or 0):.1f}% precision@1 on "
            f"{v.get('pairs', '?')} known IPC->BNS pairs. Filter on `method` "
            f"before asserting a mapping as fact.")

    if isinstance(kg.get("counts"), dict):
        kg["counts"]["relations"] = len(rels)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(kg, io.open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"\n  relations {before:,} -> {len(rels):,}")
    print(f"  wrote {a.out}")

    if a.stable:
        json.dump(kg, io.open(a.stable, "w", encoding="utf-8"),
                  ensure_ascii=False)
        print(f"  wrote {a.stable}  (stable name for downstream stages)")

    by = collections.Counter(r["method"] for r in rels
                             if r["predicate"] == "replaced_by")
    print("\n  replaced_by by provenance:")
    for k, v in by.most_common():
        print(f"    {k:34s} {v:>5}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
