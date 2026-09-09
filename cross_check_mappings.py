#!/usr/bin/env python3
"""
cross_check_mappings.py — corroborate derived mappings independently.   [A3b]

    python cross_check_mappings.py --derived data/r2/derived_mappings.json \
                                   --out data/r2/derived_mappings_checked.json

WHY A SECOND OPINION IS WORTH MORE THAN A BETTER SINGLE ESTIMATE

`derive_mappings.py` infers CrPC->BNSS and Evidence->BSA by TF-IDF cosine and
validates at 97.8% precision@1 on the 499 known IPC->BNS pairs. That number is
honest but it is one method grading itself on a related task, and it leaves
roughly 14 wrong mappings across 640 -- each of which becomes a confidently
stated falsehood in generated training text.

`indiacode.ecourtsindia.com/data/mapping.csv` publishes 2,016 old->new rows,
CC BY 4.0, no key. It is NOT an official concordance -- it carries its own
`score` column and its documentation says the rows are text-similarity
measurements -- so it cannot be used as ground truth. What it CAN do is
disagree with us. Two methods built independently from different code, tuned
differently, agreeing on a mapping is far stronger evidence than either one's
self-reported precision, because a shared error would have to be a shared
SYSTEMATIC error rather than a shared coincidence.

Measured on the first run:

    their ipc->bns on our 523 hand-verified pairs   467/487 = 95.9%
    ours  same task, unfiltered                               88.2%
    ours  at the margin 0.30 operating point                   97.8%

    crpc->bnss   overlap 450   agree 449 = 99.8%   1 disagreement
    iea->bsa     overlap 158   agree 158 = 100.0%  0 disagreements

The lone disagreement was CrPC s.54 (ours BNSS 53, theirs 52, their own
confidence 0.4698). One row to look at by hand is a review queue; 640 rows to
take on trust is not.

WHAT THIS STAGE DOES AND DOES NOT CHANGE

It does not overrule our derivation. Ours scores higher on the only task with
real ground truth, so where the two disagree ours is kept and the row is
flagged. What the stage adds is a `corroborated` field, so a downstream
generator can state the doubly-confirmed mappings assertively and hedge or skip
the rest -- the same separation `merge_mappings.py` already maintains between
verified and derived edges.

External-only rows -- mappings the external table has that our margin filter
discarded -- are offered under `external_only` and are NOT merged by default.
They are single-source by definition, which is the property this stage exists
to avoid, so adopting them needs `--adopt-external` and a deliberate decision.

FETCHING FAILS SOFT. This runs inside an unattended chain. A network error
reuses the cached CSV if one is present and otherwise passes the derived file
through unchanged with every mapping marked uncorroborated, exit 0. Losing
corroboration degrades the run; aborting it at 2am loses the night.
"""
from __future__ import annotations

import argparse
import collections
import csv
import io
import json
import os
import sys
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

URL = "https://indiacode.ecourtsindia.com/data/mapping.csv"
# their act code -> ours
ACT = {"ipc": "ipc", "crpc": "crpc", "iea": "evid",
       "bns": "bns", "bnss": "bnss", "bsa": "bsa"}


def base(s):
    """`bnss:35`, `318(4)`, ` 35 ` -> `35`. Granularity, not identity."""
    s = str(s or "").split(":")[-1].split("(")[0].strip()
    p = s.split()
    return p[0].strip() if p else ""


def fetch(path, timeout):
    """Return True if `path` holds a usable CSV afterwards."""
    if os.path.exists(path) and os.path.getsize(path) > 10_000:
        print(f"  using cached {path}")
        return True
    try:
        req = urllib.request.Request(
            URL, headers={"User-Agent": "legal-slm corpus build (research)"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read().decode("utf-8", "replace")
        if len(data) < 10_000 or "from_act" not in data.split("\n")[0]:
            print("  fetch returned something unexpected; ignoring it")
            return False
        io.open(path, "w", encoding="utf-8").write(data)
        print(f"  fetched {URL} -> {path} ({len(data.splitlines()):,} lines)")
        return True
    except Exception as e:
        print(f"  fetch FAILED ({type(e).__name__}: {str(e)[:90]})")
        return False


def load_external(path):
    out = {}
    for r in csv.DictReader(io.open(path, encoding="utf-8")):
        a, b = ACT.get(r["from_act"]), ACT.get(r["to_act"])
        k, v = base(r["from_num"]), base(r["to_num"])
        if a and b and k and v:                    # skips the income-tax rows
            try:
                sc = float(r.get("score") or 0)
            except ValueError:
                sc = 0.0
            out.setdefault(f"{a}_{b}", {})[k] = (v, sc, r.get("relation", ""))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--derived", default=os.path.join(
        "data", "r2", "derived_mappings.json"))
    ap.add_argument("--kg", default=os.path.join("data", "r2", "kg",
                                                 "kg_base.json"))
    ap.add_argument("--csv", default=os.path.join(
        "data", "r2", "mapping_ecourtsindia.csv"))
    ap.add_argument("--out", default=os.path.join(
        "data", "r2", "derived_mappings_checked.json"))
    ap.add_argument("--timeout", type=int, default=45)
    ap.add_argument("--adopt-external", action="store_true",
                    help="also emit mappings only the external table has. They "
                         "are single-source, which is what this stage exists "
                         "to avoid; off by default.")
    a = ap.parse_args()

    d = json.load(io.open(a.derived, encoding="utf-8"))
    d.setdefault("mappings", {})

    if not fetch(a.csv, a.timeout):
        print("  no external table — passing through, nothing corroborated")
        for tbl in d["mappings"].values():
            for m in tbl.values():
                m["corroborated"] = False
        d["cross_check"] = {"available": False}
        json.dump(d, io.open(a.out, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print(f"  wrote {a.out}")
        return 0

    ext = load_external(a.csv)
    print("  external table: " +
          "  ".join(f"{k} {len(v)}" for k, v in sorted(ext.items())))

    # ---- sanity: score the external table on OUR hand-verified pairs -------
    # Run every time rather than trusted from the docstring: if the upstream
    # file changes, this is the number that would notice.
    report = {"available": True, "source": URL}
    if os.path.exists(a.kg):
        kg = json.load(io.open(a.kg, encoding="utf-8"))
        gold = {r["subject"].split(":")[-1]: base(r["object"])
                for r in kg["relations"]
                if r["predicate"] == "replaced_by"
                and r.get("method") == "verified_map_563"}
        t = ext.get("ipc_bns", {})
        ok = sum(1 for k, g in gold.items() if k in t and t[k][0] == g)
        n = sum(1 for k in gold if k in t)
        report["external_on_verified"] = {
            "correct": ok, "pairs": n, "precision": round(ok / max(1, n), 4)}
        print(f"  external ipc->bns on {len(gold)} hand-verified pairs: "
              f"{ok}/{n} = {100*ok/max(1,n):.1f}%")

    # ---- corroborate ------------------------------------------------------
    disagreements, summary = [], {}
    for group, tbl in d["mappings"].items():
        e = ext.get(group, {})
        agree = miss = 0
        for sec, m in tbl.items():
            got = e.get(sec)
            if got is None:
                m["corroborated"] = False
                miss += 1
            elif got[0] == base(m["to"]):
                m["corroborated"] = True
                m["external_score"] = got[1]
                agree += 1
            else:
                m["corroborated"] = False
                m["external_says"] = got[0]
                m["external_score"] = got[1]
                disagreements.append(
                    {"group": group, "section": sec, "ours": m["to"],
                     "theirs": got[0], "their_score": got[1],
                     "our_margin": m.get("margin")})
        overlap = agree + len(
            [1 for x in disagreements if x["group"] == group])
        summary[group] = {"ours": len(tbl), "external": len(e),
                          "overlap": overlap, "agree": agree,
                          "not_in_external": miss}
        print(f"\n  {group}: ours {len(tbl)}, external {len(e)}, "
              f"overlap {overlap}")
        print(f"     CORROBORATED {agree}/{max(1,overlap)} = "
              f"{100*agree/max(1,overlap):.1f}%     "
              f"{miss} not present externally")

        if a.adopt_external:
            add = {k: v for k, v in e.items() if k not in tbl}
            d.setdefault("external_only", {})[group] = {
                k: {"to": v[0], "external_score": v[1], "corroborated": False,
                    "single_source": True} for k, v in sorted(add.items())}
            print(f"     + {len(add)} external-only offered "
                  f"(single-source, tagged)")

    if disagreements:
        print(f"\n  REVIEW QUEUE — {len(disagreements)} disagreement(s). "
              f"Ours is kept; a human should settle these:")
        for x in disagreements:
            print(f"     {x['group']} s.{x['section']}: ours {x['ours']}, "
                  f"theirs {x['theirs']} (their score {x['their_score']}, "
                  f"our margin {x['our_margin']})")
    else:
        print("\n  no disagreements")

    report["summary"] = summary
    report["disagreements"] = disagreements
    d["cross_check"] = report

    json.dump(d, io.open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\n  wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
