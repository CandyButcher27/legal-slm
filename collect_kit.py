#!/usr/bin/env python3
"""
collect_kit.py — merge every kit, scenario and returned result into one table.

    python collect_kit.py
    python collect_kit.py --returned returned --md KIT_RESULTS.md

`collect_results.py` merges the Round 1 reports and `collect_generation.py` the
per-model generations. Neither reads the kit or the scenario outputs, and
neither can read what colleagues send back. This does all three.

IT REFUSES TO MERGE INCOMPARABLE RUNS. Every kit result records
`items_sha256_16`, the hash of the item file it was scored against. Results
built on different item sets are excluded and named, not quietly averaged. That
is not hypothetical: the gate ran once with our model scored on 1,592 items and
the control on 1,523, so the two halves of a comparison answered different
questions, and only the recorded hash revealed it.

MODEL NAMES ARE CANONICALISED FIRST. Six scripts wrote identifiers
independently and none agreed -- the same three models appear under eight
strings. Merging on the raw string produces eight rows with holes in them,
which reads as missing measurements rather than as a naming fault.

MISSING IS REPORTED, NOT OMITTED. A model in the expected list with no result
appears as a blank row. A table that only shows what was run cannot tell you
what was not.
"""
from __future__ import annotations

import argparse
import collections
import glob
import io
import json
import os
import sys
from datetime import datetime

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_names import EXPECTED, canon, short  # noqa: E402


def reference_sha(items_path):
    """The item file ON DISK is the authority, not a majority vote.

    A first version took the most common hash among the results, which chose
    the OLD item set because two stale files outnumbered the one current run --
    and then excluded the only result that was actually comparable. Old results
    always outnumber new ones during a rebuild, so majority is exactly the
    wrong rule.
    """
    import hashlib
    if not os.path.exists(items_path):
        return None
    raw = io.open(items_path, encoding="utf-8").read()
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def load_kit(paths, ref=None):
    runs, rejected = {}, []
    shas = collections.Counter()
    for p in paths:
        try:
            d = json.load(io.open(p, encoding="utf-8"))
        except Exception as e:
            rejected.append((p, f"unreadable: {type(e).__name__}"))
            continue
        if "results" not in d:
            continue
        shas[d.get("items_sha256_16", "(none)")] += 1
        runs[(canon(d.get("model", "?")), d.get("k", 0))] = {
            "path": p, "sha": d.get("items_sha256_16"),
            "n_items": d.get("n_items"), "results": d["results"]}
    # the item file on disk decides; fall back to majority only if it is absent
    if ref is None:
        ref = shas.most_common(1)[0][0] if shas else None
    keep = {}
    for k, v in runs.items():
        if v["sha"] != ref:
            rejected.append((v["path"],
                             f"items {v['sha']} != reference {ref}"))
        else:
            keep[k] = v
    return keep, ref, rejected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=os.path.join(
        "shared_eval_v3", "kit_v2_items.json"),
        help="the item file that defines which runs are comparable")
    ap.add_argument("--kit-dir", default=os.path.join("data", "r1", "reports", "kit"))
    ap.add_argument("--returned", default="returned",
                    help="directory holding results sent back by colleagues")
    ap.add_argument("--scenario-glob", default=os.path.join(
        "data", "r1", "reports", "scenario_*.json"))
    ap.add_argument("--out", default=os.path.join("data", "r1", "reports",
                                                  "kit_results.json"))
    ap.add_argument("--md", default="KIT_RESULTS.md")
    a = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(a.kit_dir, "*.json")))
    paths += sorted(glob.glob(os.path.join(a.returned, "**", "*.json"),
                              recursive=True))
    runs, ref, rejected = load_kit(paths, reference_sha(a.items))
    print(f"reference item set: {ref}  (from {a.items})")
    print(f"  merged   {len(runs)} run(s)")
    for p, why in rejected:
        print(f"  EXCLUDED {os.path.basename(p)} — {why}")

    tasks = sorted({t for v in runs.values() for t in v["results"]})
    models = sorted({m for m, _ in runs}, key=lambda x: (not x.startswith("ours"), x))
    shots = sorted({k for _, k in runs})

    # ---- scenario results -------------------------------------------------
    scen = {}
    for p in sorted(glob.glob(a.scenario_glob)):
        try:
            d = json.load(io.open(p, encoding="utf-8"))
        except Exception:
            continue
        scen[canon(d.get("model", "?"))] = d.get("summary", {})

    doc = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "reference_items_sha256_16": ref,
        "merged_runs": len(runs),
        "excluded": [{"file": os.path.basename(p), "why": w}
                     for p, w in rejected],
        "why_excluded_not_averaged": (
            "a run scored on a different item set answers different questions. "
            "The gate once compared our model on 1,592 items against a control "
            "on 1,523, and only the recorded hash revealed it."),
        "random_baseline": 0.25,
        "tasks": tasks,
        "by_model": {},
        "scenario": scen,
        "not_yet_run": [m for m in EXPECTED
                        if not any(mm == m for mm, _ in runs)],
    }
    for m in models:
        doc["by_model"][m] = {
            f"k{k}": {t: runs[(m, k)]["results"][t]["accuracy"]
                      for t in runs[(m, k)]["results"]}
            for k in shots if (m, k) in runs}

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(doc, io.open(a.out, "w", encoding="utf-8"), indent=1)
    print(f"\nwrote {a.out}")

    # ---- rendered table ---------------------------------------------------
    L = ["# Kit results\n",
         f"Item set `{ref}` · {len(runs)} runs · random baseline 25%\n"]
    for k in shots:
        cols = [m for m in models if (m, k) in runs]
        if not cols:
            continue
        L.append(f"\n## k = {k}\n")
        L.append("| task | " + " | ".join(short(c) for c in cols) + " | margin |")
        L.append("|---" * (len(cols) + 2) + "|")
        for t in tasks:
            vals = []
            for c in cols:
                r = runs[(c, k)]["results"].get(t)
                vals.append(f"{100*r['accuracy']:.1f}%" if r else "–")
            ours = next((c for c in cols if c.startswith("ours")), None)
            best_ext = [c for c in cols if not c.startswith("ours")]
            mg = "–"
            if ours and best_ext and t in runs[(ours, k)]["results"]:
                o = runs[(ours, k)]["results"][t]["accuracy"]
                e = max(runs[(c, k)]["results"][t]["accuracy"]
                        for c in best_ext if t in runs[(c, k)]["results"])
                mg = f"{100*(o-e):+.1f}"
            L.append(f"| {t} | " + " | ".join(vals) + f" | {mg} |")
    if doc["not_yet_run"]:
        L.append("\n## Not yet run\n")
        for m in doc["not_yet_run"]:
            L.append(f"- `{m}`")
    if rejected:
        L.append("\n## Excluded\n")
        for p, w in rejected:
            L.append(f"- `{os.path.basename(p)}` — {w}")
        L.append("\nExcluded rather than averaged: a run scored on a different "
                 "item set answers different questions.")
    io.open(a.md, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"wrote {a.md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
