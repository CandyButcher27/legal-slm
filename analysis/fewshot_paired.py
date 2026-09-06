#!/usr/bin/env python3
"""
fewshot_paired.py — is the k=0 vs k=3 difference real, or is n=60 too small?

    python analysis/fewshot_paired.py
    python analysis/fewshot_paired.py --a data/r1/reports/kit/gpt2-medium_k0.json \
                                      --b data/r1/reports/kit/gpt2-medium_k3.json

WHY THIS EXISTS

Reading per-task accuracy deltas off a log produced two wrong claims in a row.
First "at or below k=0 on nine of nine tasks", from a log read before the later
tasks landed; the finished run is six up, six down, one flat, mean -0.8. Then
`illustration:ipc` was flagged as a real loss on the strength of -10.9 points.

Both mistakes have the same cause: a percentage delta on 55 to 60 items looks
authoritative and is not. One item is 1.7 points at n=60, so a ten-point swing
is six items.

The runs are PAIRED -- the same items, the same order, scored twice -- so the
right test is McNemar's, on the count of items that flipped in each direction,
not a comparison of two rates. Exact binomial rather than the chi-square
approximation, because the discordant counts here are single digits.

WHAT IT SHOWS: only `illustration:bsa` reaches p < 0.05, and it is a GAIN.
`code_id`, whose 18-point drop prompted a whole mechanism investigation, is
p = 0.061. Across 13 tasks a Bonferroni threshold is 0.0038 and nothing clears
it. At this sample size the kit cannot establish a few-shot effect on any
single task -- which is a statement about the instrument, not evidence that the
effect is absent.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
from datetime import datetime
from math import comb

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def mcnemar_exact(lost, gained):
    """Two-sided exact test on the discordant pairs.

    Under the null a flip is equally likely in either direction, so the
    discordant count is binomial(n, 0.5). Concordant items carry no
    information about a change and are correctly excluded.
    """
    n = lost + gained
    if n == 0:
        return 1.0
    k = min(lost, gained)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default=os.path.join("data", "r1", "reports", "kit",
                                                "ours_k0.json"))
    ap.add_argument("--b", default=os.path.join("data", "r1", "reports", "kit",
                                                "ours_k3.json"))
    ap.add_argument("--out", default=os.path.join("data", "r1", "reports",
                                                  "fewshot_paired.json"))
    ap.add_argument("--md", default=os.path.join("analysis",
                                                 "fewshot_paired.md"))
    a = ap.parse_args()

    A = json.load(io.open(a.a, encoding="utf-8"))
    B = json.load(io.open(a.b, encoding="utf-8"))
    if A.get("items_sha256_16") != B.get("items_sha256_16"):
        sys.exit(f"different item sets: {A.get('items_sha256_16')} vs "
                 f"{B.get('items_sha256_16')} — not comparable")
    pa, pb = A["per_item"], B["per_item"]
    if len(pa) != len(pb):
        sys.exit(f"{len(pa)} vs {len(pb)} items — not paired")

    tasks = {}
    for x, y in zip(pa, pb):
        if x["task"] != y["task"]:
            sys.exit("per_item order differs between runs — not paired")
        t = tasks.setdefault(x["task"], {"lost": 0, "gained": 0, "n": 0})
        t["n"] += 1
        if x["correct"] and not y["correct"]:
            t["lost"] += 1
        elif not x["correct"] and y["correct"]:
            t["gained"] += 1

    rows = []
    for t, v in tasks.items():
        v = dict(v, task=t, net=v["gained"] - v["lost"],
                 p=round(mcnemar_exact(v["lost"], v["gained"]), 4))
        v["significant_uncorrected"] = v["p"] < 0.05
        rows.append(v)
    rows.sort(key=lambda r: r["net"])
    bonf = round(0.05 / len(rows), 4)

    doc = {"generated": datetime.now().isoformat(timespec="seconds"),
           "a": a.a, "b": a.b, "model": A.get("model"),
           "items_sha256_16": A.get("items_sha256_16"),
           "n_tasks": len(rows), "bonferroni_threshold": bonf,
           "any_survives_correction": any(r["p"] < bonf for r in rows),
           "per_task": rows,
           "note": ("paired McNemar exact on flip counts. A percentage delta "
                    "on 60 items is six items per ten points and should not be "
                    "read as an effect.")}

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(doc, io.open(a.out, "w", encoding="utf-8"), indent=1)

    L = ["# Few-shot, tested rather than eyeballed\n",
         f"`analysis/fewshot_paired.py` · {A.get('model')} · "
         f"items `{A.get('items_sha256_16')}` · {doc['generated']}\n",
         "\nPaired McNemar exact test on the items that changed. Concordant "
         "items carry no information about a change and are excluded.\n",
         "\n| task | n | lost | gained | net | p |", "|---|---|---|---|---|---|"]
    for r in rows:
        star = " **" if r["p"] < 0.05 else ""
        L.append(f"| {r['task']} | {r['n']} | {r['lost']} | {r['gained']} | "
                 f"{r['net']:+d} | {r['p']:.3f}{star} |")
    L.append(f"\nBonferroni threshold across {len(rows)} tasks: **{bonf}**. "
             f"{'Nothing clears it.' if not doc['any_survives_correction'] else ''}\n")
    io.open(a.md, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L[4:]))
    print(f"\nwrote {a.out}\nwrote {a.md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
