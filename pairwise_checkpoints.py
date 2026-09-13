#!/usr/bin/env python3
"""Compare slot-2 checkpoints against EACH OTHER, not just against the base.

WHY
---
`select_checkpoint.py` tests every candidate against the pre-registered base and
picks the highest extraction score. That is the right rule when the series is
stable. This one is not:

    extraction  36 -> 50 -> 36 -> 22 -> 32     across 37 minutes of DECAYING lr
    invention  17.3 -> 0.5 -> 4.6 -> 9.8 -> 4.3

A smoothly annealing model should not move like that, and taking the maximum of
a volatile series selects noise. `step077324` beats the base at p = 4.13e-05 --
but the decision is between candidates, so the test that matters is whether it
beats its NEIGHBOURS.

Two readings with opposite consequences, and this distinguishes them:

  - the metric is brittle at n=90. pass@k already showed this model solves ZERO
    scenarios reliably, so most items sit near a decision boundary and small
    weight changes flip many at once. Then the series is noise about a flat
    mean, neighbouring checkpoints do not differ significantly, and the honest
    choice is the one that is best on the OTHER axes.
  - the decay genuinely destabilises the model, 077324 is a real optimum, and
    neighbouring pairs differ significantly.

    python pairwise_checkpoints.py --reports <dir with extr_*.json scen_*.json>
"""
import argparse, glob, io, json, os, sys
from math import comb

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def exact_mcnemar(a, b, key):
    """Two-sided exact McNemar on the discordant pairs only.

    Exact rather than chi-square: with ~20 discordant items the asymptotic
    approximation is not trustworthy, and this project has already had an
    unpaired test say "not significant" where the paired exact test gave
    p = 0.0004.
    """
    ks = sorted(set(a) & set(b))
    a_only = sum(1 for i in ks if a[i].get(key) and not b[i].get(key))
    b_only = sum(1 for i in ks if b[i].get(key) and not a[i].get(key))
    n = a_only + b_only
    if not n:
        return a_only, b_only, 1.0, len(ks)
    p = sum(comb(n, i) for i in range(0, min(a_only, b_only) + 1)) / 2 ** n * 2
    return a_only, b_only, min(1.0, p), len(ks)


def load(path, idkey=None):
    d = json.load(io.open(path, encoding="utf-8"))
    r = d.get("items") or d.get("scenarios") or []
    if idkey:
        return {x[idkey]: x for x in r}
    return {x.get("id", i): x for i, x in enumerate(r)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", required=True)
    ap.add_argument("--base-extr", default=None)
    a = ap.parse_args()

    ex = {os.path.basename(f)[5:-5]: f
          for f in sorted(glob.glob(os.path.join(a.reports, "extr_*.json")))}
    sc = {os.path.basename(f)[5:-5]: f
          for f in sorted(glob.glob(os.path.join(a.reports, "scen_*.json")))}
    names = [n for n in ex if n in sc]
    if len(names) < 2:
        raise SystemExit("need at least two candidates; found %s" % names)

    # order along the LR axis: predecay, then by step, then final
    def rank(n):
        if n.startswith("predecay"):
            return (0, 0)
        if n.startswith("step"):
            return (1, int("".join(c for c in n if c.isdigit())))
        return (2, 0)
    names.sort(key=rank)

    print("\n  EXTRACTION, each candidate vs the NEXT along the decay\n")
    print("  %-24s %6s %6s %10s %7s" % ("pair", "A only", "B only", "p", "n"))
    for i in range(len(names) - 1):
        A, B = names[i], names[i + 1]
        ao, bo, p, n = exact_mcnemar(load(ex[A]), load(ex[B]), "correct")
        flag = "DIFFERENT" if p < 0.05 else "indistinguishable"
        print("  %-24s %6d %6d %10.4g %7d   %s"
              % ("%s -> %s" % (A[:9], B[:9]), ao, bo, p, n, flag))

    # the winner against every other candidate, not just its neighbour
    best = max(names, key=lambda n: sum(1 for x in load(ex[n]).values()
                                        if x.get("correct")))
    print("\n  %s vs EVERY other candidate (extraction)\n" % best)
    print("  %-24s %6s %6s %10s" % ("pair", "best", "other", "p"))
    for n in names:
        if n == best:
            continue
        ao, bo, p, _ = exact_mcnemar(load(ex[best]), load(ex[n]), "correct")
        print("  %-24s %6d %6d %10.4g %s"
              % ("%s vs %s" % (best[:9], n[:9]), ao, bo, p,
                 "  <- significant" if p < 0.05 else ""))

    print("\n  SCENARIO correct-section, and the invention rate\n")
    print("  %-14s %9s %9s %9s" % ("candidate", "correct", "invented", "rate"))
    for n in names:
        rows = list(load(sc[n], "n").values())
        em = sum(r.get("sections_emitted") or 0 for r in rows)
        rl = sum(r.get("sections_real") or 0 for r in rows)
        cs = sum(1 for r in rows if r.get("correct_section"))
        print("  %-14s %5d/%-3d %5d/%-3d %8.1f%%"
              % (n, cs, len(rows), em - rl, em, 100 * (em - rl) / max(1, em)))

    print("\n  If neighbouring pairs are indistinguishable, the series is noise")
    print("  about a flat mean and the maximum is not a finding. Choose on the")
    print("  axis that IS separable -- invention rate -- and say so.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
