#!/usr/bin/env python3
"""pass@k for legal section identification, from repeated sampling.

WHY THIS METRIC, ON THIS TASK
-----------------------------
Session 9 introduces pass@k as HumanEval's metric: sample a model k times and
ask whether ANY attempt passes a symbolic check. The lecture's framing is that
the check is a real interpreter running unit tests, which is strictly stronger
than GSM8K's regex-and-string-match.

Our scenario task has the same shape with a different checker. The model reads
a fact pattern and names the BNS section that applies; `scenario_eval` then
compares the emitted section numbers against the expected one. That comparison
is deterministic and symbolic -- it is section-number equality, not a judgement
-- so the neural/symbolic split pass@k assumes is present here exactly as it is
in HumanEval, and the estimator transfers unchanged.

The metric earns its place because the single-sample number is misleading on
this task. Five seeds at temperature 0.8 gave 13.54% +/- 2.88 with an 8.4-point
spread, so ONE sampled run cannot distinguish two models that differ by less
than about six points. pass@k separates two things that a single run confounds:
how often the model is right on any given attempt, and whether the right answer
is available in its distribution at all.

THE ESTIMATOR IS THE UNBIASED ONE, NOT THE NAIVE ONE. Computing "fraction of
problems where at least one of our n samples was correct" and calling it
pass@n is biased upward for k < n, because it reuses the same samples. The
Codex estimator corrects for this:

    pass@k = E_problems [ 1 - C(n-c, k) / C(n, k) ]

where n is the number of samples drawn and c the number that passed. At k = n
it reduces to the naive union, which is why both are printed -- they should
agree in that column and diverge below it.

    python passk.py data/r2/reports/scen_base_t08_s*.json
"""
import argparse, glob, io, json, sys
from math import comb

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def load(path):
    d = json.load(io.open(path, encoding="utf-8"))
    rows = d.get("items") or d.get("scenarios") or []
    if not isinstance(rows, list):
        return {}, d
    out = {}
    for r in rows:
        if isinstance(r, dict) and "n" in r:
            out[r["n"]] = r
    return out, d


def pass_at_k(n, c, k):
    """Unbiased estimate that at least one of k draws passes, given c of n did."""
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--field", default="correct_section",
                    help="the boolean the symbolic checker produced")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    paths = []
    for p in a.files:
        paths.extend(sorted(glob.glob(p)) or [p])
    runs = []
    for p in paths:
        items, meta = load(p)
        if items:
            runs.append((p, items, meta))
    if len(runs) < 2:
        raise SystemExit("need at least two sampled runs; got %d" % len(runs))

    ids = set(runs[0][1])
    for _, it, _ in runs[1:]:
        ids &= set(it)
    ids = sorted(ids)
    n = len(runs)

    temps = {str(m.get("temperature")) for _, _, m in runs}
    print("\n  %d sampled runs · %d problems in common · temperature %s"
          % (n, len(ids), "/".join(sorted(temps))))
    if len(temps) > 1:
        print("  WARNING: runs differ in temperature; pass@k assumes one sampling"
              "\n  distribution, so mixing them measures nothing coherent.")

    # c per problem: how many of the n samples the symbolic checker passed
    c = {i: sum(1 for _, it, _ in runs if it[i].get(a.field)) for i in ids}

    print("\n  %-6s %10s %10s   %s" % ("k", "unbiased", "naive", ""))
    res = {}
    for k in range(1, n + 1):
        est = sum(pass_at_k(n, c[i], k) for i in ids) / len(ids)
        naive = sum(1.0 if c[i] >= 1 else 0.0 for i in ids) / len(ids) if k == n else float("nan")
        note = "<- single attempt, the deployment number" if k == 1 else (
               "<- is the answer in the distribution at all" if k == n else "")
        print("  pass@%-2d %9.1f%% %9s   %s"
              % (k, 100 * est,
                 ("%.1f%%" % (100 * naive)) if k == n else "--", note))
        res["pass@%d" % k] = round(est, 4)

    solved = sum(1 for i in ids if c[i] > 0)
    never = len(ids) - solved
    always = sum(1 for i in ids if c[i] == n)
    print("\n  never solved by any sample   %3d / %d  (%.1f%%)"
          % (never, len(ids), 100 * never / len(ids)))
    print("  solved by every sample       %3d / %d  (%.1f%%)"
          % (always, len(ids), 100 * always / len(ids)))
    print("  solved sometimes             %3d / %d  (%.1f%%)"
          % (solved - always, len(ids), 100 * (solved - always) / len(ids)))
    print("\n  The 'sometimes' band is what a single run reports at random, and"
          "\n  it is where seed variance comes from. The 'never' band is the"
          "\n  genuine knowledge ceiling: no amount of resampling reaches it.\n")

    if a.out:
        json.dump({"runs": [p for p, _, _ in runs], "n_samples": n,
                   "n_problems": len(ids), "field": a.field,
                   "pass_at_k": res,
                   "never_solved": never, "always_solved": always},
                  io.open(a.out, "w", encoding="utf-8"), indent=1)
        print("  wrote %s\n" % a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
