#!/usr/bin/env python3
"""Score a checkpoint's reports against the PRE-REGISTERED base-model numbers.

The baselines below were measured and written down BEFORE any of the
post-training variants existed. That ordering is the point: a baseline chosen
after seeing the new result is not a baseline, and with n=36/90/71 there is
enough noise to make a post-hoc pick look like a win.

    python compare_runs.py --label fmt_v1 \
        --l2 l2_instr_fmt.json --extraction extr_fmt.json --scenario scen_fmt_t0.json

Every figure it prints is read from a report file. Anything missing is shown as
"--" rather than carried over from a previous run, because a silently stale
number is worse than an absent one.
"""
import argparse, io, json, math, sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# --------------------------------------------------------------- baselines
# model_bf16.pt, temperature 0, measured 2026-09-12.
BASE = {
    "l2_compliance":     (4, 36),     # 11.1%
    "l2_truncated":      (36, 36),    # 100% -- never once emitted <|endoftext|>
    "extr_correct":      (24, 90),    # 26.7%
    "extr_compliance":   (0, 90),     # 0.0%
    "scen_correct_sec":  (18, 71),    # 25.4%
}
# sft_a4v4.pt, same conditions -- kept so a new variant is compared against the
# best prior post-training attempt, not only against the untrained base.
A4 = {
    "extr_correct":     (13, 90),     # 14.4%  -- a REGRESSION of 12.3 points
    "scen_correct_sec": (18, 71),     # 25.4%  -- unchanged
}


def pct(n, d):
    return float("nan") if not d else 100.0 * n / d


def z_two_prop(n1, d1, n2, d2):
    """Unpaired two-proportion z. The items are the same in both runs, so a
    paired McNemar test would be sharper -- this errs conservative, which is
    the right direction when the question is "did anything really move"."""
    if not d1 or not d2:
        return float("nan")
    p1, p2 = n1 / d1, n2 / d2
    p = (n1 + n2) / (d1 + d2)
    se = math.sqrt(p * (1 - p) * (1 / d1 + 1 / d2))
    return (p2 - p1) / se if se else float("nan")


def load(path):
    if not path:
        return None
    try:
        return json.load(io.open(path, encoding="utf-8"))
    except FileNotFoundError:
        print("  (missing: %s)" % path)
        return None


def row(label, base, new, note="", lower_is_better=False):
    bn, bd = base
    if new is None:
        print("  %-24s %6.1f%%      --          --   %s" % (label, pct(bn, bd), note))
        return
    nn, nd = new
    z = z_two_prop(bn, bd, nn, nd)
    d = pct(nn, nd) - pct(bn, bd)
    mark = ""
    if not math.isnan(z):
        good = -z if lower_is_better else z      # truncation: falling IS the win
        if good <= -1.96:
            mark = "REGRESSION"
        elif good >= 1.96:
            mark = "GAIN"
        elif abs(d) >= 5:
            mark = "(not significant)"
    print("  %-24s %6.1f%%  %6.1f%%  %+6.1f  z=%+5.2f  %s %s"
          % (label, pct(bn, bd), pct(nn, nd), d, z, mark, note))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="new")
    ap.add_argument("--l2")
    ap.add_argument("--extraction")
    ap.add_argument("--scenario")
    a = ap.parse_args()

    l2, ex, sc = load(a.l2), load(a.extraction), load(a.scenario)

    print("\n  %s vs pre-registered base (model_bf16.pt, t=0)\n" % a.label)
    print("  %-24s %7s  %7s  %6s  %6s" % ("", "base", a.label[:7], "delta", "z"))

    def counts(d, key, total_key="items"):
        if not d:
            return None
        c = d.get(key)
        if isinstance(c, (list, tuple)) and len(c) == 2:
            return tuple(c)
        n = len(d.get(total_key, []))
        return None if not n else (int(round(c * n)), n) if isinstance(c, float) else None

    # --- the gate: did it learn to stop at all --------------------------
    if l2 and "items" in l2:
        t = sum(1 for r in l2["items"] if r.get("truncated"))
        row("truncated (lower=better)", BASE["l2_truncated"], (t, len(l2["items"])),
            lower_is_better=True)
        if t == len(l2["items"]):
            print("\n  STOP: still truncated on every item. The end-of-text fix did not\n"
                  "  reach this run -- check that sft.py appended it before reading\n"
                  "  anything below, because four checkers auto-fail on truncation.\n")
    else:
        row("truncated (lower=better)", BASE["l2_truncated"], None)

    # --- instruction following -----------------------------------------
    c = l2.get("compliance_all") if l2 else None
    if isinstance(c, (list, tuple)):
        row("L2 instruction compliance", BASE["l2_compliance"], tuple(c))
    elif l2 and "items" in l2:
        n = sum(1 for r in l2["items"] if all(r.get("passed", {}).values()) and r.get("passed"))
        row("L2 instruction compliance", BASE["l2_compliance"], (n, len(l2["items"])))
    else:
        row("L2 instruction compliance", BASE["l2_compliance"], None)

    # --- the two regression guards --------------------------------------
    print()
    if ex and "items" in ex:
        n = len(ex["items"])
        cor = sum(1 for r in ex["items"] if r.get("correct"))
        comp = sum(1 for r in ex["items"]
                   if r.get("passed") and all(r["passed"].values()))
        row("extraction correct", BASE["extr_correct"], (cor, n), "<- must not fall")
        row("extraction compliance", BASE["extr_compliance"], (comp, n))
        print("  %-24s %6.1f%%  (a4_v4, for reference)"
              % ("extraction correct", pct(*A4["extr_correct"])))
    else:
        row("extraction correct", BASE["extr_correct"], None, "<- must not fall")

    if sc:
        v = sc.get("completion", sc)
        n = v.get("n") or v.get("n_scenarios") or 71
        got = None
        for k in ("correct_section", "correct_section_pct", "correct_sec"):
            if k in v:
                x = v[k]
                got = (int(round(x * n)) if x <= 1.0 else int(round(x * n / 100.0)), n)
                break
        row("scenario correct section", BASE["scen_correct_sec"], got, "<- must not fall")
        for k in ("punishment_right", "invented", "sections_invented"):
            if k in v:
                print("  %-24s %s  (%s)" % ("  " + k, v[k], "no pre-registered baseline"))
    else:
        row("scenario correct section", BASE["scen_correct_sec"], None, "<- must not fall")

    print("\n  Compliance and correctness are never summed: obeying the instruction\n"
          "  and getting the law right are different failures.\n")


if __name__ == "__main__":
    raise SystemExit(main())
