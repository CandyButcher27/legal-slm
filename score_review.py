#!/usr/bin/env python3
"""
score_review.py — compare an external reviewer's replies against our gold.

    python score_review.py --reply docs/review_pack/review_reply.txt

Reads lines of the form produced by export_review_pack.py:

    12. B | OK
    13. A | FLAG | options A and C are both correct

and reports three things, in decreasing order of usefulness.

FLAGGED ITEMS come first. A reviewer saying two options are defensible, or that
the question misstates the law, has identified a broken item directly -- no
statistics needed, and no ambiguity about whether the model or the item is at
fault.

DISAGREEMENTS BY TASK come next. One disagreement is noise; several inside one
task is a design fault. The per-task rate is what to read, not the total.

OVERALL AGREEMENT comes last and is the weakest signal. High agreement means
the items are ANSWERABLE, not that they discriminate between models -- a
reviewer that has memorised the bare Acts will ace a cloze item that tells us
nothing about a 332M model. Discrimination is what the gate against
gpt2-medium measures.
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LINE = re.compile(r"^\s*(\d+)\s*[.):]\s*([ABCD])\b\s*\|?\s*(OK|FLAG)?\s*\|?\s*(.*)$",
                  re.I)


def _clean(ln):
    """Strip markdown and list decoration before matching.

    Gemini and most chat models answer with bold and bullets -- "**4. OK**",
    "- 8. OK", "9. **WRONG** | ...". A parser that only accepts bare text drops
    those lines SILENTLY, so a WRONG verdict disappears and the item looks
    fine. Verified against realistic drift: 4 of 11 sample lines were missed
    before this.
    """
    ln = ln.replace("*", "").replace("`", "").strip()
    ln = re.sub(r"^[-•–]\s*", "", ln)
    ln = re.sub(r"^(\d+)\s+(?=[A-D]|OK|WRONG|PROBLEM)", r". ", ln)
    return ln


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default=os.path.join("docs", "review_pack",
                                                  "review_key.json"))
    ap.add_argument("--reply", default=os.path.join("docs", "review_pack",
                                                    "review_reply.txt"))
    ap.add_argument("--out", default=os.path.join("docs", "review_pack",
                                                  "review_result.json"))
    a = ap.parse_args()
    if not os.path.exists(a.reply):
        sys.exit(f"no reply at {a.reply} — paste the reviewer's output there")

    key = {k["n"]: k for k in json.load(io.open(a.key, encoding="utf-8"))["key"]}
    got = {}
    for line in io.open(a.reply, encoding="utf-8", errors="replace"):
        m = LINE.match(_clean(line))
        if m:
            n = int(m.group(1))
            got[n] = {"letter": m.group(2).upper(),
                      "flag": (m.group(3) or "").upper() == "FLAG",
                      "reason": m.group(4).strip()}
    print(f"parsed {len(got)} replies against {len(key)} items\n")
    missing = sorted(set(key) - set(got))
    if missing:
        print(f"  no reply for {len(missing)} items: {missing[:12]}\n")

    flags, disagree = [], []
    per = collections.defaultdict(lambda: {"n": 0, "agree": 0, "flag": 0})
    for n, k in key.items():
        g = got.get(n)
        if not g:
            continue
        t = per[k["task"]]
        t["n"] += 1
        if g["flag"]:
            t["flag"] += 1
            flags.append((n, k, g))
        if g["letter"] == k["answer_letter"]:
            t["agree"] += 1
        else:
            disagree.append((n, k, g))

    print("== FLAGGED — a reviewer identified a defect directly ==")
    if not flags:
        print("  none")
    for n, k, g in flags:
        print(f"  #{n:<3} {k['task']:18s} said {g['letter']} (gold "
              f"{k['answer_letter']}) — {g['reason'][:90]}")

    print("\n== DISAGREEMENT BY TASK — several in one task is a design fault ==")
    print(f"  {'task':20s} {'n':>4} {'agree':>6} {'rate':>7} {'flagged':>8}")
    for t, v in sorted(per.items()):
        rate = 100 * v["agree"] / max(1, v["n"])
        mark = "   <- inspect" if rate < 70 and v["n"] >= 3 else ""
        print(f"  {t:20s} {v['n']:>4} {v['agree']:>6} {rate:>6.0f}% "
              f"{v['flag']:>8}{mark}")

    tot = sum(v["n"] for v in per.values())
    ag = sum(v["agree"] for v in per.values())
    print(f"\n== OVERALL {ag}/{tot} = {100*ag/max(1,tot):.0f}% agreement ==")
    print("  weakest of the three signals: high agreement means the items are")
    print("  ANSWERABLE, not that they discriminate between models.")

    json.dump({"n_replies": len(got), "n_items": len(key),
               "overall_agreement": round(ag / max(1, tot), 3),
               "per_task": {k: dict(v) for k, v in per.items()},
               "flagged": [{"n": n, "task": k["task"], "key": k["key"],
                            "gold": k["answer_letter"], "said": g["letter"],
                            "reason": g["reason"]} for n, k, g in flags],
               "disagreements": [{"n": n, "task": k["task"], "key": k["key"],
                                  "gold": k["answer_letter"],
                                  "said": g["letter"]}
                                 for n, k, g in disagree]},
              io.open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
