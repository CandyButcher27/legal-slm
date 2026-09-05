#!/usr/bin/env python3
"""
score_review2.py — score the non-MCQ review replies.

    python score_review2.py --kind mapping
    python score_review2.py --kind generation
    python score_review2.py --kind statute

Each family gets a different reading, because a wrong answer means something
different in each.

MAPPING: every WRONG is a defect in the source table, and the rate is the
headline. mapping:ipc_bns is our strongest published result (67.3% against
20.7% for the best control) and it rests entirely on those 563 pairs. If the
reviewer marks 15% wrong, our model was rewarded for reproducing errors and the
result needs restating, not just the items fixing.

GENERATION: a PROBLEM means the `expect` note misstates the law. That note is
not auto-scored -- it exists to guide a human rater -- so a wrong one quietly
misleads whoever fills in the blind scoring sheet.

STATUTE: same as the MCQ pack; FLAGS matter more than disagreements.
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

MAP_LINE = re.compile(r"^\s*(\d+)\s*[.):]\s*(OK|WRONG)\b\s*\|?\s*(.*)$", re.I)
GEN_LINE = re.compile(r"^\s*(\d+)\s*[.):]\s*(OK|PROBLEM)\b\s*\|?\s*(.*)$", re.I)
MCQ_LINE = re.compile(r"^\s*(\d+)\s*[.):]\s*([ABCD])\b\s*\|?\s*(OK|FLAG)?\s*\|?\s*(.*)$", re.I)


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
    ap.add_argument("--kind", required=True,
                    choices=["mapping", "generation", "statute"])
    ap.add_argument("--dir", default=os.path.join("docs", "review_pack"))
    a = ap.parse_args()
    kp = os.path.join(a.dir, f"review_{a.kind}_key.json")
    rp = os.path.join(a.dir, f"review_{a.kind}_reply.txt")
    if not os.path.exists(rp):
        sys.exit(f"no reply at {rp} — paste the reviewer's output there")
    key = {k["n"]: k for k in json.load(io.open(kp, encoding="utf-8"))["key"]}
    lines = io.open(rp, encoding="utf-8", errors="replace").readlines()

    bad, seen = [], 0
    if a.kind == "mapping":
        for ln in lines:
            m = MAP_LINE.match(_clean(ln))
            if not m:
                continue
            n, verdict, fix = int(m.group(1)), m.group(2).upper(), m.group(3)
            seen += 1
            if verdict == "WRONG":
                k = key.get(n, {})
                bad.append((n, f"IPC {k.get('ipc')} -> claimed BNS "
                               f"{k.get('claimed_bns')}", fix.strip()))
        print(f"== IPC->BNS mapping: {len(bad)} of {seen} marked WRONG "
              f"({100*len(bad)/max(1,seen):.0f}%) ==\n")
        for n, what, fix in bad:
            print(f"  #{n:<3} {what}")
            print(f"       reviewer says: {fix[:110]}")
        if bad:
            print(f"\n  These pairs come from the source table our mapping task"
                  f"\n  is built on. A {100*len(bad)/max(1,seen):.0f}% error rate"
                  f" means our 67.3% headline"
                  f"\n  partly rewards reproducing those errors — restate the"
                  f" result,\n  do not merely drop the items.")
        else:
            print("  no errors found — the mapping table corroborates, and the"
                  "\n  67.3% result stands as reported")

    elif a.kind == "generation":
        for ln in lines:
            m = GEN_LINE.match(_clean(ln))
            if not m:
                continue
            n, verdict, why = int(m.group(1)), m.group(2).upper(), m.group(3)
            seen += 1
            if verdict == "PROBLEM":
                k = key.get(n, {})
                bad.append((n, f"{k.get('suite')}/{k.get('id')}: "
                               f"{str(k.get('expect'))[:70]}", why.strip()))
        print(f"== generation prompts: {len(bad)} of {seen} flagged "
              f"({100*len(bad)/max(1,seen):.0f}%) ==\n")
        for n, what, why in bad:
            print(f"  #{n:<3} {what}")
            print(f"       {why[:110]}")
        if bad:
            print("\n  The `expect` note is read by a human rater and is not"
                  "\n  auto-scored, so a wrong one misleads quietly.")

    else:
        per = collections.defaultdict(lambda: {"n": 0, "agree": 0})
        flags = []
        for ln in lines:
            m = MCQ_LINE.match(_clean(ln))
            if not m:
                continue
            n = int(m.group(1))
            k = key.get(n)
            if not k:
                continue
            seen += 1
            per["statute_id"]["n"] += 1
            if m.group(2).upper() == k["answer_letter"]:
                per["statute_id"]["agree"] += 1
            else:
                bad.append((n, k.get("act"), m.group(2).upper(),
                            k["answer_letter"]))
            if (m.group(3) or "").upper() == "FLAG":
                flags.append((n, m.group(4).strip()))
        v = per["statute_id"]
        print(f"== statute_id: {v['agree']}/{v['n']} = "
              f"{100*v['agree']/max(1,v['n']):.0f}% agreement ==\n")
        print("FLAGGED:")
        for n, why in flags or []:
            print(f"  #{n:<3} {why[:110]}")
        if not flags:
            print("  none")
        print("\nDISAGREEMENTS:")
        for n, act, said, gold in bad:
            print(f"  #{n:<3} said {said}, gold {gold}  ({str(act)[:50]})")

    out = os.path.join(a.dir, f"review_{a.kind}_result.json")
    json.dump({"kind": a.kind, "n_scored": seen, "n_bad": len(bad),
               "bad": [list(map(str, b)) for b in bad]},
              io.open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
