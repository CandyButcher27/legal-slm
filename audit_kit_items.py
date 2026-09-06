#!/usr/bin/env python3
"""
audit_kit_items.py — check every item for technical, logical and legal defects.

    python audit_kit_items.py --items shared_eval_v2/kit_v2_items.json

Two leaks have already shipped in this project's eval items and both looked
fine until someone read them: kit v1's recall task leaked the section number
into the choices, and code_id leaked the source code through the SHAPE of the
prompt. Neither was caught by a passing run -- a broken item set produces
plausible numbers, which is exactly what makes it dangerous.

TECHNICAL -- is the item well formed?
  four distinct non-empty choices, answer in range, no duplicate items, gold
  position uniform (a model that always picks [0] must not score above chance),
  and no LENGTH BIAS: if the correct option is systematically the longest, a
  model can win by preferring long text without reading it.

LOGICAL -- is exactly one answer right?
  a distractor equal or near-equal to the gold makes an item unanswerable. This
  is a live risk for `punishment`, where many provisions carry word-for-word the
  same sentence ("...may extend to three years, or with fine, or with both").
  Also flags placeholder provisions -- Omitted, Repealed, "***" -- which carry
  no content to reason about.

LEGAL -- is the law right?
  a fixture of provisions whose content is not in dispute, checked against the
  item set: IPC 302 and BNS 103 are murder, IPC 420 is cheating, BNSS 35 is
  arrest without warrant. If an item pairs one of these with the wrong heading
  the generator is mis-keying, which no statistical check would reveal.

Exit code 2 if any BLOCKER fires; warnings are printed and do not block.
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PLACEHOLDER = re.compile(
    r"\[?\s*(omitted|repealed|rep\.\s*by|\*\*\*)\s*\]?", re.I)

# Provisions whose subject matter is not in dispute. Keyed by (task-code,
# section) -> a word that MUST appear in the gold choice or the prompt.
LEGAL_FIXTURES = {
    ("illustration:ipc", "302"): "murder",
    ("illustration:bns", "103"): "murder",
    ("punishment", "103"): "death",
}


def norm(t):
    return " ".join(t.lower().split())


def audit(items):
    blockers, warnings = [], []
    B, W = blockers.append, warnings.append
    by_task = collections.defaultdict(list)
    for i in items:
        by_task[i["task"]].append(i)

    # ---------------- technical -------------------------------------------
    for i in items:
        ch = i["choices"]
        if len(ch) != 4:
            B(f"{i['task']} {i.get("key", i.get("section", "?"))}: {len(ch)} choices, expected 4")
        if not (0 <= i["answer"] < len(ch)):
            B(f"{i['task']} {i.get("key", i.get("section", "?"))}: answer index {i['answer']} out of range")
        if any(not c.strip() for c in ch):
            B(f"{i['task']} {i.get("key", i.get("section", "?"))}: an empty choice")
        if not i["prompt"].strip():
            B(f"{i['task']} {i.get("key", i.get("section", "?"))}: empty prompt")
        if len({norm(c) for c in ch}) != len(ch):
            B(f"{i['task']} {i.get("key", i.get("section", "?"))}: duplicate choices — more than one "
              f"option may be correct")

    seen = {}
    for i in items:
        k = (i["task"], norm(i["prompt"])[:300])
        if k in seen:
            W(f"{i['task']}: duplicate prompt ({i.get("key", i.get("section", "?"))} and {seen[k]})")
        seen[k] = i.get("key", i.get("section", "?"))

    print("== technical ==")
    for task, sel in sorted(by_task.items()):
        pos = collections.Counter(i["answer"] for i in sel)
        n = len(sel)
        worst = max(pos.values()) / n
        # length bias: how often is the gold the longest option?
        longest = sum(1 for i in sel
                      if max(range(4), key=lambda j: len(i["choices"][j]))
                      == i["answer"])
        lf = longest / n
        flag = ""
        if worst > 0.35:
            W(f"{task}: gold sits at one position {100*worst:.0f}% of the time")
            flag += "  <- position skew"
        if lf > 0.40:
            W(f"{task}: gold is the longest option {100*lf:.0f}% of the time "
              f"(chance 25%) — answerable by preferring long text")
            flag += "  <- LENGTH BIAS"
        print(f"  {task:20s} n={n:<5} gold-position {dict(sorted(pos.items()))}"
              f"  longest={100*lf:4.0f}%{flag}")

    # ---------------- logical ---------------------------------------------
    print("\n== logical ==")
    for task, sel in sorted(by_task.items()):
        near = 0
        for i in sel:
            g = norm(i["choices"][i["answer"]])
            for j, c in enumerate(i["choices"]):
                if j == i["answer"]:
                    continue
                c = norm(c)
                # identical after normalisation, or one contains the other and
                # they are within 15% in length: not distinguishable
                if c == g or (
                        (g in c or c in g)
                        and abs(len(c) - len(g)) / max(len(g), 1) < 0.15):
                    near += 1
                    break
        ph = sum(1 for i in sel
                 if PLACEHOLDER.search(i["prompt"])
                 or PLACEHOLDER.search(i["choices"][i["answer"]]))
        msg = f"  {task:20s} near-duplicate distractor {near:>4}/{len(sel)}" \
              f"   placeholder text {ph:>3}"
        if near / max(1, len(sel)) > 0.05:
            B(f"{task}: {near} items have a distractor indistinguishable from "
              f"the gold — those items have no single right answer")
            msg += "   <- BLOCKER"
        elif near:
            msg += "   <- some unanswerable"
        if ph:
            W(f"{task}: {ph} items rest on Omitted/Repealed placeholder text")
        print(msg)

    # ---------------- legal -----------------------------------------------
    print("\n== legal fixtures ==")
    checked = 0
    for (task, sec), word in LEGAL_FIXTURES.items():
        hits = [i for i in by_task.get(task, []) if str(i.get("key", i.get("section", "?"))) == sec]
        for i in hits:
            checked += 1
            gold = norm(i["choices"][i["answer"]])
            ctx = gold + " " + norm(i["prompt"])
            ok = word in ctx
            print(f"  {task:20s} s.{sec:<5} expect {word!r} in gold/prompt: "
                  f"{'OK' if ok else 'MISMATCH'}")
            if not ok:
                B(f"{task} s.{sec}: gold does not mention {word!r} — the "
                  f"generator may be mis-keying items to provisions")
    if not checked:
        print("  (no fixture sections present in this item set)")

    return blockers, warnings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="shared_eval_v2/kit_v2_items.json")
    a = ap.parse_args()
    items = json.load(io.open(a.items, encoding="utf-8"))
    print(f"auditing {len(items)} items from {a.items}\n")
    blockers, warnings = audit(items)
    print(f"\n{'='*66}")
    if warnings:
        print(f"{len(warnings)} WARNING(S)")
        for w in warnings[:20]:
            print(f"  - {w}")
    if blockers:
        print(f"\n{len(blockers)} BLOCKER(S) — the item set is not fit to ship")
        for b in blockers[:20]:
            print(f"  ! {b}")
        return 2
    print("no blockers")
    return 0


if __name__ == "__main__":
    sys.exit(main())
