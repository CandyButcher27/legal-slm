#!/usr/bin/env python3
"""
export_review_pack.py — a sample of items formatted for external review.

    python export_review_pack.py --per-task 4 --out docs/review_pack

`audit_kit_items.py` checks FORM: duplicate options, position balance, length
bias, copyable cues, placeholder text. It cannot check whether the law is
stated correctly, or whether two options are both defensible to a lawyer. Only
something that knows Indian law can do that.

So this writes the items as plain questions with the answers withheld, for
pasting into a strong model (Gemini in Google's AI mode, or any equivalent),
plus a separate key so the replies can be scored afterwards.

WHAT TO LOOK FOR, in order of value:

  1. FLAGS beat accuracy. A reviewer saying "options B and C are both correct"
     or "this misstates the section" identifies a broken item directly. That is
     worth more than a score, because our own model failing an item is
     ambiguous -- it could be the model or the item -- whereas a strong
     reviewer failing it points at the item.

  2. DISAGREEMENT localises defects. A strong model should be near ceiling on
     well-formed items. Where it disagrees with our gold, either the item is
     broken or the reviewer is wrong, and both are worth knowing. Cluster the
     disagreements by task: one bad item is noise, six in one task is a design
     fault.

  3. AGREEMENT IS NOT VALIDATION. A reviewer that has memorised the bare Acts
     will ace a cloze item without the item being a good test of anything. High
     agreement means the items are ANSWERABLE, not that they are DISCRIMINATIVE
     -- that is what the gate against gpt2-medium is for.

The pack carries no gated text: every item derives from the bare Acts, India
Code, and the public IPC/BNS table.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

INSTRUCTION = """You are reviewing multiple-choice questions written to test a
language model's knowledge of Indian criminal law. For EACH question below,
reply on one line in exactly this format:

  <number>. <A/B/C/D> | <OK or FLAG> | <one short reason if FLAG>

Use FLAG whenever any of these is true, and say which:
  - more than one option is correct or defensible
  - no option is correct
  - the question misstates the law, cites the wrong provision, or is
    anachronistic (for example attributing a 2023 provision to a 1860 Act)
  - the question cannot be answered from the text given
  - the wording is ambiguous enough that two lawyers would disagree

Do not explain your reasoning for OK answers. Be strict: these questions are
being used to evaluate models, so a subtly wrong question is worse than a hard
one.

---

"""


def render(items):
    lines = [INSTRUCTION]
    for n, it in enumerate(items, 1):
        lines.append(f"{n}. {' '.join(it['prompt'].split())}")
        for k, c in enumerate(it["choices"]):
            lines.append(f"   {'ABCD'[k]}. {' '.join(c.split())}")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="shared_eval_v2/kit_v2_items.json")
    ap.add_argument("--per-task", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20260906)
    ap.add_argument("--out", default=os.path.join("docs", "review_pack"))
    ap.add_argument("--max-chars", type=int, default=1100,
                    help="skip items longer than this so the pack stays "
                         "pasteable; long cloze items are the outliers")
    a = ap.parse_args()

    rnd = random.Random(a.seed)
    all_items = json.load(io.open(a.items, encoding="utf-8"))
    by_task = {}
    for i in all_items:
        if len(i["prompt"]) + sum(len(c) for c in i["choices"]) > a.max_chars:
            continue
        by_task.setdefault(i["task"], []).append(i)

    picked = []
    for task in sorted(by_task):
        sel = by_task[task]
        rnd.shuffle(sel)
        picked += sel[:a.per_task]
    rnd.shuffle(picked)

    os.makedirs(a.out, exist_ok=True)
    txt = os.path.join(a.out, "review_questions.txt")
    io.open(txt, "w", encoding="utf-8").write(render(picked))

    key = [{"n": n, "task": it["task"], "key": it.get("key"),
            "answer_letter": "ABCD"[it["answer"]],
            "answer_index": it["answer"],
            "novel": it.get("novel"),
            "gold_text": it["choices"][it["answer"]][:200]}
           for n, it in enumerate(picked, 1)]
    kp = os.path.join(a.out, "review_key.json")
    json.dump({"items_file": a.items, "seed": a.seed, "n": len(picked),
               "how_to_score": ("paste review_questions.txt into a strong "
                                "model, save its reply as review_reply.txt, "
                                "then run score_review.py"),
               "key": key}, io.open(kp, "w", encoding="utf-8"), indent=1)

    from collections import Counter
    print(f"  {len(picked)} items, {a.per_task} per task")
    print(f"  {dict(Counter(i['task'] for i in picked))}")
    print(f"\n  wrote {txt}  ({os.path.getsize(txt)/1024:.0f} KB)")
    print(f"  wrote {kp}")
    print("\n  paste review_questions.txt into Gemini / Google AI mode,")
    print("  save the reply as review_reply.txt, then: python score_review.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
