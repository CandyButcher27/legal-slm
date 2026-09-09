#!/usr/bin/env python3
"""
build_extraction_items.py — ask for the fact, not the sentence.

    python build_extraction_items.py --out shared_eval/extraction.json

WHY THIS FORM EXISTS

The kit's `punishment` task shows four sentencing clauses quoted verbatim from
the Acts and asks which belongs to the offence. A4 contains the full text of
every section, so 59 of its 60 items have their gold sentence in the training
data and only ONE survives the clean subset. The task A4 was built to fix is
the task A4 made unmeasurable.

The knowledge is the same; the format is the problem. A model can score on the
old items by recognising a string it has read. These ask for a VALUE:

    "maximum term under s.149? Answer in years, or 'life'"   -> life
    "is the fine ALTERNATIVE to imprisonment or ADDITIONAL?" -> additional
    "which is longer, s.149 or s.303?"                       -> 149

None of those answers appears in the training data as something to complete.
A model that memorised the section text can still answer -- and that is fine,
because knowing the maximum IS the knowledge. What it can no longer do is score
by pattern-matching a remembered clause.

It is also FAIRER TO THE COMPARISON MODELS, in both directions. Saul and Qwen
never saw A4, so the old items are not contaminated for them -- but they are
quoting-Indian-statute items, which reward having read the Act verbatim rather
than knowing the fact. Asking for the value asks the same question of everyone.

SCORED BY instruction_eval.py, not by ranking, so the model must PRODUCE the
answer rather than pick it from four options. That removes the position and
length biases the MCQ form carries, and it means a wrong answer is visibly
wrong rather than a 25% floor.

COMPARISONS NEED A MARGIN. "Which carries the longer maximum" is a coin flip
when the two maxima are close, and a model guessing would score 50% on a task
meant to test whether it holds both values. Pairs are required to differ by at
least --min-ratio, and the pair is only used when both maxima are numeric --
"life versus three years" is not a comparison a model has to think about.
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import random
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

WORD = {1: "one", 2: "two", 3: "three", 5: "five", 6: "six", 7: "seven",
        10: "ten", 14: "fourteen", 20: "twenty"}


def months(m):
    """A numeric maximum in months, or None when it is life/death/absent."""
    if not isinstance(m, dict):
        return None
    return m["value"] * (12 if m["unit"].startswith("year") else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", default=os.path.join("data", "r2", "kg.json"))
    ap.add_argument("--out", default=os.path.join("data", "r2", "eval",
                                                  "extraction.json"),
                    help="source of record; the kit copy is exported from here")
    ap.add_argument("--limit", type=int, default=0,
                    help="cap items per category, for the chain's dry run")
    ap.add_argument("--per-kind", type=int, default=30)
    ap.add_argument("--min-ratio", type=float, default=2.0,
                    help="a comparison pair's maxima must differ by at least "
                         "this factor, or the item is a coin flip")
    ap.add_argument("--seed", type=int, default=20260909)
    a = ap.parse_args()
    if a.limit:
        a.per_kind = min(a.per_kind, a.limit)

    kg = json.load(io.open(a.kg, encoding="utf-8"))
    E = kg["entities"]
    P = {r["subject"]: r["object"] for r in kg["relations"]
         if r["predicate"] == "punished_by"}
    rnd = random.Random(a.seed)

    numeric = sorted(k for k in P if E[k]["code"] == "bns"
                     and months(P[k].get("max")) and E[k]["heading"]
                     and len(E[k]["heading"]) < 58)
    severe = sorted(k for k in P if E[k]["code"] == "bns"
                    and P[k].get("max") in ("life", "death")
                    and E[k]["heading"] and len(E[k]["heading"]) < 58)
    print(f"  {len(numeric)} sections with a numeric maximum, "
          f"{len(severe)} with life or death")

    items, n = [], 0

    def add(**kw):
        nonlocal n
        n += 1
        items.append(dict(id=n, **kw))

    # ---- 1. the maximum, as a value --------------------------------------
    pool = numeric[:]
    rnd.shuffle(pool)
    for k in pool[:a.per_kind]:
        mx = P[k]["max"]
        v, u = mx["value"], mx["unit"]
        add(category="max_term",
            prompt=f"Under the Bharatiya Nyaya Sanhita, 2023, what is the "
                   f"maximum term of imprisonment that Section {E[k]['section']} "
                   f"allows? Give the number and the unit only, for example "
                   f"\"3 years\".\nAnswer:",
            checks=["max_words"], limit=8,
            expect_phrase=f"{v} {u}",
            alt_phrase=f"{WORD.get(v, str(v))} {u}")

    # sections whose ceiling is life or death: the answer is a word, and a
    # model that says "ten years" for murder is wrong in a way the numeric
    # items cannot show
    sv = severe[:]
    rnd.shuffle(sv)
    for k in sv[:max(6, a.per_kind // 3)]:
        add(category="max_term",
            prompt=f"Under the Bharatiya Nyaya Sanhita, 2023, what is the "
                   f"most severe punishment Section {E[k]['section']} allows? "
                   f"Answer in three words or fewer.\nAnswer:",
            checks=["max_words"], limit=8,
            expect_phrase=str(P[k]["max"]))

    # ---- 2. fine treatment: alternative, additional, or the whole penalty --
    byfine = collections.defaultdict(list)
    for k in numeric + severe:
        byfine[P[k].get("fine", "none")].append(k)
    for kind in ("alternative", "additional", "only"):
        pool = byfine.get(kind, [])
        rnd.shuffle(pool)
        for k in pool[:a.per_kind // 3]:
            add(category="fine_role",
                prompt=f"Under Section {E[k]['section']} of the Bharatiya "
                       f"Nyaya Sanhita, 2023, is a fine an ALTERNATIVE to "
                       f"imprisonment, ADDITIONAL to it, or the ONLY "
                       f"punishment? Answer with one word.\nAnswer:",
                checks=["max_words"], limit=6,
                expect_phrase={"alternative": "alternative",
                               "additional": "additional",
                               "only": "only"}[kind])

    # ---- 3. comparison: needs both values held at once --------------------
    pairs, tries = 0, 0
    while pairs < a.per_kind and tries < a.per_kind * 200:
        tries += 1
        x, y = rnd.sample(numeric, 2)
        mx, my = months(P[x]["max"]), months(P[y]["max"])
        if max(mx, my) < a.min_ratio * min(mx, my):
            continue                       # too close to be a real question
        hi = x if mx > my else y
        add(category="comparison",
            prompt=f"Under the Bharatiya Nyaya Sanhita, 2023, which section "
                   f"carries the longer maximum sentence: Section "
                   f"{E[x]['section']} ({E[x]['heading'].rstrip('.').lower()}) "
                   f"or Section {E[y]['section']} "
                   f"({E[y]['heading'].rstrip('.').lower()})? Answer with the "
                   f"section number only.\nAnswer:",
            checks=["only_number"],
            expect_phrase=E[hi]["section"])
        pairs += 1

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(items, io.open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    c = collections.Counter(i["category"] for i in items)
    print(f"\n  {len(items)} items")
    for k, v in sorted(c.items()):
        print(f"    {k:14s} {v}")
    print(f"  wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
