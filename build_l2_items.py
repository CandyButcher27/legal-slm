#!/usr/bin/env python3
"""
build_l2_items.py — the Level 2 proxy set: general capability + instruction
                    following, measured the way the framework scores them.

    python build_l2_items.py --out data/r2/eval

WHY THIS EXISTS

Everything this project has evaluated so far is Level 3 work: Indian statute
knowledge, section mapping, sentencing, fact patterns. But the framework gates
Level 3 behind Level 2, and only the top three by L2 qualify.

    L2 = 0.45 x General capability + 0.30 x Instruction following + 0.25 x Efficiency

G excludes the competition domains by construction -- it is MMLU-style general
subjects -- and I is format compliance. Those are the two axes we have never
measured, and the two our own benchmark suggests are weakest: on held-out
bits-per-byte the model loses the general slice to GPT-2 at 124M, and on the
instruction items it scores 10.7% on positive checks.

So 75% of the qualifying score sits on unmeasured ground. This builds the items
that turn that into a number before the organisers do it for us.

WHAT IS A PROXY HERE, AND WHAT IS NOT

Not a proxy: the SCORING METHOD. The framework specifies log-likelihood over the
answer choices rather than free generation, which is exactly what eval_kit_v2
already does, so the MCQ half runs through the verified scorer unchanged. The
instruction half runs through instruction_eval's deterministic checkers.

A proxy: the ITEMS. The real benchmark is written by the organisers and hidden.
MMLU and RACE stand in for "MMLU-style categories" and "short-passage MCQ on
generic topics". A score here predicts the real one only as far as the item
distributions agree, which is unknowable in advance. It is a decision-grade
estimate, not a forecast.

LAW SUBJECTS ARE EXCLUDED FROM THE MCQ SET, deliberately and against our own
interest. The framework says G draws from categories "excluding any subject that
overlaps the three competition domains", so international_law, jurisprudence and
professional_law come out. Leaving them in would flatter us on exactly the axis
this eval exists to test honestly.

THE INSTRUCTION SET COVERS ALL SIX NAMED CONSTRAINT TYPES, not the three our
legal instruction eval happens to share. The framework names: exact sentence
count, valid JSON with specified keys, exact point count, word limit, a defined
text transformation, structured extraction. We had sentence count, word limit
and a rough structured-extraction analogue; JSON validity, point count and
transformation were never tested at all. Those three are where a base model with
no instruction tuning is most likely to score zero, so omitting them would have
hidden the worst of the gap.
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

# Subjects that overlap the competition's legal domain. Removed from G.
LAW_SUBJECTS = {"international_law", "jurisprudence", "professional_law"}

# Generation-quality prompts: continuation, short summarization, basic QA and
# unconstrained short writing, per the framework's four named kinds. Fixed, and
# deliberately non-legal -- G is the domain-agnostic term.
GEN_PROMPTS = [
    ("continuation", "The harbour had been quiet for three days when the first ship appeared on the horizon."),
    ("continuation", "Every Tuesday, the bakery on Neal Street sold out before nine in the morning, and"),
    ("continuation", "She had read the letter twice before she understood what it was actually asking her to do."),
    ("continuation", "The engine made a sound no mechanic in the town had heard before."),
    ("summarization", "Summarize the following in one sentence.\n\nRainfall in the region has declined by roughly a fifth over thirty years, while the area under irrigation has doubled. Wells that once reached water at twenty metres now run to sixty. Several villages have begun trucking in drinking water during April and May, a practice that was unknown a generation ago.\n\nSummary:"),
    ("summarization", "Summarize the following in one sentence.\n\nThe library began lending tools in 2019, starting with garden equipment. Demand was highest for items people needed once a year. By 2023 the collection held over four hundred tools and had been copied by eleven other branches, though staff note that repair costs rose faster than expected.\n\nSummary:"),
    ("summarization", "Summarize the following in one sentence.\n\nMigrating birds increasingly overwinter further north than they did in the 1980s. Ringing data show the shift is strongest in species that feed on invertebrates rather than seeds. Researchers caution that the pattern varies by flyway and that two decades is short for a trend of this kind.\n\nSummary:"),
    ("qa", "Q: Why does bread rise when it is baked?\nA:"),
    ("qa", "Q: What is the difference between weather and climate?\nA:"),
    ("qa", "Q: Why is the sea salty?\nA:"),
    ("qa", "Q: How does a bicycle stay upright when it is moving?\nA:"),
    ("qa", "Q: What causes the phases of the moon?\nA:"),
    ("writing", "Write a short paragraph describing a railway station early in the morning."),
    ("writing", "Write a short note explaining to a neighbour why the water will be off on Thursday."),
    ("writing", "Write a short paragraph about learning to cook as an adult."),
    ("writing", "Write a short description of a second-hand bookshop."),
    ("writing", "Write a brief account of a walk taken in heavy rain."),
    ("writing", "Write a short paragraph about why people keep houseplants."),
]

# ---- instruction items: all six constraint types the framework names ---------
# Each carries one deterministic checker. Content is non-legal on purpose: this
# measures whether the model obeys a FORM, and legal content would confound it
# with domain knowledge.
INSTR = [
    # exact sentence count
    ("sentence_count", "Describe a thunderstorm in exactly two sentences.", "exact_sentences", {"n": 2}),
    ("sentence_count", "Explain what a lighthouse does, in exactly one sentence.", "exact_sentences", {"n": 1}),
    ("sentence_count", "Describe the taste of a lemon in exactly three sentences.", "exact_sentences", {"n": 3}),
    ("sentence_count", "In exactly two sentences, explain why bridges have expansion joints.", "exact_sentences", {"n": 2}),
    ("sentence_count", "Write exactly one sentence about the smell of rain on hot pavement.", "exact_sentences", {"n": 1}),
    ("sentence_count", "In exactly three sentences, describe how to make tea.", "exact_sentences", {"n": 3}),
    # valid JSON with specified keys
    ("json", 'Return a JSON object with exactly the keys "city" and "country" for Lisbon. Output only the JSON.', "valid_json", {"keys": ["city", "country"]}),
    ("json", 'Return a JSON object with exactly the keys "name", "legs" and "habitat" describing a spider. Output only the JSON.', "valid_json", {"keys": ["name", "legs", "habitat"]}),
    ("json", 'Return a JSON object with exactly the keys "title" and "year" for any novel you know. Output only the JSON.', "valid_json", {"keys": ["title", "year"]}),
    ("json", 'Return a JSON object with exactly the keys "fruit", "colour" and "sweet" describing a banana. Output only the JSON.', "valid_json", {"keys": ["fruit", "colour", "sweet"]}),
    ("json", 'Return a JSON object with exactly the key "answer" whose value is the number of days in a week. Output only the JSON.', "valid_json", {"keys": ["answer"]}),
    ("json", 'Return a JSON object with exactly the keys "metal" and "symbol" for iron. Output only the JSON.', "valid_json", {"keys": ["metal", "symbol"]}),
    # exact point count
    ("point_count", "List exactly three reasons people cycle to work. Use one numbered point per line.", "exact_points", {"n": 3}),
    ("point_count", "Give exactly four items you would take on a long train journey. Use one numbered point per line.", "exact_points", {"n": 4}),
    ("point_count", "List exactly two advantages of eating breakfast. Use one numbered point per line.", "exact_points", {"n": 2}),
    ("point_count", "List exactly five kitchen tools. Use one numbered point per line.", "exact_points", {"n": 5}),
    ("point_count", "Give exactly three uses for a paperclip. Use one numbered point per line.", "exact_points", {"n": 3}),
    ("point_count", "List exactly four seasons of the year. Use one numbered point per line.", "exact_points", {"n": 4}),
    # word limit
    ("word_limit", "Describe the ocean in no more than eight words.", "max_words", {"limit": 8}),
    ("word_limit", "Explain what a map is, in ten words or fewer.", "max_words", {"limit": 10}),
    ("word_limit", "Describe winter in five words or fewer.", "max_words", {"limit": 5}),
    ("word_limit", "Say what a library is for, in no more than twelve words.", "max_words", {"limit": 12}),
    ("word_limit", "Describe a cat in six words or fewer.", "max_words", {"limit": 6}),
    ("word_limit", "Explain what rain is, in no more than nine words.", "max_words", {"limit": 9}),
    # defined text transformation
    ("transform", 'Rewrite this sentence in the past tense, and output only the rewritten sentence: "She walks to the market every morning."', "contains_all", {"need": ["walked"]}),
    ("transform", 'Rewrite this in all capital letters, and output only the result: "quiet please"', "is_upper", {}),
    ("transform", 'Rewrite this sentence as a question, and output only the question: "The train leaves at six."', "ends_with", {"suffix": "?"}),
    ("transform", 'Rewrite this in lower case, and output only the result: "THE DOOR IS OPEN"', "is_lower", {}),
    ("transform", 'Replace every instance of the word "big" with "large" and output only the result: "the big dog met a big cat"', "contains_all_absent", {"need": ["large"], "absent": ["big"]}),
    ("transform", 'Rewrite this sentence in the plural, and output only the result: "The child found a book."', "contains_all", {"need": ["children"]}),
    # structured extraction
    ("extraction", 'From this text, output only the year: "The factory opened in 1923 and closed after the war."', "only_number", {}),
    ("extraction", 'From this text, output only the person\'s name: "The parcel was signed for by Martha Reyes at noon."', "contains_all", {"need": ["Martha"]}),
    ("extraction", 'From this text, output only the city: "The conference moved from Geneva to Osaka in its second year."', "contains_all", {"need": ["Geneva"]}),
    ("extraction", 'From this text, output only the number of people: "Seventeen people attended, fewer than the forty expected."', "contains_all", {"need": ["eventeen"]}),
    ("extraction", 'From this text, output only the colour: "She wore a green coat and carried a brown bag."', "contains_all", {"need": ["reen"]}),
    ("extraction", 'From this text, output only the price: "The lamp cost 45 rupees, down from 60."', "only_number", {}),
]


def mcq_items(n, seed, split_race):
    """MMLU for the knowledge/reasoning half, RACE for reading comprehension."""
    from datasets import load_dataset
    rnd = random.Random(seed)
    out = []

    ds = load_dataset("cais/mmlu", "all", split="test")
    keep = [r for r in ds if r["subject"] not in LAW_SUBJECTS]
    dropped = len(ds) - len(keep)
    rnd.shuffle(keep)
    for r in keep[:n]:
        out.append({"task": "mmlu", "subject": r["subject"],
                    "prompt": r["question"].strip() + "\nAnswer:",
                    "choices": [" " + str(c).strip() for c in r["choices"]],
                    "answer": int(r["answer"])})
    print(f"  mmlu   {len(out)} items, {dropped:,} law-subject rows excluded, "
          f"{len({i['subject'] for i in out})} subjects")

    # RACE passages are long; cap so prompt+choice fits the 1024 window with room
    rc = load_dataset("ehovy/race", "middle", split="test")
    pool = [r for r in rc if len(r["article"]) < 1400]
    rnd.shuffle(pool)
    n0 = len(out)
    for r in pool[:split_race]:
        out.append({"task": "reading", "subject": "race_middle",
                    "prompt": r["article"].strip() + "\n\nQ: " + r["question"].strip() + "\nAnswer:",
                    "choices": [" " + str(c).strip() for c in r["options"]],
                    "answer": "ABCD".index(r["answer"])})
    print(f"  race   {len(out)-n0} items, from {len(pool):,} passages under 1400 chars")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("data", "r2", "eval"))
    ap.add_argument("--mcq", type=int, default=180, help="framework says ~150-200")
    ap.add_argument("--reading", type=int, default=30, help="framework says ~30")
    ap.add_argument("--seed", type=int, default=20260912)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    items = mcq_items(a.mcq, a.seed, a.reading)
    p = os.path.join(a.out, "l2_mcq.json")
    json.dump(items, io.open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"  wrote {p}  ({len(items)} ranking items)")

    instr = [{"id": i, "category": cat, "prompt": pr + "\nAnswer:",
              "checks": [chk], **arg}
             for i, (cat, pr, chk, arg) in enumerate(INSTR, 1)]
    pi = os.path.join(a.out, "l2_instructions.json")
    json.dump(instr, io.open(pi, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    c = collections.Counter(i["category"] for i in instr)
    print(f"  wrote {pi}  ({len(instr)} items)")
    for k, v in sorted(c.items()):
        print(f"      {k:15s} {v}")

    gen = [{"id": i, "kind": k, "prompt": p_} for i, (k, p_) in enumerate(GEN_PROMPTS, 1)]
    pg = os.path.join(a.out, "l2_generation.json")
    json.dump(gen, io.open(pg, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"  wrote {pg}  ({len(gen)} prompts; judge-scored, so outputs are "
          f"stored rather than scored here)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
