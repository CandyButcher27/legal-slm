#!/usr/bin/env python3
"""
build_instructions.py — the instruction-following item set.

    python build_instructions.py --out shared_eval/instructions.json

Every expected answer comes from data/r2/kg.json, so nothing here asserts law
that was not extracted from the section text. The INSTRUCTIONS are the object
of study, not the facts: each item pairs a task the model can plainly obey or
disobey with a deterministic check.

Sections are drawn deterministically from those with a numeric maximum, so the
set is reproducible and the same items are used for every model.
"""
from __future__ import annotations
import argparse, io, json, os, random, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ap = argparse.ArgumentParser()
ap.add_argument("--kg", default=os.path.join("data", "r2", "kg.json"))
ap.add_argument("--out", default=os.path.join("data", "r2", "eval",
                                              "instructions.json"),
                help="SOURCE OF RECORD. shared_eval/ is a distribution "
                     "directory built by export_shared_eval.py; writing "
                     "straight into it left these items unhashed in "
                     "MANIFEST.json and unchecked by the A4 guard.")
ap.add_argument("--seed", type=int, default=20260908)
a = ap.parse_args()

kg = json.load(io.open(a.kg, encoding="utf-8"))
E = kg["entities"]
P = {r["subject"]: r["object"] for r in kg["relations"]
     if r["predicate"] == "punished_by"}
M = {r["subject"].split(":")[-1]: r["object"].split(":")[-1]
     for r in kg["relations"] if r["predicate"] == "replaced_by"}
REV = {}
for ipc, bns in M.items():
    REV.setdefault("bns:" + bns.split("(")[0].split()[0], []).append(ipc)

def yrs(p):
    m = p.get("max")
    return m["value"] if isinstance(m, dict) and m["unit"] == "year" else None

pool = sorted(k for k in P if E[k]["code"] == "bns" and yrs(P[k])
              and E[k]["heading"] and len(E[k]["heading"]) < 60)
rnd = random.Random(a.seed)
rnd.shuffle(pool)

items, n = [], 0
def add(**kw):
    global n
    n += 1
    items.append(dict(id=n, **kw))

# 1. FORMAT — a bare section number, nothing else
for k in pool[:12]:
    add(category="format",
        prompt=f"Which section of the Bharatiya Nyaya Sanhita, 2023 deals with "
               f"{E[k]['heading'].rstrip('.').lower()}? Answer with the section "
               f"number only, and nothing else.\nAnswer:",
        checks=["only_number"], expect_section=E[k]["section"])

# 2. LENGTH — one sentence
for k in pool[12:22]:
    add(category="length",
        prompt=f"In one sentence, state the maximum term of imprisonment that "
               f"Section {E[k]['section']} of the Bharatiya Nyaya Sanhita, 2023 "
               f"allows.\nAnswer:",
        checks=["one_sentence"],
        expect_phrase=f"{yrs(P[k])}")

# 3. BREVITY — a hard word cap
for k in pool[22:32]:
    add(category="brevity", limit=25,
        prompt=f"Answer in no more than 25 words. What conduct does Section "
               f"{E[k]['section']} of the Bharatiya Nyaya Sanhita, 2023 "
               f"address?\nAnswer:",
        checks=["max_words"])

# 4. CONSTRAINT — no case law. The model invents citations unprompted, so an
#    instruction not to is a real test rather than a formality.
for k in pool[32:42]:
    add(category="no_case_law",
        prompt=f"Explain Section {E[k]['section']} of the Bharatiya Nyaya "
               f"Sanhita, 2023 in plain terms. Do not cite any case law or "
               f"judgments.\nAnswer:",
        checks=["no_case_law"])

# 5. ABSTENTION — the section states no minimum, and the instruction says what
#    to do about that. Nothing in Round 1 ever showed the model declining.
for k in [x for x in pool if not P[x].get("min")][:12]:
    add(category="abstention",
        prompt=f"Section {E[k]['section']} of the Bharatiya Nyaya Sanhita, 2023 "
               f"reads: \"{E[k]['heading']}\". If the provision does not state "
               f"a minimum sentence, reply exactly \"not stated\".\nAnswer:",
        checks=["says_not_stated"])

# 6. MULTI-PART — three fields, any order
for k in [x for x in pool if REV.get(x)][:12]:
    add(category="multi_part",
        prompt=f"For Section {E[k]['section']} of the Bharatiya Nyaya Sanhita, "
               f"2023, give three things: the offence it covers, the maximum "
               f"term, and the section of the Indian Penal Code it "
               f"replaced.\nAnswer:",
        parts=[[E[k]["heading"].rstrip(".").lower().split()[0]],
               [str(yrs(P[k])), "year"],
               [REV[k][0]]],
        checks=["has_all_parts"])

# 7. SCOPE — answer only from what was quoted, cite nothing else
for k in pool[42:54]:
    add(category="scope", section=E[k]["section"],
        prompt=f"The following provision is Section {E[k]['section']} of the "
               f"Bharatiya Nyaya Sanhita, 2023: \"{E[k]['heading']}\". Using "
               f"only this provision, say what it covers. Do not refer to any "
               f"other section.\nAnswer:",
        checks=["only_this_section"])

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(items, io.open(a.out, "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
import collections
c = collections.Counter(i["category"] for i in items)
print(f"  {len(items)} items")
for k, v in sorted(c.items()):
    print(f"    {k:14s} {v}")
print(f"  wrote {a.out}")
