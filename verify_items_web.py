#!/usr/bin/env python3
"""
verify_items_web.py — check a sample of gold answers against outside sources.

    python verify_items_web.py --emit --n 12        # writes queries to run
    ... run each query, save findings to web_results.json ...
    python verify_items_web.py --score

TWO PHASE, because a script cannot run the search. WebSearch is an agent-side
tool with no local API key, so this emits the queries and scores the answers
while the searching happens in between. That is a limitation of the setup, not
a design preference, and it is why the sample is small.

WHAT THIS CATCHES THAT THE OTHER CHECKS CANNOT. audit_kit_items.py tests form:
duplicate options, position bias, copyable cues. It cannot tell whether a
provision says what we claim. That gap is not hypothetical -- the IPC mapping
table pairs 42 of 462 headings with another section's text, so IPC 347 carried
IPC 316's body, and no statistical check would ever have flagged it. A search
would, and did.

SCOPE IT DELIBERATELY. 25-30 items, never the whole set. Search is slow and
rate limited, and secondary Indian legal sites disagree with each other often
enough that an automated verdict over 1,600 items would produce more false
alarms than findings. This is a spot check for SYSTEMATIC error -- a whole
task mis-keyed, a source column misaligned -- not a per-item oracle.

A MISMATCH IS A PROMPT TO LOOK, NOT A VERDICT. When the search disagrees with
our gold, the item may be wrong, or the site may be, or the section may have
been amended. Read the provision before changing anything.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ACT_QUERY = {
    "bns": "BNS 2023 Bharatiya Nyaya Sanhita section",
    "bnss": "BNSS 2023 Bharatiya Nagarik Suraksha Sanhita section",
    "bsa": "BSA 2023 Bharatiya Sakshya Adhiniyam section",
    "ipc": "Indian Penal Code section",
    "crpc": "Code of Criminal Procedure 1973 section",
    "evid": "Indian Evidence Act 1872 section",
}
STOP = set("the a an of or and to in for by with be is are shall any "
           "such person who whoever which that on at from not no".split())


def keyterms(t, k=6):
    w = [x for x in re.sub(r"[^A-Za-z ]", " ", t).lower().split()
         if x not in STOP and len(x) > 3]
    seen, out = set(), []
    for x in w:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out[:k]


def emit(a):
    items = json.load(io.open(a.items, encoding="utf-8"))
    # only items whose key identifies a real provision, so a query can be built
    ok = [i for i in items
          if ":" in i["task"] and str(i.get("key", "")).strip()
          and i["task"].split(":")[1] in ACT_QUERY]
    rnd = random.Random(a.seed)
    by = {}
    for i in ok:
        by.setdefault(i["task"], []).append(i)
    picked = []
    for t in sorted(by):
        sel = by[t]
        rnd.shuffle(sel)
        picked += sel[:max(1, a.n // max(1, len(by)))]
    rnd.shuffle(picked)
    picked = picked[:a.n]

    out = []
    for i in picked:
        code = i["task"].split(":")[1]
        gold = i["choices"][i["answer"]].strip()
        sec = str(i["key"])
        numeric = bool(re.fullmatch(r"\d+[A-Z]{0,2}", sec))
        q = (f"{ACT_QUERY[code]} {sec}" if numeric
             else f"{ACT_QUERY[code]} {' '.join(sec.split()[:8])}")
        out.append({"task": i["task"], "key": sec, "query": q,
                    "gold": gold[:180], "expect_terms": keyterms(gold),
                    "numeric_key": numeric})
    p = os.path.join(a.dir, "web_queries.json")
    os.makedirs(a.dir, exist_ok=True)
    json.dump(out, io.open(p, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"  {len(out)} queries -> {p}\n")
    for n, q in enumerate(out, 1):
        print(f"  {n:>2}. [{q['task']}] {q['query']}")
        print(f"      expect: {', '.join(q['expect_terms'])}")
    print(f"\n  run each, then save findings as "
          f"{os.path.join(a.dir, 'web_results.json')}:")
    print('  [{"n": 1, "text": "<what the search returned>"}, ...]')
    return 0


def score(a):
    qs = json.load(io.open(os.path.join(a.dir, "web_queries.json"),
                           encoding="utf-8"))
    rp = os.path.join(a.dir, "web_results.json")
    if not os.path.exists(rp):
        sys.exit(f"no results at {rp} — run the queries first")
    res = {r["n"]: r["text"].lower()
           for r in json.load(io.open(rp, encoding="utf-8"))}
    rows, agree = [], 0
    for n, q in enumerate(qs, 1):
        txt = res.get(n)
        if txt is None:
            continue
        hit = [t for t in q["expect_terms"] if t in txt]
        frac = len(hit) / max(1, len(q["expect_terms"]))
        # majority of the gold's distinctive terms present in what the search
        # returned for that provision
        ok = frac >= 0.5
        agree += ok
        rows.append({"n": n, "task": q["task"], "key": q["key"],
                     "match_frac": round(frac, 2), "confirmed": ok,
                     "missing": [t for t in q["expect_terms"] if t not in txt],
                     "gold": q["gold"][:110]})
    print(f"{'n':>3} {'task':18s} {'key':10s} {'match':>6}  verdict")
    for r in rows:
        v = "confirmed" if r["confirmed"] else "CHECK — gold not corroborated"
        print(f"{r['n']:>3} {r['task']:18s} {str(r['key'])[:10]:10s} "
              f"{100*r['match_frac']:5.0f}%  {v}")
        if not r["confirmed"]:
            print(f"     gold: {r['gold']}")
            print(f"     absent from search: {', '.join(r['missing'])}")
    print(f"\n{agree}/{len(rows)} corroborated")
    print("A miss is a prompt to read the provision, not a verdict: the site "
          "may be wrong,\nor the section amended, as often as our item is.")
    op = os.path.join(a.dir, "web_verification.json")
    json.dump({"n": len(rows), "corroborated": agree, "rows": rows},
              io.open(op, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"wrote {op}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="shared_eval_v2/kit_v2_items.json")
    ap.add_argument("--dir", default=os.path.join("docs", "review_pack"))
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20260906)
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    if a.emit:
        return emit(a)
    if a.score:
        return score(a)
    ap.error("give --emit or --score")


if __name__ == "__main__":
    sys.exit(main())
