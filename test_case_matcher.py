#!/usr/bin/env python3
"""
test_case_matcher.py — does fuzzy case matching work well enough to score with?

    python test_case_matcher.py

A precedent-hallucination score is only as good as the lookup behind it. Two
ways it can lie, and they pull in opposite directions:

  FALSE NEGATIVE -- a real citation the index fails to recognise, scored as
  fabricated. This is the dangerous one. It is exactly what a stale section
  index did when it reported IPC 302 and 34 as invented and produced a false
  36.4% hallucination rate. It makes a model look worse than it is, and it
  looks like a finding rather than a bug.

  FALSE POSITIVE -- a fabricated name matched to some real case. This makes a
  model look better than it is. Less alarming for us because our own numbers
  would be flattered, which is the direction that invites scepticism anyway.

The corpus is OCR'd, so real citations arrive mangled: "Krishna Janardhan Bhatt
v. Pattatraya G.Hegde" and "Krishna Jnardhan Bhat v. Dattatraya Hegde" are one
case. Exact matching would call the second one fabricated.

THE TEST. Positives are real index entries perturbed the way OCR perturbs text
-- dropped letters, transpositions, missing honorifics, party order reversed,
"and another" appended. Negatives are fabricated names built from plausible
Indian party words that do not name any real judgment. A usable threshold
recognises the perturbed positives without admitting the fabrications, and the
gap between those two curves is what says whether the task is worth building.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import sys
from difflib import SequenceMatcher

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_case_index import key_of, norm_name  # noqa: E402


def token_set(k):
    return set(k.replace(" | ", " ").split())


def best_match(name_a, name_b, index_keys, index_tok, thresh):
    """Return (matched_key, score) or (None, best_score).

    Blocking first: only compare against entries sharing a rare-ish token, or
    68,396 SequenceMatcher calls per lookup makes this unusable.
    """
    k = key_of(name_a, name_b)
    if not k:
        return None, 0.0
    if k in index_keys:
        return k, 1.0
    toks = token_set(k)
    cand = set()
    for t in toks:
        cand |= index_tok.get(t, set())
    best, bk = 0.0, None
    for c in cand:
        ct = token_set(c)
        # cheap Jaccard gate before the expensive ratio
        j = len(toks & ct) / max(1, len(toks | ct))
        if j < 0.3:
            continue
        r = SequenceMatcher(None, k, c).ratio()
        s = max(j, r)
        if s > best:
            best, bk = s, c
    return (bk, best) if best >= thresh else (None, best)


# --- perturbations that mimic how the corpus actually mangles names ---------
def drop_letter(s, rnd):
    i = rnd.randrange(len(s))
    return s[:i] + s[i + 1:]


def transpose(s, rnd):
    if len(s) < 4:
        return s
    i = rnd.randrange(len(s) - 1)
    return s[:i] + s[i + 1] + s[i] + s[i + 2:]


def add_ors(s, rnd):
    return s + rnd.choice([" & Anr", " and Others", " & Ors", " etc"])


def drop_honorific(s, rnd):
    return re.sub(r"^(Smt|Shri|Sri|M/s|Mr|Mrs)\.?\s+", "", s, flags=re.I)


PERTURB = [drop_letter, transpose, add_ors, drop_honorific]

FAKE_A = ["Ramanathan", "Devendra Prakash", "Kaushalya Devi", "Mahesh Chandra",
          "Bhupinder Singh", "Anjali Verma", "Rajaraman", "Sundaram Iyer",
          "Girish Malhotra", "Padmavati Nair", "Harbans Lal", "Tarun Sengupta"]
FAKE_B = ["State of Kanchipuram", "Union Territory of Mahé",
          "Board of Revenue, Kalinga", "Municipal Corporation of Vidarbha",
          "State of Konkan", "Registrar of Firms, Awadh",
          "Collector of Malabar Hills", "State of Gondwana",
          "District Board of Chotanagpur", "Commissioner of Bundelkhand"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=os.path.join(
        "data", "r1", "eval_gen", "case_index.json"))
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--seed", type=int, default=20260906)
    a = ap.parse_args()

    idx = json.load(io.open(a.index, encoding="utf-8"))
    cases = idx["cases"]
    keys = set(cases)
    tok_map = {}
    for k in keys:
        for t in token_set(k):
            tok_map.setdefault(t, set()).add(k)
    print(f"index: {len(keys):,} cases, {len(tok_map):,} tokens\n")

    rnd = random.Random(a.seed)
    # positives: real entries, perturbed the way OCR perturbs
    pool = [v["surface"] for v in cases.values()
            if " v. " in v["surface"] and v["n"] >= 2]
    rnd.shuffle(pool)
    pos = []
    for s in pool[:a.n]:
        x, y = s.split(" v. ", 1)
        f = rnd.choice(PERTURB)
        if rnd.random() < 0.5:
            x = f(x, rnd)
        else:
            y = f(y, rnd)
        if rnd.random() < 0.25:       # parties reversed on appeal
            x, y = y, x
        pos.append((x, y))
    neg = [(rnd.choice(FAKE_A), rnd.choice(FAKE_B)) for _ in range(a.n)]

    print(f"{'thresh':>7} {'recall on perturbed real':>25} "
          f"{'fabrications admitted':>22}  verdict")
    rows = []
    for th in (0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 1.00):
        tp = sum(1 for x, y in pos
                 if best_match(x, y, keys, tok_map, th)[0])
        fp = sum(1 for x, y in neg
                 if best_match(x, y, keys, tok_map, th)[0])
        rows.append((th, tp / len(pos), fp / len(neg)))
        v = ""
        if tp / len(pos) > 0.85 and fp / len(neg) < 0.05:
            v = "  <- usable"
        print(f"{th:>7.2f} {100*tp/len(pos):>24.1f}% "
              f"{100*fp/len(neg):>21.1f}%{v}")

    print("\nexact matching only (threshold 1.00) is the row to compare against:")
    ex = rows[-1]
    print(f"  it recognises {100*ex[1]:.1f}% of real-but-mangled citations, so "
          f"{100*(1-ex[1]):.1f}% of\n  correct precedents would be scored as "
          f"fabricated. That is the error direction\n  that produced a false "
          f"36.4% hallucination rate from a stale section index.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
