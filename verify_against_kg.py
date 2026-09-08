#!/usr/bin/env python3
"""
verify_against_kg.py — check generated text against the legal knowledge graph.

    # filter a synthetic item set
    python verify_against_kg.py --items data/r2/a4_api.jsonl --out data/r2/a4_api.clean.jsonl

    # score a model's free text (no supplied triples to check against)
    python verify_against_kg.py --text data/r1/reports/scenario_ours_raw.json --free

WHAT THIS IS FOR

Two jobs that turn out to be the same job.

As a FILTER, it decides whether a generated item may enter the corpus. The
model is handed the facts in its prompt and asked only for phrasing or a
scenario consistent with them, so anything it says about section numbers,
terms or mappings is checkable against the graph that supplied them.

As an EVALUATION, it scores our own model's output and produces the metric the
curation guide calls constraint-violation rate. Nothing we have measures the
failure we actually see:

    "Theft is punishable under Section 303 BNS with imprisonment for life ...
     the punishment ... is provided in Section 305 IPC."

Every section number there is real, so the hallucination metric scores it
perfectly. It is wrong three times over, and each one is a rule below.

SOUND, NOT COMPLETE -- and the distinction is the whole design
--------------------------------------------------------------

It only ever checks BOUNDS and IDENTITY, never judgement:

    exists          a cited section is in the code it is attributed to
    supplied        a cited section was among the facts given (filter mode)
    envelope        a stated term lies inside the statutory range
    era             no repealed provision presented as current law
    mapping         an IPC->BNS pair matches the verified table

A statute fixes the range; the judge chooses inside it. So "two years for
theft" cannot be marked wrong -- it is lawful and unverifiable from the section
alone -- while "imprisonment for life" exceeds the three-year maximum and can
be. That asymmetry is deliberate: the checker must never accuse a lawful
answer, because a legal tool that cries wolf is worse than one that stays
quiet.

It therefore CANNOT verify that a fact pattern engages the offence it claims.
"A takes B's bicycle intending to return it" is not theft -- dishonest
intention is missing -- and no rule here catches that. Items needing that
judgement are counted separately and flagged for reading, never passed as
verified.

REPORT TRIGGER FREQUENCY, NOT JUST VIOLATIONS. The guide is explicit: a low
violation rate may only mean the constraints rarely fired. A model that cites
nothing scores a perfect zero. Both numbers are printed together, always.
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import re
import sys
from datetime import datetime

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# "Section 303", "s. 303", "u/s 303", "Section 318(4)"
SEC = re.compile(r"(?:section|sec\.?|s\.|u/s)\s*(\d+\s*(?:\([0-9a-z]+\))?)",
                 re.I)
# which code a citation is attributed to, looking rightwards then leftwards
CODE_HINT = [
    (re.compile(r"\bBNSS\b|Nagarik Suraksha", re.I), "bnss"),
    (re.compile(r"\bBSA\b|Sakshya", re.I), "bsa"),
    (re.compile(r"\bBNS\b|Nyaya Sanhita", re.I), "bns"),
    (re.compile(r"\bIPC\b|Penal Code", re.I), "ipc"),
    (re.compile(r"\bCrPC\b|Criminal Procedure", re.I), "crpc"),
    (re.compile(r"Evidence Act", re.I), "evid"),
]
TERM = re.compile(r"(?:extend(?:ing)? to|for a term of|of)\s+"
                  r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten|"
                  r"fourteen|twenty)\s+(years?|months?)", re.I)
LIFE = re.compile(r"imprisonment for life", re.I)
DEATH = re.compile(r"\bdeath (?:penalty|sentence)?\b", re.I)
WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
           "seven": 7, "eight": 8, "nine": 9, "ten": 10, "fourteen": 14,
           "twenty": 20}
REPEALED = {"ipc", "crpc", "evid"}
CURRENT = re.compile(r"\bis punishable under\b|\bis governed by\b|"
                     r"\bunder the current law\b|\bas it now stands\b", re.I)


def months(v, unit):
    n = int(v) if str(v).isdigit() else WORDNUM.get(str(v).lower())
    if n is None:
        return None
    return n * (12 if unit.lower().startswith("year") else 1)


def env_max_months(p):
    """Upper bound of a punishment envelope in months, or a sentinel."""
    mx = p.get("max")
    if p.get("alternatives"):
        return "severe"                       # life or death is the ceiling
    if mx in ("life", "death"):
        return "severe"
    if isinstance(mx, dict):
        return months(mx["value"], mx["unit"])
    return None


class Checker:
    def __init__(self, kg):
        self.ents = kg["entities"]
        self.pun, self.map_ = {}, {}
        for r in kg["relations"]:
            if r["predicate"] == "punished_by":
                self.pun[r["subject"]] = r["object"]
            elif r["predicate"] == "replaced_by":
                self.map_[r["subject"].split(":")[-1]] = r["object"].split(":")[-1]
        self.valid = collections.defaultdict(set)
        for k in self.ents:
            c, s = k.split(":")
            self.valid[c].add(s)

    def code_of(self, text, pos):
        """NEAREST code mention after the citation, else nearest before it.

        Nearest by POSITION, not first by list order. A sentence like
        "Section 420 IPC corresponds to Section 318(4) BNS" contains both
        codes in the window after 420; taking the first pattern that matched
        attributed 420 to the BNS and reported a correct statement as an
        invented section. In a mapping sentence -- which is most of what we
        want to check -- both codes are always present, so this was not an
        edge case but the common one.
        """
        after, before = text[pos:pos + 90], text[max(0, pos - 90):pos]
        hits = [(m.start(), code) for rx, code in CODE_HINT
                for m in [rx.search(after)] if m]
        if hits:
            return min(hits)[1]
        hits = [(m.start(), code) for rx, code in CODE_HINT
                for m in [list(rx.finditer(before))[-1:]] if m
                for m in m]
        if hits:
            return max(hits)[1]
        return None

    def check(self, text, supplied=None, era="bns"):
        """Return (violations, triggers). Triggers are checks that FIRED."""
        v, t = [], collections.Counter()
        seen_era = set()
        for m in SEC.finditer(text):
            sec = re.sub(r"\s+", "", m.group(1))
            code = self.code_of(text, m.end())
            if code is None:
                continue
            t["citation"] += 1
            # A SUB-CLAUSE IS A REAL CITATION. The graph holds section-level
            # entities (bns:1..358), but "Section 2(9) BNS" cites clause 9 of
            # section 2 and is perfectly proper -- 138 of the 523 verified
            # mappings target one, so testing the full string would accuse a
            # QUARTER of all correct mapping statements. Found by running the
            # baseline: the model wrote "Section 25 IPC now appears as Section
            # 2(9) BNS", which our own table confirms, and the checker called
            # it invented. Strip the parenthetical, keep it for display.
            base = sec.split("(")[0]
            if code in self.valid:
                if base not in self.valid[code]:
                    v.append(("exists", f"{code}:{sec} is not a section of "
                                        f"that code"))
            if supplied is not None and f"{code}:{sec}" not in supplied:
                v.append(("supplied", f"{code}:{sec} was not among the facts "
                                      f"given"))
            if era == "bns" and code in REPEALED and CURRENT.search(text):
                # one finding per (code, section): the same citation appearing
                # three times in a paragraph is one error, not three, and
                # inflating the count would misreport the violation rate
                if ("era", code, sec) not in seen_era:
                    seen_era.add(("era", code, sec))
                    t["era"] += 1
                    v.append(("era", f"{code.upper()} {sec} presented as "
                                     f"current law"))

        # ---- envelope: only checkable when a section AND a term co-occur ---
        secs = [(re.sub(r"\s+", "", m.group(1)), self.code_of(text, m.end()))
                for m in SEC.finditer(text)]
        keyed = [f"{c}:{s}" for s, c in secs if c in self.valid]
        for key in keyed:
            p = self.pun.get(key)
            if not p:
                continue
            cap = env_max_months(p)
            if cap is None:
                continue
            t["envelope"] += 1
            if cap == "severe":
                continue                     # nothing can exceed life/death
            for tm in TERM.finditer(text):
                got = months(tm.group(1), tm.group(2))
                if got and got > cap:
                    v.append(("envelope", f"{key} allows at most {cap} months; "
                                          f"text states {got}"))
            if LIFE.search(text) or DEATH.search(text):
                v.append(("envelope", f"{key} allows at most {cap} months; "
                                      f"text states life or death"))

        # ---- mapping against the verified table ---------------------------
        # BOTH ORDERS. "IPC 302 ... BNS 103" and "Section 302 IPC ... Section
        # 105 BNS" are equally common in legal prose, and a first version only
        # matched the prefix form -- so the wrong-mapping test case passed
        # clean, which is the failure a checker must never have.
        pairs = []
        for m in re.finditer(r"(?:IPC|Penal Code)\D{0,24}?(\d+[A-Z]?)\D{0,70}?"
                             r"(?:BNS|Nyaya Sanhita)\D{0,24}?"
                             r"(\d+(?:\([0-9a-z]+\))?)", text, re.I):
            pairs.append((m.group(1), m.group(2)))
        for m in re.finditer(r"(\d+[A-Z]?)\s*(?:of the\s*)?"
                             r"(?:IPC|Indian Penal Code)\D{0,70}?"
                             r"(\d+(?:\([0-9a-z]+\))?)\s*"
                             r"(?:of the\s*)?(?:BNS|Bharatiya Nyaya Sanhita)",
                             text, re.I):
            pairs.append((m.group(1), m.group(2)))
        for ipc, bns in pairs:
            if ipc in self.map_:
                t["mapping"] += 1
                if self.map_[ipc] != bns:
                    v.append(("mapping", f"IPC {ipc} maps to BNS "
                                         f"{self.map_[ipc]}, not {bns}"))
        return v, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", default=os.path.join("data", "r2", "kg.json"))
    ap.add_argument("--items", help="JSONL with a `text` field to filter")
    ap.add_argument("--text", help="JSON list/dict of free model output")
    ap.add_argument("--field", default="text")
    ap.add_argument("--free", action="store_true",
                    help="no supplied triples: skip the `supplied` rule")
    ap.add_argument("--out", help="write surviving items here")
    ap.add_argument("--report", default=os.path.join("data", "r2",
                                                     "verify_report.json"))
    a = ap.parse_args()

    kg = json.load(io.open(a.kg, encoding="utf-8"))
    ck = Checker(kg)

    rows = []
    if a.items:
        rows = [json.loads(l) for l in io.open(a.items, encoding="utf-8")]
    elif a.text:
        d = json.load(io.open(a.text, encoding="utf-8"))
        # PICK THE FIRST KEY THAT HOLDS A LIST. scenario_eval writes
        # "scenarios" as an integer COUNT and puts the generations under
        # "items", so keying on the plausible-sounding name iterated a number
        # and crashed with "'int' object is not iterable" -- after the model
        # run it was meant to check had already finished.
        seq = d if isinstance(d, list) else next(
            (d[k] for k in ("items", "generations", "scenarios", "per_item")
             if isinstance(d.get(k), list)), [])
        if not seq:
            sys.exit(f"{a.text} holds no list of generations. Keys: "
                     f"{sorted(d)[:10]}")
        rows = [x if isinstance(x, dict) else {"text": x} for x in seq]
    else:
        sys.exit("give --items or --text")

    kept, rej = [], []
    by_rule, trig = collections.Counter(), collections.Counter()
    n_any = 0
    for r in rows:
        txt = r.get(a.field) or r.get("output") or ""
        sup = None if a.free else r.get("supplied")
        v, t = ck.check(txt, supplied=sup)
        trig.update(t)
        if v:
            n_any += 1
            for rule, _ in v:
                by_rule[rule] += 1
            rej.append({**r, "violations": v})
        else:
            kept.append(r)

    n = max(1, len(rows))
    print(f"  {len(rows):,} items checked\n")
    print(f"  {'rule':12s} {'violations':>11}  {'times the rule FIRED':>21}")
    for rule in ("exists", "supplied", "era", "envelope", "mapping"):
        fired = trig.get({"exists": "citation", "supplied": "citation",
                          "era": "era", "envelope": "envelope",
                          "mapping": "mapping"}[rule], 0)
        print(f"  {rule:12s} {by_rule.get(rule,0):>11,}  {fired:>21,}")
    print(f"\n  items with >=1 violation: {n_any:,} ({100*n_any/n:.1f}%)")
    print(f"  items kept              : {len(kept):,} ({100*len(kept)/n:.1f}%)")
    print("\n  A LOW VIOLATION RATE IS NOT A GOOD SCORE ON ITS OWN: text that "
          "cites\n  nothing fires no rule and passes. Read the FIRED column "
          "beside it.")
    print("\n  NOT CHECKED: whether a scenario actually engages the offence it "
          "names.\n  That needs legal judgement, not a bound, and it is where "
          "the remaining\n  risk lives. Sample those by hand.")

    doc = {"generated": datetime.now().isoformat(timespec="seconds"),
           "checked": len(rows), "violations_by_rule": dict(by_rule),
           "rule_fired": dict(trig), "items_with_violation": n_any,
           "kept": len(kept),
           "sound_not_complete": (
               "bounds and identity only. A term inside the statutory range is "
               "lawful and unverifiable from the section, so it is never "
               "flagged; whether a fact pattern engages the offence is not "
               "checked at all."),
           "examples": rej[:20]}
    os.makedirs(os.path.dirname(a.report) or ".", exist_ok=True)
    json.dump(doc, io.open(a.report, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    if a.out:
        with io.open(a.out, "w", encoding="utf-8") as fh:
            for r in kept:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\n  wrote {a.out}")
    print(f"  wrote {a.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
