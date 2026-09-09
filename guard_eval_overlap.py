#!/usr/bin/env python3
"""
guard_eval_overlap.py — refuse to ship training data that contains eval answers.

    python guard_eval_overlap.py --train data/r2/a4_v3.jsonl
    python guard_eval_overlap.py --train data/r2/a4_v3.jsonl --strict-all

Exit 0 clean, 2 on a violation. Meant to run at the END of any A4 build, so a
contaminated set is never written rather than discovered three evals later.

WHY IT EXISTS

A4 and shared_eval/code_probe.json were generated from the same 1,059 sections
and the same verified IPC/BNS table. 473 of the kit's 821 items therefore have
their answer sentence verbatim in the training data, and four tasks -- all
three current-code cloze tasks, and punishment -- have no clean items left at
all. That was discovered after an SFT run had been trained and scored, and the
apparent gains on mapping (70.0 to 98.6) and punishment (28.3 to 50.0) turned
out to be recall of training sentences. A day of analysis went into numbers
that could not mean what they appeared to.

Had this existed then, the build would have failed at 473 and the sections
would have been partitioned first.

THE THREE EVALS ARE NOT TREATED ALIKE, and the asymmetry is deliberate rather
than convenient:

    instructions.json   HARD FAIL at any collision. Currently 0/78, and it is
                        the only eval contamination cannot touch -- whether a
                        model obeys "answer with the section number only" is
                        independent of what it memorised. Losing it would leave
                        nothing clean to measure with.
    scenarios.json      HARD FAIL. Currently 0/71, and it produced the only
                        real base-vs-SFT signal we have.
    code_probe.json     REPORT ONLY. Already 473/821. Enforcing zero would
                        require deleting the statute text A4 exists to teach,
                        so the cost is recorded and clean_subset.py scores the
                        387 survivors instead.

--strict-all makes code_probe fail too, for a build that is deliberately
partitioned and wants to prove it.

WHAT COUNTS AS A COLLISION differs per eval, because what would be memorised
differs:

    an MCQ item      its prompt plus the GOLD answer, tail-matched: that is the
                     sentence a model could complete from memory
    an instruction   the instruction phrasing itself, minus the "Answer:" cue.
                     Hold out the PHRASING, not the section -- a model must
                     still be taught every section, and the question is whether
                     the format skill transfers to wording it never saw
    a scenario       the fact pattern, which is hand-written and appears
                     nowhere else

A FALSE NEGATIVE IS THE DANGER HERE, not a false positive, so matching is
deliberately loose: normalised whitespace, lowercase, and a prefix rather than
the whole string.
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


def norm(s):
    return " ".join(str(s).lower().split())


def load_train(paths):
    blob, n = [], 0
    for p in paths:
        if p.endswith(".jsonl"):
            for line in io.open(p, encoding="utf-8"):
                blob.append(norm(json.loads(line).get("text", "")))
                n += 1
        else:
            d = json.load(io.open(p, encoding="utf-8"))
            for r in (d if isinstance(d, list) else d.get("items", [])):
                blob.append(norm(r.get("text", "") if isinstance(r, dict)
                                 else r))
                n += 1
    return "\n".join(blob), n


def probe_mcq(kit, blob, tail=14):
    bad = collections.Counter()
    tot = collections.Counter()
    for it in kit:
        tot[it["task"]] += 1
        gold = it["choices"][it["answer"]].strip()
        s = " ".join(norm(it["prompt"] + " " + gold).split()[-tail:])
        if s in blob:
            bad[it["task"]] += 1
    return bad, tot


def probe_instructions(ins, blob, head=70):
    bad = []
    for it in ins:
        p = re.sub(r"\s*Answer:\s*$", "", it["prompt"])
        if norm(p)[:head] in blob:
            bad.append((it.get("id"), it["category"]))
    return bad


def probe_scenarios(sc, blob, head=60):
    return [s["n"] for s in sc if norm(s["facts"])[:head] in blob]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True,
                    help="the training files about to be shipped")
    ap.add_argument("--shared", default="shared_eval")
    ap.add_argument("--strict-all", action="store_true",
                    help="fail on code_probe too, for a partitioned build")
    ap.add_argument("--report", default=os.path.join("data", "r2",
                                                     "guard_report.json"))
    a = ap.parse_args()

    blob, n_items = load_train(a.train)
    print(f"  training set: {n_items:,} items from "
          f"{', '.join(os.path.basename(p) for p in a.train)}\n")

    fail, doc = [], {"generated": datetime.now().isoformat(timespec="seconds"),
                     "train": a.train, "train_items": n_items, "evals": {}}

    # ---- instruction: hard fail ------------------------------------------
    ip = os.path.join(a.shared, "instructions.json")
    if os.path.exists(ip):
        ins = json.load(io.open(ip, encoding="utf-8"))
        bad = probe_instructions(ins, blob)
        doc["evals"]["instructions.json"] = {"items": len(ins),
                                             "collisions": len(bad),
                                             "enforced": True}
        ok = not bad
        print(f"  {'OK  ' if ok else 'FAIL':5s} instructions.json  "
              f"{len(bad):>4}/{len(ins):<4} collide   HARD FAIL at any")
        if bad:
            fail.append(f"instructions.json: {len(bad)} phrasings are in the "
                        f"training set")
            for i, c in bad[:5]:
                print(f"         item {i} [{c}]")
            print("         Hold out the PHRASING: train on different wording "
                  "for the\n         same instruction, so the eval measures "
                  "transfer.")

    # ---- extraction: hard fail --------------------------------------------
    # These items exist BECAUSE the punishment task was contaminated: 59 of its
    # 60 gold sentences are quoted verbatim in A4, so only one survives the
    # clean subset. The extraction items ask for a value instead of a clause --
    # "maximum term under s.149?" -> "life" -- and that only stays uncontaminated
    # if their PHRASING is kept out of the training set too. Guarding them is
    # the whole reason they are worth building.
    xp = os.path.join(a.shared, "extraction.json")
    if os.path.exists(xp):
        xs = json.load(io.open(xp, encoding="utf-8"))
        bad = probe_instructions(xs, blob)      # same {prompt, category} shape
        doc["evals"]["extraction.json"] = {"items": len(xs),
                                           "collisions": len(bad),
                                           "enforced": True}
        ok = not bad
        print(f"  {'OK  ' if ok else 'FAIL':5s} extraction.json    "
              f"{len(bad):>4}/{len(xs):<4} collide   HARD FAIL at any")
        if bad:
            fail.append(f"extraction.json: {len(bad)} prompts are in the "
                        f"training set")
            for i, c in bad[:5]:
                print(f"         item {i} [{c}]")

    # ---- scenarios: hard fail --------------------------------------------
    sp = os.path.join(a.shared, "scenarios.json")
    if os.path.exists(sp):
        sc = json.load(io.open(sp, encoding="utf-8"))["items"]
        bad = probe_scenarios(sc, blob)
        doc["evals"]["scenarios.json"] = {"items": len(sc),
                                          "collisions": len(bad),
                                          "enforced": True}
        ok = not bad
        print(f"  {'OK  ' if ok else 'FAIL':5s} scenarios.json     "
              f"{len(bad):>4}/{len(sc):<4} collide   HARD FAIL at any")
        if bad:
            fail.append(f"scenarios.json: {len(bad)} fact patterns are in the "
                        f"training set")
            print(f"         scenarios {bad[:8]}")

    # ---- code probe: report, or fail under --strict-all -------------------
    kp = os.path.join(a.shared, "code_probe.json")
    if os.path.exists(kp):
        kit = json.load(io.open(kp, encoding="utf-8"))
        bad, tot = probe_mcq(kit, blob)
        nb, nt = sum(bad.values()), sum(tot.values())
        doc["evals"]["code_probe.json"] = {
            "items": nt, "collisions": nb, "enforced": bool(a.strict_all),
            "by_task": {t: [bad.get(t, 0), tot[t]] for t in tot}}
        tag = "HARD FAIL" if a.strict_all else "reported, not enforced"
        print(f"  {'FAIL' if a.strict_all and nb else 'note':5s} "
              f"code_probe.json    {nb:>4}/{nt:<4} collide   {tag}")
        gone = [t for t in tot if bad.get(t, 0) == tot[t]]
        if gone:
            print(f"         no clean items left in: {', '.join(sorted(gone))}")
        if a.strict_all and nb:
            fail.append(f"code_probe.json: {nb} items")

    os.makedirs(os.path.dirname(a.report) or ".", exist_ok=True)
    doc["failed"] = fail
    json.dump(doc, io.open(a.report, "w", encoding="utf-8"), indent=1)

    if fail:
        print(f"\n  REFUSING THE BUILD — {len(fail)} eval(s) contaminated:")
        for f in fail:
            print(f"    {f}")
        print("\n  A contaminated eval reads as a capability gain. Partition "
              "the\n  training set, or move the affected items out of the "
              "eval, before\n  shipping this.")
        return 2
    print(f"\n  clean: nothing in the training set answers a protected eval")
    print(f"  wrote {a.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
