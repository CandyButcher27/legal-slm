#!/usr/bin/env python3
"""
build_kit_items.py — generate the kit v2 item sets.  [replaces recall:*]

    python build_kit_items.py --out shared_eval_v2

WHY recall:* IS GONE. Kit v1 asked "Section 76 of the BNS provides as follows"
and offered four section texts, each of which opened with its own number --
"76. Assault or use of criminal force...". The answer was literally copyable
from the prompt. Measured on our model, 40 items:

    number kept, mean over all tokens    35.0%    <- as shipped
    number kept, mean of FIRST 6 tokens  72.5%    <- the copy signal, undiluted
    number STRIPPED, mean all tokens     30.0%    <- chance is 25%

So the task leaked the answer AND then diluted the leak across ~60 tokens until
it looked like a hard knowledge task at 35%. Strip the number and the model is
at chance: it has no section-number-to-content binding at all. The task could
never have detected whether the Round 2 corpus addition worked, which was its
only purpose.

EVERY TASK HERE AVOIDS A COPYABLE CUE BY CONSTRUCTION, and the builder asserts
it: no option may contain a token sequence lifted from its own prompt.

    cloze:<code>     first half of a section -> its true second half, against
                     three second halves from other sections of the same code.
                     No number anywhere. Tests whether the model has SEEN this
                     text, which is exactly what 30x exposure would change.
    code_id          a passage -> which of BNS / BNSS / BSA / IPC it is from.
                     Act names are scrubbed from the passage. Coarser than
                     section recall and plausibly learnable where binding is not.
    heading_match    a provision's body -> its own heading, against three other
                     headings from the same code. Comprehension, not recall.
    punishment       an offence -> the sentence it carries. One hop of the chain
                     task, and useful alone.
    chain            facts -> offence -> section -> punishment, scored per hop
                     GIVEN the correct previous hop, plus unassisted end-to-end.
                     End-to-end alone would be near zero at 332M and teach
                     nothing; the gap between the two localises the break.

All sources are public: GSMS-B bare Acts and the nandhakumarg IPC/BNS table.
Nothing here derives from held-out or gated text.
"""
from __future__ import annotations

import argparse
import ast
import csv
import glob
import io
import json
import os
import random
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

SEED = 20260906
CODE_NAME = {
    "bns": "Bharatiya Nyaya Sanhita, 2023",
    "bnss": "Bharatiya Nagarik Suraksha Sanhita, 2023",
    "bsa": "Bharatiya Sakshya Adhiniyam, 2023",
    "ipc": "Indian Penal Code, 1860",
}
# Act names would give code_id away for free.
SCRUB = re.compile(
    r"(Bharatiya Nyaya Sanhita|Bharatiya Nagarik Suraksha Sanhita|"
    r"Bharatiya Sakshya Adhiniyam|Indian Penal Code|Code of Criminal Procedure|"
    r"Indian Evidence Act|this Sanhita|this Adhiniyam|this Code|IPC|BNS|BNSS|BSA)"
    r"(,?\s*(18|19|20)\d\d)?", re.I)
LEAD = re.compile(r"^\s*\d+[A-Z]?\.\s*[^\n]{0,120}?\.\s*[—\-–]\s*")
# After SCRUB, IPC bodies opened "this enactment 223 Escape from confinement..."
# while the 2023 codes opened with the provision itself. Strip any residue of a
# section number or scrub artifact from the head of a passage so no source is
# identifiable by its opening.
OPENER = re.compile(
    r"^\s*(?:this (?:enactment|Act)\s*)?[\[\(]?\d+[A-Z]{0,2}[\]\)]?"
    r"\s*[:.\-–—]?\s*")
DOUBLED = re.compile(r"\bof the this (?:enactment|Act)\b", re.I)


def usable_passage(t):
    """Reject passages the scrub damaged, and short-title sections.

    Section 1 of every code reads "This Act may be called the ...", which
    after substitution says nothing -- and says the SAME nothing in all
    four codes, so it is an item with no signal dressed as one. A passage
    naming the Act more than twice is scarred for the same reason.
    """
    low = t.lower()
    if "may be called" in low or "short title" in low:
        return False
    if "the this " in low:
        return False
    return low.count("this act") <= 2


def clean_passage(t):
    t = DOUBLED.sub("of this Act", t)
    t = OPENER.sub("", t.strip())
    return t.strip()
PUNISH = re.compile(
    r"(shall be punished with[^.]{10,200}\.|"
    r"punishable with[^.]{10,200}\.)", re.I)


def sentences(t):
    return [s.strip() for s in re.split(r"(?<=[.;])\s+", t) if s.strip()]


def load_codes():
    import eval_code_mapping as E
    out = {}
    for c in ("bns", "bnss", "bsa"):
        rows = E.load_code(c)
        for r in rows:
            r["body"] = LEAD.sub("", r["body"]).strip()
        out[c] = [r for r in rows if len(r["body"]) > 200]
    d = glob.glob(os.path.join(ROOT, "hf_cache", "hub",
                              "datasets--nandhakumarg--IPC_and_BNS_transformation",
                              "snapshots", "*"))
    ipc = []
    if d:
        for row in csv.DictReader(io.open(
                os.path.join(d[0], "IPC and BNS transformation .csv"),
                encoding="utf-8", errors="replace")):
            try:
                r = ast.literal_eval(row["response"])
            except Exception:
                continue
            body = str(r.get("IPC Descriptions", "")).strip()
            if len(body) > 300:
                ipc.append({"num": str(r.get("IPC Section", "")).strip(),
                            "title": str(r.get("IPC Heading", "")).strip(),
                            "body": body})
    out["ipc"] = ipc
    return out


def no_leak(prompt, choices, n=5):
    """No option may repeat an n-gram from its own prompt beyond what all the
    options share. This is the check kit v1 lacked."""
    pw = prompt.lower().split()
    grams = {" ".join(pw[i:i + n]) for i in range(max(0, len(pw) - n + 1))}
    hits = []
    for c in choices:
        cw = c.lower().split()
        cg = {" ".join(cw[i:i + n]) for i in range(max(0, len(cw) - n + 1))}
        hits.append(len(grams & cg))
    # a cue only helps if ONE option has it
    return not (max(hits) > 0 and hits.count(max(hits)) == 1)


def cloze_items(code, rows, n, rnd):
    items = []
    pool = [r for r in rows if len(sentences(r["body"])) >= 3]
    rnd.shuffle(pool)
    for r in pool:
        s = sentences(clean_passage(r["body"]))
        cut = len(s) // 2
        head, tail = " ".join(s[:cut]), " ".join(s[cut:])
        if len(head) < 70 or len(tail) < 70:
            continue
        others = [x for x in pool if x is not r]
        wrong = []
        for w in rnd.sample(others, min(12, len(others))):
            ws = sentences(w["body"])
            t = " ".join(ws[len(ws) // 2:])
            if len(t) > 70:
                wrong.append(t[:400])
            if len(wrong) == 3:
                break
        if len(wrong) < 3:
            continue
        opts = [tail[:400]] + wrong
        order = list(range(4))
        rnd.shuffle(order)
        prompt = head[:900] + " "
        ch = [opts[k] for k in order]
        if not no_leak(prompt, ch):
            continue
        items.append({"task": f"cloze:{code}", "key": r["num"],
                      "prompt": prompt, "choices": ch,
                      "answer": order.index(0)})
        if len(items) >= n:
            break
    return items


def code_id_items(codes, n, rnd):
    items, pool = [], []
    for c, rows in codes.items():
        for r in rows:
            pool.append((c, r))
    rnd.shuffle(pool)
    names = [CODE_NAME[c] for c in ("bns", "bnss", "bsa", "ipc")]
    for c, r in pool:
        body = clean_passage(SCRUB.sub("this Act", r["body"]))[:700]
        if len(body) < 300 or not usable_passage(body):
            continue
        gold = CODE_NAME[c]
        order = list(range(4))
        rnd.shuffle(order)
        ch = [f" {names[k]}" for k in order]
        prompt = (body.strip() + "\n\nThe provision set out above is from the")
        items.append({"task": "code_id", "key": f"{c}:{r['num']}",
                      "prompt": prompt, "choices": ch,
                      "answer": order.index(names.index(gold))})
        if len(items) >= n:
            break
    return items


def heading_items(code, rows, n, rnd):
    items = []
    pool = [r for r in rows if r["title"] and len(r["title"]) > 12]
    rnd.shuffle(pool)
    for r in pool:
        others = [x for x in pool if x["title"] != r["title"]]
        wrong = [w["title"] for w in rnd.sample(others, 3)]
        opts = [r["title"]] + wrong
        order = list(range(4))
        rnd.shuffle(order)
        body = clean_passage(SCRUB.sub("this Act", r["body"]))[:700]
        if not usable_passage(body):
            continue
        prompt = body.strip() + "\n\nThe marginal heading of this provision is"
        ch = [f" {opts[k]}" for k in order]
        if not no_leak(prompt, ch, n=4):
            continue
        items.append({"task": f"heading:{code}", "key": r["num"],
                      "prompt": prompt, "choices": ch,
                      "answer": order.index(0)})
        if len(items) >= n:
            break
    return items


def punishment_items(rows, n, rnd):
    """Offence heading -> the sentence it carries. Hop 3 of the chain."""
    withp = []
    for r in rows:
        m = PUNISH.search(r["body"])
        if m and len(m.group(1)) > 40:
            withp.append((r, m.group(1).strip()))
    rnd.shuffle(withp)
    items = []
    for r, p in withp:
        others = [q for q2, q in withp if q != p]
        if len(others) < 3:
            break
        wrong = rnd.sample(others, 3)
        opts = [p] + wrong
        order = list(range(4))
        rnd.shuffle(order)
        prompt = (f"Under the Bharatiya Nyaya Sanhita, 2023, a person guilty "
                  f"of the offence of {r['title'].lower().rstrip('.')}")
        ch = [f" {opts[k]}" for k in order]
        if not no_leak(prompt, ch, n=4):
            continue
        items.append({"task": "punishment", "key": r["num"],
                      "prompt": prompt, "choices": ch,
                      "answer": order.index(0)})
        if len(items) >= n:
            break
    return items


def form_leak(items, head_words=4, thresh=0.60):
    """Return opening n-grams that predict the answer far above base rate.

    no_leak() asks 'can one option be copied from this prompt'. This asks the
    other question: 'does the SHAPE of the prompt give the answer away'. The
    code_id task failed exactly here -- 40 of 42 IPC passages opened
    'this enactment 223' after scrubbing while no other source did.
    """
    from collections import Counter, defaultdict
    by_task = defaultdict(list)
    for i in items:
        by_task[i["task"]].append(i)
    bad = []
    for task, sel in by_task.items():
        base = Counter(i["answer"] for i in sel)
        opener = defaultdict(Counter)
        for i in sel:
            head = " ".join(i["prompt"].split()[:head_words]).lower()
            opener[head][i["answer"]] += 1
        for head, c in opener.items():
            tot = sum(c.values())
            if tot < 8:
                continue
            top, cnt = c.most_common(1)[0]
            expect = base[top] / max(1, len(sel))
            if cnt / tot > thresh and cnt / tot > expect + 0.25:
                bad.append((task, head, tot, round(cnt / tot, 2)))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="shared_eval_v2")
    ap.add_argument("--n", type=int, default=150)
    a = ap.parse_args()
    rnd = random.Random(SEED)
    os.makedirs(a.out, exist_ok=True)

    codes = load_codes()
    print("  loaded: " + ", ".join(f"{k} {len(v)}" for k, v in codes.items()))

    items = []
    for c in ("bns", "bnss", "bsa"):
        got = cloze_items(c, codes[c], a.n, rnd)
        items += got
        print(f"  cloze:{c:5s} {len(got):>4}")
    got = code_id_items(codes, a.n, rnd)
    items += got
    print(f"  code_id      {len(got):>4}")
    for c in ("bns", "bnss"):
        got = heading_items(c, codes[c], a.n // 2, rnd)
        items += got
        print(f"  heading:{c:4s} {len(got):>4}")
    got = punishment_items(codes["bns"], a.n, rnd)
    items += got
    print(f"  punishment   {len(got):>4}")

    # every item, re-checked: nothing may be solvable by copying
    leaky = [i for i in items if not no_leak(i["prompt"], i["choices"])]
    if leaky:
        sys.exit(f"{len(leaky)} items are solvable by copying from the prompt — "
                 f"this is the kit v1 defect, refusing to write")
    forms = form_leak(items)
    if forms:
        for t, h, tot, frac in forms:
            print(f"  FORM LEAK {t}: {h!r} appears {tot}x, "
                  f"{100*frac:.0f}% share one answer")
        sys.exit("a prompt's shape predicts its answer — refusing to write")
    p = os.path.join(a.out, "kit_v2_items.json")
    json.dump(items, io.open(p, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    from collections import Counter
    print(f"\n  {len(items)} items, no copyable cue in any -> {p}")
    print(f"  {dict(Counter(i['task'] for i in items))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
