#!/usr/bin/env python3
"""
export_review_pack2.py — review packs for the NON-MCQ item families.

    python export_review_pack2.py --kind mapping     # IPC -> BNS pairs
    python export_review_pack2.py --kind generation  # completion prompts
    python export_review_pack2.py --kind statute     # eval2 statute_id

The first review pack covered only the multiple-choice kit. Three other
families feed published numbers and none had been read by anyone who knows the
law. Each needs a different question asked of it, so each gets its own pack
rather than being forced into the MCQ format.

MAPPING is the urgent one. `mapping:ipc_bns` is our strongest result -- 67.3%
against 20.7% and 24.7% for the two controls -- and it rests entirely on 563
IPC-to-BNS pairs from one community-uploaded CSV. That same file was found to
have 42 of 462 rows pairing one section's heading with another's text, so its
correspondence column has earned no benefit of the doubt. If those pairs are
wrong, the headline is wrong, and nothing internal would reveal it.

GENERATION prompts carry an `expect` field stating what a correct continuation
contains. It is not auto-scored -- it exists for human judgement -- so an
incorrect expectation quietly misleads whoever reads the blind scoring sheet.

STATUTE_ID comes from the held-out eval2 set, built by a different script from
the kit, and was never checked against anything.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

HEAD = {
    "mapping": """You are checking claimed correspondences between the Indian
Penal Code, 1860 and the Bharatiya Nyaya Sanhita, 2023, which replaced it.

For EACH numbered pair below, reply on one line in exactly this format:

  <number>. <OK or WRONG> | <the correct BNS section if WRONG, else blank>

Mark WRONG if the BNS section given is not the provision that now covers the
IPC section named, or if the IPC section has no BNS successor. Be strict about
sub-section numbering: 318(4) and 318 are different answers, and if only the
bare section is given where a sub-section is required, say so.

---

""",
    "generation": """You are checking prompts used to test a language model's
knowledge of Indian law. Each is a sentence the model must CONTINUE, together
with a note stating what a correct continuation should contain.

For EACH numbered item, reply on one line in exactly this format:

  <number>. <OK or PROBLEM> | <what is wrong, if PROBLEM>

Mark PROBLEM if: the stated expectation is legally wrong or incomplete; the
prompt presupposes something false; the prompt is anachronistic (attributing a
2023 provision to a 1860 Act, or the reverse); or no correct continuation
exists. Judge the EXPECTATION, not the writing style.

---

""",
    "statute": """You are checking multiple-choice questions that ask which Act
a quoted section belongs to.

For EACH question, reply on one line in exactly this format:

  <number>. <A/B/C/D> | <OK or FLAG> | <one short reason if FLAG>

FLAG if more than one option is defensible, none is correct, or the question
cannot be answered from the text given.

---

""",
}


def mapping_pack(a):
    import eval_code_mapping as E
    items = E.mapping_items(2000, a.seed)
    rnd = random.Random(a.seed)
    rnd.shuffle(items)
    sel = items[:a.n]
    lines, key = [HEAD["mapping"]], []
    for n, it in enumerate(sel, 1):
        bns = it["choices"][it["answer"]].strip()
        lines.append(f"{n}. IPC Section {it['section']}  ->  BNS Section {bns}")
        key.append({"n": n, "ipc": it["section"], "claimed_bns": bns})
    return "\n".join(lines) + "\n", key


def generation_pack(a):
    g = json.load(io.open(os.path.join("shared_eval", "generation.json"),
                          encoding="utf-8"))
    pool = [(s, p) for s in ("house", "generic") for p in g[s]
            if p.get("expect")]
    rnd = random.Random(a.seed)
    rnd.shuffle(pool)
    sel = pool[:a.n]
    lines, key = [HEAD["generation"]], []
    for n, (suite, p) in enumerate(sel, 1):
        import re
        # Do NOT strip the control tokens. <|jur:au|> and <|jur:us|> are the
        # POINT of the jurisdiction prompts -- they test whether the model
        # switches legal system on command. Stripping them made two items look
        # like Indian-law questions with foreign-law expectations, and the
        # reviewer correctly called both inconsistent. The pack was wrong, not
        # the items.
        jur = re.findall(r"<\|jur:([a-z]+)\|>", p["prompt"])
        text = re.sub(r"<\|[^|]+\|>", "", p["prompt"]).strip()
        tag = (f"   [JURISDICTION SIGNALLED TO THE MODEL: "
               f"{ {'in':'India','us':'United States','au':'Australia'}.get(jur[0], jur[0]) }]"
               if jur else "")
        lines.append(f"{n}. PROMPT: {' '.join(text.split())}")
        if tag:
            lines.append(tag)
        lines.append(f"   EXPECTED: {p['expect']}")
        lines.append("")
        key.append({"n": n, "suite": suite, "id": p.get("id"),
                    "expect": p["expect"]})
    return "\n".join(lines), key


def statute_pack(a):
    p = os.path.join("data", "base", "eval2", "statute_id.json")
    if not os.path.exists(p):
        sys.exit(f"{p} not found")
    d = json.load(io.open(p, encoding="utf-8"))
    rnd = random.Random(a.seed)
    rnd.shuffle(d)
    sel = d[:a.n]
    lines, key = [HEAD["statute"]], []
    for n, it in enumerate(sel, 1):
        lines.append(f"{n}. {' '.join(it['question'].split())}")
        for k, c in enumerate(it["choices"]):
            lines.append(f"   {'ABCD'[k]}. {' '.join(c.split())}")
        lines.append("")
        key.append({"n": n, "id": it.get("id"),
                    "answer_letter": "ABCD"[it["answer"]],
                    "act": it.get("act")})
    return "\n".join(lines), key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True,
                    choices=["mapping", "generation", "statute"])
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20260906)
    ap.add_argument("--dir", default=os.path.join("docs", "review_pack"))
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    body, key = {"mapping": mapping_pack, "generation": generation_pack,
                 "statute": statute_pack}[a.kind](a)
    txt = os.path.join(a.dir, f"review_{a.kind}.txt")
    kp = os.path.join(a.dir, f"review_{a.kind}_key.json")
    io.open(txt, "w", encoding="utf-8").write(body)
    json.dump({"kind": a.kind, "n": len(key), "seed": a.seed, "key": key},
              io.open(kp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"  {len(key)} items -> {txt} ({os.path.getsize(txt)/1024:.0f} KB)")
    print(f"  key             -> {kp}")
    print(f"\n  paste {os.path.basename(txt)} into Gemini,")
    print(f"  save the reply as {a.dir}\\review_{a.kind}_reply.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
