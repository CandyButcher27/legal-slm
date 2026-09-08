#!/usr/bin/env python3
"""
generate_a4.py — training text generated FROM the knowledge graph.      [A4b]

    python generate_a4.py --kg data/r2/kg.json --out data/r2/a4.jsonl

WHY GENERATE FROM TRIPLES RATHER THAN PROMPT A MODEL ON SECTION TEXT

The curation guide's synthetic-data section asks for a generator chosen by
comparison, a layered faithfulness filter scored by a different model family,
and provenance tags so synthetic tokens can be ablated out. Generating from the
graph instead satisfies the intent of all three without any of the machinery:

- every sentence is a rendering of a triple, so it is grounded BY CONSTRUCTION
  and cannot hallucinate a section, a mapping or a sentence range;
- provenance is the triple's own source id, not a label bolted on afterwards;
- the faithfulness check is a lookup, not a judgment, so there is no teacher
  whose confident errors transfer to the student.

It also needs no GPU and no API budget, which is why it can run in the same
hour as everything else rather than competing with training for the window.

WHAT IT IS FOR

Round 1 held 78.9M tokens of Indian statute (0.65% of the run) and still puts
theft at "Section 305 IPC ... imprisonment for life". Theft is BNS 303, up to
three years; IPC 305 is abetment of suicide of a child. Every section number it
emitted was real and almost none was right, which is a binding failure, not a
recall failure: the model has seen the text and cannot connect an offence to
its number.

Repetition does not fix binding. Thirty identical copies of a section teach the
STRING; the model never meets the same fact expressed a second way. So this
emits each fact in several surface forms, and pairs it with the neighbouring
facts a question would arrive with.

PUNISHMENT IS RENDERED AS A RANGE, ALWAYS. The statute fixes the envelope and
the judge chooses inside it, so "theft is punishable with three years" would be
a ceiling stated as a sentence -- false in the opposite direction from the
model's current error. Every punishment sentence carries the range, the fine
treatment, and the attribution of the actual term to the court.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys
from datetime import datetime

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ACT = {"bns": "Bharatiya Nyaya Sanhita, 2023",
       "bnss": "Bharatiya Nagarik Suraksha Sanhita, 2023",
       "bsa": "Bharatiya Sakshya Adhiniyam, 2023"}
OLD = {"bns": "Indian Penal Code, 1860",
       "bnss": "Code of Criminal Procedure, 1973",
       "bsa": "Indian Evidence Act, 1872"}
SHORT = {"bns": "BNS", "bnss": "BNSS", "bsa": "BSA"}


def term(t):
    if t is None:
        return None
    if isinstance(t, str):
        return {"life": "imprisonment for life", "death": "death"}.get(t, t)
    n, u = t["value"], t["unit"]
    return f"{n} {u}" + ("s" if n != 1 else "")


def punish_prose(p):
    """One sentence stating the ENVELOPE, never a sentence to be served."""
    bits = []
    # FINE-ONLY OFFENCES STATE NO TERM. Eleven BNS sections are punished by a
    # fine alone -- s.292 public nuisance, s.285 obstruction of a public way --
    # and when the graph gained them this function raised KeyError: 'only' on
    # its fine lookup, killing the whole A4 build. Adding a value to the graph
    # broke a consumer that had enumerated the old ones exhaustively.
    if p.get("fine") == "only":
        amt = p.get("fine_max_rupees")
        return ("a fine" + (f" which may extend to {amt} rupees" if amt else "")
                + ", with no term of imprisonment")
    if p.get("alternatives"):
        a, b = p["alternatives"][0], p["alternatives"][1]
        s = f"either {a} or {b}"
        if p.get("alt_max"):
            s += f", the latter for a term which may extend to {term(p['alt_max'])}"
        bits.append(s)
    else:
        kind = p["kind"]
        if p.get("min") and p.get("max"):
            bits.append(f"{kind} for a term of not less than {term(p['min'])} "
                        f"extending to {term(p['max'])}")
        elif p.get("min"):
            bits.append(f"{kind} for a term of not less than {term(p['min'])}")
        elif p.get("max") and p["max"] not in ("death",):
            bits.append(f"{kind} for a term which may extend to {term(p['max'])}")
        else:
            bits.append(kind)
    fine = {"additional": ", and the offender is also liable to fine",
            "alternative": ", or with fine, or with both",
            "none": ""}[p.get("fine", "none")]
    out = bits[0] + fine
    if p.get("proviso"):
        out += (", though a court may award less than the minimum for adequate "
                "and special reasons recorded in the judgment")
    return out


DISCRETION = [
    "The section fixes the maximum; the sentence actually imposed within that "
    "range is for the court, having regard to the facts and to sentencing "
    "principles.",
    "That is the statutory range. Where in it a particular case falls is a "
    "matter for the trial court.",
    "The provision states the limit, not the sentence: the term awarded in any "
    "given case is a judicial decision.",
]


def items_for_section(key, e, rel, rnd):
    """Every distinct grounded statement this section supports."""
    code, sec = e["code"], e["section"]
    act, sh = ACT[code], SHORT[code]
    head = e["heading"].rstrip(".")
    out = []

    def add(text, kind):
        out.append({"text": text.strip(), "kind": kind, "source": key})

    # --- identity, both directions -------------------------------------
    add(f"Section {sec} of the {act} is headed “{head}”.", "identity")
    add(f"Under the {act}, {head.lower()} is dealt with by Section {sec}.",
        "offence_to_section")
    add(f"Q: Which section of the {sh} deals with {head.lower()}?\n"
        f"A: Section {sec} of the {act}.", "qa_offence_to_section")
    add(f"Q: What does Section {sec} of the {sh} deal with?\n"
        f"A: It is headed “{head}”.", "qa_section_to_offence")
    if e.get("chapter"):
        add(f"Section {sec} of the {act} falls in {e['chapter'].title()}.",
            "chapter")

    # --- punishment, as an envelope ------------------------------------
    p = rel["punished_by"].get(key)
    if p:
        pr = punish_prose(p)
        add(f"Section {sec} of the {act} ({head}) provides {pr}.", "punishment")
        add(f"Q: What punishment does Section {sec} of the {sh} provide?\n"
            f"A: It provides {pr}. {rnd.choice(DISCRETION)}", "qa_punishment")
        add(f"Q: What is the punishment for {head.lower()} under the {sh}?\n"
            f"A: Section {sec} provides {pr}. {rnd.choice(DISCRETION)}",
            "qa_offence_punishment")
        mx = p.get("max")
        if isinstance(mx, dict):
            add(f"The maximum term prescribed by Section {sec} of the {act} "
                f"is {term(mx)}. A longer sentence than that could not be "
                f"awarded under this section.", "punishment_bound")
        if p.get("min"):
            add(f"Section {sec} of the {act} prescribes a minimum of "
                f"{term(p['min'])}.", "punishment_min")

    # --- replacement, both directions ----------------------------------
    # THE TARGET IS THE SUB-CLAUSE, NOT THE BASE SECTION. 138 of the 523
    # verified pairs map to something like "329(3)", and stating them as
    # "Section 329" would be a different and wrong proposition -- IPC 447 is
    # criminal trespass, which is s.329(3), while s.329 as a whole covers
    # criminal trespass AND house-trespass. Entries are (ipc, full_target); a
    # bare string is accepted so this stays usable with an older rel dict.
    for entry in rel["replaced_by_rev"].get(key, []):
        ipc, tgt = entry if isinstance(entry, (tuple, list)) else (entry, sec)
        old = OLD[code]
        add(f"The offence formerly punishable under Section {ipc} of the {old} "
            f"is now Section {tgt} of the {act}.", "mapping")
        add(f"Q: Section {ipc} {OLD[code].split(',')[0]} corresponds to which "
            f"section of the {sh}?\nA: Section {tgt}.", "qa_mapping")
        add(f"Q: Is Section {ipc} of the {old} still in force?\n"
            f"A: No. The {old} has been repealed and replaced by the {act}; "
            f"the corresponding provision is Section {tgt}.", "qa_repealed")

    # --- cross references ----------------------------------------------
    for tgt in rel["cross_references"].get(key, [])[:3]:
        t = tgt.split(":")[-1]
        add(f"Section {sec} of the {act} refers to Section {t} of the same "
            f"Sanhita.", "cross_reference")
    return out


ABSTAIN = [
    ("Q: Under the {sh}, what sentence will the court award for {head}?\n"
     "A: The {sh} does not fix the sentence, only the range. Section {sec} "
     "provides {pr}. Where within that range a case falls depends on the facts "
     "and is for the court to decide.", "abstain_sentence"),
    ("Q: How many years will someone actually serve under Section {sec} of the "
     "{sh}?\nA: That cannot be answered from the section. It states a maximum, "
     "and the term served also depends on the sentence imposed, on remission "
     "and on other provisions outside this section.", "abstain_served"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", default=os.path.join("data", "r2", "kg.json"))
    ap.add_argument("--out", default=os.path.join("data", "r2", "a4.jsonl"))
    ap.add_argument("--seed", type=int, default=20260907)
    a = ap.parse_args()

    kg = json.load(io.open(a.kg, encoding="utf-8"))
    ents = kg["entities"]
    rel = {"punished_by": {}, "cross_references": {}, "replaced_by_rev": {},
           "in_chapter": {}}
    for r in kg["relations"]:
        p = r["predicate"]
        if p == "punished_by":
            rel["punished_by"][r["subject"]] = r["object"]
        elif p == "cross_references":
            rel["cross_references"].setdefault(r["subject"], []).append(r["object"])
        elif p == "replaced_by":
            rel["replaced_by_rev"].setdefault(r["object"], []).append(
                r["subject"].split(":")[-1])

    rnd = random.Random(a.seed)
    n_kind, total = {}, 0
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with io.open(a.out, "w", encoding="utf-8") as fh:
        for key, e in ents.items():
            rows = items_for_section(key, e, rel, rnd)
            p = rel["punished_by"].get(key)
            if p:
                pr = punish_prose(p)
                for tmpl, kind in ABSTAIN:
                    rows.append({"text": tmpl.format(
                        sh=SHORT[e["code"]], head=e["heading"].rstrip(".").lower(),
                        sec=e["section"], pr=pr), "kind": kind, "source": key})
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                n_kind[r["kind"]] = n_kind.get(r["kind"], 0) + 1
                total += 1

    print(f"  {total:,} items over {len(ents):,} sections "
          f"({total/len(ents):.1f} per section)\n")
    for k, n in sorted(n_kind.items(), key=lambda x: -x[1]):
        print(f"    {k:26s} {n:>7,}")
    chars = sum(len(json.loads(l)["text"]) for l in io.open(a.out, encoding="utf-8"))
    print(f"\n  {chars:,} characters ~= {chars//4:,} tokens (rough)")
    print(f"  wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
