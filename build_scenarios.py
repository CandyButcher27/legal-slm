#!/usr/bin/env python3
"""
build_scenarios.py — expand the hand-written fact patterns to 80.  [eval]

    python build_scenarios.py --out data/r2/scenarios_v2.json

WHY MORE

At 22 scenarios one item is 4.5 points, and sampling noise alone was measured
at 13.6% to 31.8% across three seeds on the same model and settings. Every
correct-section figure this project has quoted sits inside that range, so the
metric could not support the comparisons made of it. 80 scenarios takes the
95% interval on a 10% rate from +/-8.9pp to about +/-4.7pp, which is the
difference between being able to compare two checkpoints and not.

WHAT IS HAND-WRITTEN AND WHAT IS LOOKED UP

Only the FACTS and the IPC section are written here. The BNS section comes from
the 523 verified pairs, and the punishment keywords are derived from the
knowledge graph's punished_by envelope. So an error in this file can only be a
fact pattern that does not engage the offence it claims -- it cannot introduce
a wrong section number or a wrong sentence, because neither is typed by hand.

Any IPC section absent from the verified table is DROPPED with a warning rather
than guessed at, and any offence whose punishment the graph did not extract is
dropped too: a scenario whose expected punishment nobody verified would score
the model against an assumption.

THE FACT PATTERNS STILL NEED LEGAL REVIEW. Whether given conduct engages a
particular offence is exactly the judgement the graph cannot supply, and it is
the one thing here no automated check covers. They are written to be
unambiguous instances of their offence rather than borderline cases, which
keeps the review cheap, but review is not optional.
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# (facts, IPC section). Everything else is looked up.
NEW = [
    # --- offences affecting the human body ---------------------------------
    ("A drove his lorry at speed through a red light and knocked down a "
     "pedestrian, who died at the hospital. A had not intended to hurt "
     "anyone.", "304A"),
    ("A slashed B across the arm with a knife during an argument, causing a "
     "deep wound.", "324"),
    ("A beat B with an iron rod, fracturing his skull. B was in hospital for "
     "three weeks.", "325"),
    ("A stood in a doorway and refused to let B pass, blocking his way for "
     "several minutes.", "341"),
    ("A took a fourteen-year-old boy away from his father's house without the "
     "father's consent.", "363"),
    ("A mixed a sedative into B's drink so that B would fall asleep.", "328"),
    ("A repeatedly told B that he should end his life, and B took his own life "
     "the next day.", "306"),
    # --- offences against woman and child -----------------------------------
    ("A grabbed B, a woman, by the arm and pulled at her clothing in a "
     "crowded bus.", "354"),
    ("A made unwelcome sexual remarks to a woman colleague and showed her "
     "pornographic images.", "354A"),
    ("A followed a woman home on four occasions and messaged her repeatedly "
     "after she asked him to stop.", "354D"),
    ("A had sexual intercourse with B without her consent.", "376"),
    ("A recruited a girl of sixteen with false promises of employment and "
     "handed her to a third party for money.", "370"),
    ("B died of burns within five years of marriage, and there was evidence "
     "of dowry demands by her husband shortly before.", "304B"),
    # --- offences against property ------------------------------------------
    ("A entered B's house while the family slept and took jewellery from a "
     "cupboard.", "380"),
    ("A snatched a bag from B in the street, pushing B to the ground to get "
     "it.", "392"),
    ("Five men armed with sticks broke into a shop at night and carried away "
     "the till.", "395"),
    ("A was handed money by B to deposit in a bank and instead spent it on "
     "himself.", "403"),
    ("A, employed as a cashier, took cash from the till over several months "
     "and altered the register.", "406"),
    ("A smashed the windows of B's parked car with a hammer.", "426"),
    ("A walked into B's fenced garden without permission and refused to "
     "leave.", "447"),
    ("A broke the lock on B's storeroom and entered it at midnight.", "454"),
    # --- documents and false evidence ---------------------------------------
    ("A made a false entry in the company's account books to conceal money he "
     "had taken.", "477A"),
    ("A presented a forged degree certificate to an employer as genuine.",
     "471"),
    ("A made a document purporting to be signed by B, who had signed "
     "nothing.", "463"),
    ("A stated on oath in a civil suit something he knew to be untrue.",
     "191"),
    ("A washed the blood from the floor and buried the weapon to prevent the "
     "police finding them.", "201"),
    ("A told the police that B had robbed him, knowing that B had done "
     "nothing.", "211"),
    # --- public tranquillity and lawful authority ----------------------------
    ("A group of eight men armed with lathis gathered to force a shopkeeper "
     "to close, and began breaking his shutters.", "147"),
    ("A pushed a police constable who was trying to record a statement, "
     "preventing him from doing his duty.", "186"),
    ("A was served with an order not to enter a disputed field and entered it "
     "the same evening.", "188"),
    ("A gave the police a false name and address when questioned.", "182"),
    ("A left the district after being summoned as a witness, to avoid giving "
     "evidence.", "172"),
    # --- coin, currency, public health --------------------------------------
    ("A printed notes resembling currency and passed one at a shop.", "489A"),
    ("A kept a bundle of counterfeit notes in his house knowing they were "
     "forged.", "489C"),
    ("A sold milk he had diluted with contaminated water as pure milk.",
     "272"),
    ("A knew he had an infectious disease and travelled by crowded train "
     "without precautions.", "269"),
    ("A dumped industrial waste in a public canal used by the village for "
     "water.", "268"),
    # --- state and elections -------------------------------------------------
    ("A paid voters cash to vote for a particular candidate.", "171E"),
    ("A threatened voters with harm if they voted for a rival candidate.",
     "171F"),
    # --- offences against the state (chapter VII) -----------------------------
    ("A took up arms with an organised group and attacked a government "
     "armoury, intending to overthrow the lawful government.", "121"),
    ("A stockpiled rifles and ammunition in a farmhouse, intending to use "
     "them to wage war against the Government of India.", "122"),
    ("A learned of a plan to wage war against the Government and concealed it, "
     "intending to help the plan succeed.", "123"),
    # --- army, navy and air force (chapter VIII) ------------------------------
    ("A urged soldiers of the regiment to disobey their commanding officer "
     "and take control of the barracks.", "131"),
    ("A encouraged a soldier to strike his superior officer, and the soldier "
     "did so.", "133"),
    # --- offences by public servants (chapter XII) ----------------------------
    ("A, a revenue officer, deliberately ignored a statutory direction so "
     "that a particular landowner would suffer loss.", "166"),
    ("A, a public servant, drew up an official record he knew to be incorrect, "
     "intending to cause injury to B.", "167"),
    ("A, a serving district official forbidden to trade, ran a private "
     "contracting business in the same district.", "168"),
    # --- offences relating to religion (chapter XVI) --------------------------
    ("A broke idols in a temple, intending to insult the religion of those "
     "who worship there.", "295"),
    ("A published a pamphlet deliberately designed to outrage the religious "
     "feelings of a community.", "295A"),
    ("A entered a prayer gathering and shouted abuse until the assembly broke "
     "up.", "296"),
    ("A dug up graves in a burial ground to insult the families of the dead.",
     "297"),
    # --- contempts of lawful authority (chapter XIII) -------------------------
    # BNS 226 is NARROWER than IPC 309: simple attempted suicide is no longer
    # an offence, and only an attempt made to compel or restrain a public
    # servant is. The facts have to engage that, not the repealed offence.
    ("A began a hunger strike outside a government office, refusing all food, "
     "to force the officer to withdraw an order.", "309"),
    # --- criminal intimidation and annoyance (chapter XIX) --------------------
    ("A, bound by contract to supply food to a helpless dependant in his care, "
     "stopped doing so.", "491"),
]

WORD = {1: "one", 2: "two", 3: "three", 5: "five", 6: "six", 7: "seven",
        10: "ten", 14: "fourteen", 20: "twenty"}


def keywords(p):
    """Punishment keywords from the envelope, never typed by hand."""
    out = []
    if p.get("alternatives"):
        for x in p["alternatives"]:
            out.append("death" if "death" in x else "life")
    mx = p.get("max")
    if mx == "life" or p.get("kind") == "imprisonment for life":
        out.append("life")
    if mx == "death":
        out.append("death")
    # MONTHS COUNT TOO. A first pass handled only years and silently dropped
    # six scenarios -- mischief, criminal trespass, obstructing a public
    # servant -- whose maxima are three or six months. Those are exactly the
    # everyday offences worth testing, and losing them would have skewed the
    # set further toward the grave ones it is already heavy with.
    for field in ("max", "min"):
        v = p.get(field)
        if not isinstance(v, dict):
            continue
        unit = v["unit"]
        n = v["value"]
        out.append(f"{WORD.get(n, str(n))} {unit}" + ("s" if n != 1 else ""))
        out.append(f"{n} {unit}" + ("s" if n != 1 else ""))
    return sorted(set(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", default=os.path.join("data", "r2", "kg.json"))
    ap.add_argument("--map", default=os.path.join("data", "r2", "ipc_bns.json"))
    ap.add_argument("--out", default=os.path.join("data", "r2",
                                                  "scenarios_v2.json"))
    a = ap.parse_args()

    from scenario_eval import SCENARIOS as OLD
    kg = json.load(io.open(a.kg, encoding="utf-8"))
    E = kg["entities"]
    P = {r["subject"]: r["object"] for r in kg["relations"]
         if r["predicate"] == "punished_by"}
    M = json.load(io.open(a.map, encoding="utf-8"))

    out, dropped = [list(x) for x in OLD], []
    seen = {x[1] for x in OLD}
    for facts, ipc in NEW:
        if ipc in seen:
            dropped.append((ipc, "already covered")); continue
        bns = M.get(ipc)
        if not bns:
            dropped.append((ipc, "not in the 523 verified pairs")); continue
        key = "bns:" + bns.split("(")[0].split()[0]
        p = P.get(key)
        if not p:
            dropped.append((ipc, f"{key} has no extracted punishment")); continue
        kw = keywords(p)
        if not kw:
            dropped.append((ipc, f"{key} envelope yields no keyword")); continue
        out.append([facts, ipc, bns, kw])
        seen.add(ipc)

    print(f"  {len(OLD)} existing + {len(out)-len(OLD)} new = {len(out)} "
          f"scenarios")
    if dropped:
        print(f"\n  dropped {len(dropped)} rather than guess:")
        for ipc, why in dropped:
            print(f"    IPC {ipc:<6} {why}")
    ch = collections.Counter(
        E.get("bns:" + b.split("(")[0].split()[0], {}).get("chapter", "?")[:42]
        for _, _, b, _ in out)
    print(f"\n  chapters covered: {len(ch)} of 21")
    for c, n in ch.most_common(6):
        print(f"    {n:>3}  {c}")
    import math
    se = math.sqrt(0.10 * 0.90 / (2 * len(out)))
    print(f"\n  95% CI on a 10% rate: +/-{196*se:.1f}pp "
          f"(was +/-{196*math.sqrt(0.10*0.90/(2*len(OLD))):.1f}pp at {len(OLD)})")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, io.open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"  wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
