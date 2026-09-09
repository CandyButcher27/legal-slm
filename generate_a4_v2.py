#!/usr/bin/env python3
"""
generate_a4_v2.py — more grounded surface forms per fact.            [A4b, v2]

    python generate_a4_v2.py --kg data/r2/kg.json --clean data/r2/clean \
                             --out data/r2/a4_v2.jsonl

v1 produced 8,652 items over 1,059 sections -- 8.2 each, about 330K tokens.
That is a good SFT set and far too little to matter in pretraining, and the
gap was in my estimate rather than in the plan: the graph holds roughly eight
distinct facts per section, and reaching 150 would have meant paraphrasing the
same sentence, which teaches a model to recognise a phrasing rather than to
bind an offence to a number.

v2 adds forms that are genuinely DIFFERENT rather than reworded, and keeps the
rule that every sentence renders a triple:

  bare act      the section's own text, tagged as statute. Grounded by
                definition, and the thing the model most needs to have seen.
  brief         heading + chapter + punishment + IPC ancestor in one passage,
                which is the shape a real question arrives in -- v1 emitted
                each of those facts in isolation and never together.
  contrast      "Section N is not the provision dealing with X", where X is
                another section's heading. Grounded, because the graph knows
                which section X belongs to, and it is the specific error the
                model makes: a real section number bound to the wrong offence.
  neighbours    the sections adjacent in the same chapter, which is how the
                codes are actually organised and how a reader navigates them.
  ancestor      the IPC->BNS mapping stated from the BNS side as well.

WHAT IS DELIBERATELY NOT HERE: fact patterns that engage a section, and
near-miss patterns that do not. Both need judgement about what conduct falls
inside an offence, which is exactly the judgement the graph cannot supply and
a generator would have to invent. They belong in the API expansion, where the
output can be checked against the graph before it is kept.
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import random
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_a4 import (ACT, OLD, SHORT, DISCRETION,          # noqa: E402
                         punish_prose, items_for_section, ABSTAIN)


def load_bodies(clean_dir):
    import pyarrow.parquet as pq
    out = {}
    for p in sorted(glob.glob(os.path.join(clean_dir, "*__sections.parquet"))):
        code = os.path.basename(p).split("__")[0]
        d = pq.read_table(p).to_pydict()
        for i, t in zip(d["id"], d["text"]):
            lines = t.split("\n")
            out[f"{code}:{i.split(':')[-1]}"] = "\n".join(lines[3:]).strip()
    return out


def extra_items(key, e, rel, bodies, by_chapter, headings, rnd):
    code, sec = e["code"], e["section"]
    act, sh = ACT[code], SHORT[code]
    head = e["heading"].rstrip(".")
    out = []

    def add(text, kind):
        if text and text.strip():
            out.append({"text": text.strip(), "kind": kind, "source": key})

    # --- the section's own text, which is the ground truth itself ----------
    body = bodies.get(key, "")
    if len(body) > 60:
        add(f"{act}\nSection {sec}. {head}.\n{body}", "bare_act")

    # --- one passage carrying every fact the graph holds -------------------
    p = rel["punished_by"].get(key)
    ipc = rel["replaced_by_rev"].get(key, [])
    parts = [f"Section {sec} of the {act} is headed “{head}”."]
    if e.get("chapter"):
        parts.append(f"It sits in {e['chapter'].title()}.")
    if ipc:
        first = ipc[0][0] if isinstance(ipc[0], (tuple, list)) else ipc[0]
        parts.append(f"It replaces Section {first} of the {OLD[code]}, which "
                     f"stands repealed.")
    if p:
        parts.append(f"The section provides {punish_prose(p)}.")
        parts.append(rnd.choice(DISCRETION))
    if len(parts) >= 3:
        add(" ".join(parts), "brief")

    # --- contrast: a real number bound to the WRONG offence is the error ---
    # the model actually makes, so state the negative explicitly rather than
    # hoping it is inferred from the positive.
    # NEVER CONTRAST TWO OVERLAPPING HEADINGS. "Section 116 deals with
    # grievous hurt, not with hurt" is false: grievous hurt IS hurt, and the
    # denial teaches the model a distinction the law does not draw. Seven of
    # 1,059 pairs were like this -- rare, but the point of generating from a
    # graph is that nothing false gets in, so reject rather than accept a
    # 0.7% error rate.
    def disjoint(x, y):
        a_, b_ = set(x.lower().split()), set(y.lower().split())
        return not (a_ & b_) or len(a_ & b_) / max(1, min(len(a_), len(b_))) < 0.34

    pool = [h for h in headings
            if h[0] != key and h[1] == code and disjoint(head, h[2])]
    if pool and len(pool) > 4:
        other_key, _, other_head = rnd.choice(pool)
        add(f"Section {sec} of the {act} deals with {head.lower()}, not with "
            f"{other_head.lower()}; that is Section "
            f"{other_key.split(':')[-1]}.", "contrast")
        add(f"Q: Does Section {sec} of the {sh} deal with "
            f"{other_head.lower()}?\nA: No. Section {sec} is headed “{head}”. "
            f"{other_head} is Section {other_key.split(':')[-1]}.",
            "qa_contrast")

    # --- neighbours in the chapter, which is how the codes are navigated ---
    fam = by_chapter.get((code, e.get("chapter", "")), [])
    if len(fam) >= 3:
        i = fam.index(key) if key in fam else -1
        if 0 < i < len(fam) - 1:
            a_, b_ = fam[i - 1].split(":")[-1], fam[i + 1].split(":")[-1]
            add(f"In {e['chapter'].title()} of the {act}, Section {sec} "
                f"({head}) falls between Section {a_} and Section {b_}.",
                "neighbours")

    # --- the mapping stated from the BNS side too ---------------------------
    for old_sec in ipc:
        add(f"Q: Which provision of the {OLD[code]} did Section {sec} of the "
            f"{sh} replace?\nA: Section {old_sec}.", "qa_ancestor")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", default=os.path.join("data", "r2", "kg.json"))
    ap.add_argument("--clean", default=os.path.join("data", "r2", "clean"))
    ap.add_argument("--out", default=os.path.join("data", "r2", "a4_v2.jsonl"))
    ap.add_argument("--seed", type=int, default=20260907)
    # Passed straight through to guard_eval_overlap. Hardcoding them meant a
    # dry run checked the REAL kit and overwrote the REAL guard report, so the
    # rehearsal quietly damaged the thing it was rehearsing.
    ap.add_argument("--shared", default="shared_eval",
                    help="eval kit the guard checks this build against")
    ap.add_argument("--guard-report",
                    default=os.path.join("data", "r2", "guard_report.json"))
    a = ap.parse_args()

    kg = json.load(io.open(a.kg, encoding="utf-8"))
    ents = kg["entities"]
    rel = {"punished_by": {}, "cross_references": {}, "replaced_by_rev": {}}
    for r in kg["relations"]:
        p = r["predicate"]
        if p == "punished_by":
            rel["punished_by"][r["subject"]] = r["object"]
        elif p == "cross_references":
            rel["cross_references"].setdefault(r["subject"], []).append(r["object"])
        elif p == "replaced_by":
            # FILE THE MAPPING UNDER THE BASE SECTION. build_legal_kg records
            # the object as it appears in the verified table -- "bns:329(3)",
            # a sub-clause -- but `ents` holds only the 1,059 base sections, so
            # a lookup by entity key found nothing and 138 of 523 mappings
            # (26%) were silently dropped from the training data. Every one of
            # them a sub-clause target, which is why the kit's sub-clause
            # mapping items came out looking "uncontaminated": A4 never taught
            # them. The full target is kept for the text.
            # THE TARGET'S OWN CODE, not a hardcoded "bns:". This read
            # `base = "bns:" + ...` from when IPC->BNS was the only mapping in
            # the graph. Now that A3 merges 482 crpc->bnss and 158 evid->bsa
            # edges, a target of `bnss:35` was being filed under `bns:35`, so
            # BNS s.35 would have been taught that it replaced CrPC s.41 —
            # a real section bound to the wrong Act's ancestor, stated
            # assertively in training text. Nothing downstream would flag it.
            tgt = r["object"]
            code_of = tgt.split(":")[0] if ":" in tgt else "bns"
            num = tgt.split(":")[-1].split("(")[0].split()[0]
            rel["replaced_by_rev"].setdefault(f"{code_of}:{num}", []).append(
                (r["subject"].split(":")[-1], tgt.split(":")[-1]))

    bodies = load_bodies(a.clean)
    by_chapter, headings = {}, []
    for k, e in ents.items():
        by_chapter.setdefault((e["code"], e.get("chapter", "")), []).append(k)
        headings.append((k, e["code"], e["heading"].rstrip(".")))

    # OFFENCE-SHAPED PHRASING NEEDS AN OFFENCE. "What is the punishment for
    # sentence may be (in certain cases of imprisonment) wholly or partly
    # rigorous or simple under the BNS?" is gibberish: the template assumes
    # every heading names an offence, and headings in the preliminary,
    # punishments and general-exceptions chapters do not. Four sections, 16
    # items, 0.12% -- small, but a malformed question teaches a malformed
    # question, and the point of generating from a graph is that the graph
    # knows which chapter a section is in.
    NON_OFFENCE_CH = ("PRELIMINARY", "OF PUNISHMENTS", "GENERAL EXCEPTIONS")
    non_offence = {k for k, e in ents.items()
                   if any(x in e.get("chapter", "").upper()
                          for x in NON_OFFENCE_CH)}
    OFFENCE_KINDS = {"offence_to_section", "qa_offence_to_section",
                     "qa_offence_punishment", "abstain_sentence"}

    rnd = random.Random(a.seed)
    n_kind, total, chars, dropped = {}, 0, 0, 0
    skipped_old = 0
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with io.open(a.out, "w", encoding="utf-8") as fh:
        for key, e in ents.items():
            # A4 GENERATES FOR IN-FORCE CODES ONLY. Stage A0 added IPC, CrPC
            # and the Evidence Act as entities so that both ends of every
            # mapping are grounded and derive_mappings has text to align. They
            # are NOT training material here: every template in this file
            # states its fact in the present tense ("Section N of the X deals
            # with ..."), so running them over repealed provisions would teach
            # repealed law as current law — the exact confusion the 2023 reform
            # created and the one this corpus exists to fix. The old codes
            # still appear throughout A4, on the correct side of the sentence:
            # as the ancestor in the mapping items.
            if e["code"] not in ACT:
                skipped_old += 1
                continue
            rows = items_for_section(key, e, rel, rnd)
            p = rel["punished_by"].get(key)
            if p:
                pr = punish_prose(p)
                for tmpl, kind in ABSTAIN:
                    rows.append({"text": tmpl.format(
                        sh=SHORT[e["code"]], head=e["heading"].rstrip(".").lower(),
                        sec=e["section"], pr=pr), "kind": kind, "source": key})
            rows += extra_items(key, e, rel, bodies, by_chapter, headings, rnd)
            for r in rows:
                if key in non_offence and r["kind"] in OFFENCE_KINDS:
                    dropped += 1
                    continue
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                n_kind[r["kind"]] = n_kind.get(r["kind"], 0) + 1
                chars += len(r["text"])
                total += 1

    # Report against the IN-FORCE sections, which are the only generation
    # sources. Dividing by len(ents) after A0 counted the 1,234 repealed-code
    # entities too and halved the apparent items-per-section.
    live = len(ents) - skipped_old
    print(f"  {total:,} items over {live:,} in-force sections "
          f"({total/max(1, live):.1f} each); {skipped_old:,} repealed-code "
          f"sections skipped as generation sources\n")
    for k, n in sorted(n_kind.items(), key=lambda x: -x[1]):
        print(f"    {k:26s} {n:>7,}")
    print(f"\n  {chars:,} characters ~= {chars//4:,} tokens (rough)")
    print(f"  wrote {a.out}\n")

    # REFUSE TO LEAVE A CONTAMINATED SET UNFLAGGED. A4 v1 was generated from
    # the same 1,059 sections as the MCQ kit, put 473 of its 821 answers into
    # the training data, and that was found only after a fine-tune had been
    # trained and scored on it. The guard runs here so the next build cannot
    # repeat it silently.
    import subprocess
    rc = subprocess.run([sys.executable, "guard_eval_overlap.py",
                         "--train", a.out,
                         "--shared", a.shared,
                         "--report", a.guard_report]).returncode
    if rc:
        print("\n  the file is written but MUST NOT be trained on as-is.")
    return rc


if __name__ == "__main__":
    sys.exit(main())
