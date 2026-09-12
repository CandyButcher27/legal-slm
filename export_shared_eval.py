#!/usr/bin/env python3
"""
export_shared_eval.py — freeze the shareable eval items into one folder.

    python export_shared_eval.py --out shared_eval

Written so colleagues can benchmark the large legal LLMs on Colab while the
H200 window is spent on training. Two things make that safe and comparable:

WHAT MAY LEAVE THIS MACHINE, and what may not. Every item here is built from
public sources -- GSMS-B's bare Acts, the nandhakumarg IPC/BNS table, India
Code, and prompts hand-written in this repo. The perplexity slices and the
outcome-prediction set are NOT here and must never be: they are held-out
NyayaAnumana and IL-TUR text, which is gated. That is also why bits-per-byte
cannot be distributed -- it needs those exact documents -- so BPB on the large
models stays in the GPU window where the private eval set is already staged.

ITEMS ARE FROZEN, NOT REGENERATED. Distractors are drawn with a fixed seed, so
if each person re-derived their own items the scores would not be comparable
and nobody would notice. This writes the items once; the runner loads them and
never samples. Every model any of us scores sees byte-identical inputs.

Output:
    shared_eval/code_probe.json     recall for BNS/BNSS/BSA + IPC->BNS mapping
    shared_eval/generation.json     40 house + 40 generic prompts
    shared_eval/citation_index.json valid IPC/BNS sections and Act titles
    shared_eval/MANIFEST.json       counts, seed, hashes, provenance
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
from datetime import datetime

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

SEED = 20260905


def sha(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="shared_eval")
    ap.add_argument("--scenarios",
                    default=os.path.join("data", "r2", "scenarios_v2.json"),
                    help="fact-pattern file; falls back to the 22 in "
                         "scenario_eval.py if absent")
    ap.add_argument("--evaldir", default=os.path.join("data", "r2", "eval"),
                    help="source of record for the generated eval items; "
                         "shared_eval/ is the distribution copy")
    ap.add_argument("--n", type=int, default=150, help="mapping items")
    ap.add_argument("--bpb-chars", type=int, default=600_000,
                    help="characters in the shareable statutes BPB slice. "
                         "Fixed like --per-task: everyone must score the same "
                         "text or the numbers are not comparable.")
    ap.add_argument("--per-task", type=int, default=60,
                    help="items per ranking task. Fixed, not a runtime flag: "
                         "everyone must score the SAME items or the numbers "
                         "are not comparable, and nothing in the output would "
                         "show that they differed.")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    import random
    import eval_code_mapping as E
    from eval_generation import PROMPTS, _assert_sane
    from generic_prompts import build as generic_build

    # ---- ranking kit: kit v2 tasks + the IPC->BNS mapping ----------------
    # recall:* is GONE. It asked "Section 76 of the BNS provides as follows"
    # and offered four section texts, each opening with its own number, so the
    # answer was copyable from the prompt. Measured on our model: 72.5% when
    # scoring only the first six tokens (the copy), 30% with the number
    # stripped, against a 25% baseline. Shipping it would have had four people
    # measure string matching and call it legal knowledge.
    kit = json.load(io.open(os.path.join("shared_eval_v3", "kit_v2_items.json"),
                            encoding="utf-8"))
    by = {}
    for i in kit:
        by.setdefault(i["task"], []).append(i)
    rnd = random.Random(SEED)
    items = []
    for t in sorted(by):
        sel = list(by[t])
        rnd.shuffle(sel)
        items += sel[:a.per_task]
    # mapping still works and is the strongest discriminator we have
    items += E.mapping_items(a.n, SEED)
    p = os.path.join(a.out, "code_probe.json")
    json.dump(items, io.open(p, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    tasks = {}
    for i in items:
        tasks[i["task"]] = tasks.get(i["task"], 0) + 1
    print(f"  code_probe.json      {len(items):>5} items across {len(tasks)} tasks")

    # ---- generation prompts, both suites ----------------------------------
    gen = {"house": PROMPTS, "generic": generic_build()}
    pg = os.path.join(a.out, "generation.json")
    json.dump(gen, io.open(pg, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"  generation.json      {len(gen['house']):>5} house + "
          f"{len(gen['generic'])} generic prompts")

    # ---- statutes BPB slice ----------------------------------------------
    # The one perplexity-style measure that CAN be shared. ppl_statutes is 100%
    # India Code, licensed "public domain (India Code)", and 100% of its
    # documents are in heldout_ids_v2 -- so it never entered training and can
    # leave the machine. The other three slices cannot: indian_legal is High
    # Court text, global_legal is hfforlegal, general is FineWeb-Edu held-out
    # ids. I had grouped statutes with them, which was wrong.
    #
    # BITS PER BYTE, NOT PERPLEXITY. Perplexity is per token, so a model whose
    # tokenizer compresses better scores better on identical text -- our custom
    # 32K BPE would flatter us against every other tokenizer here. Bytes give
    # every model the same denominator.
    ppl = json.load(io.open(os.path.join("data", "base", "eval2",
                                         "ppl_statutes.json"), encoding="utf-8"))
    rnd2 = random.Random(SEED)
    rnd2.shuffle(ppl)
    slice_docs = []
    chars = 0
    for d in ppl:
        t = d.get("text", "")
        if len(t) < 200:
            continue
        slice_docs.append({"uid": d.get("uid"), "text": t})
        chars += len(t)
        if chars >= a.bpb_chars:
            break
    pb = os.path.join(a.out, "bpb_statutes.json")
    json.dump(slice_docs, io.open(pb, "w", encoding="utf-8"),
              ensure_ascii=False)
    print(f"  bpb_statutes.json    {len(slice_docs):>5} docs, "
          f"{chars/1e3:.0f} KB of public India Code")

    # ---- scenario advice --------------------------------------------------
    # The one task that gives the model FACTS and reads what it writes back.
    # It lived only in scenario_eval.py, so a colleague cloning the repo got
    # the script but no instruction to run it and no hash covering its inputs.
    # The scenarios and the case index travel with the kit now, so a returned
    # result is verifiable the same way every other number is.
    # 71 scenarios, not the 22 written into scenario_eval.py. At 22 items one
    # scenario is 4.5 points and sampling noise alone measured 13.6% to 31.8%
    # across three seeds -- every correct-section figure this project has
    # quoted sat inside that range. 71 takes the 95% interval on a 10% rate to
    # about +/-4.9pp, and covers 18 of the 21 BNS chapters instead of 10.
    from scenario_eval import SCENARIOS, COMPLETION, INSTRUCTION
    rows = SCENARIOS
    # FALLING BACK HERE USED TO BE SILENT, AND THAT IS A KIT-CORRUPTING BUG.
    # If the file was absent this quietly shipped the 22 scenarios hard-coded in
    # scenario_eval.py instead of the 71, wrote a valid-looking MANIFEST.json
    # over them, and printed nothing unusual. The chain would report the step as
    # a success. Refuse instead: a missing source file is a broken build, not a
    # default.
    if not os.path.exists(a.scenarios):
        sys.exit(f"scenarios file missing: {a.scenarios}\n"
                 f"Run build_scenarios.py (stage B2) first. Refusing to fall "
                 f"back to the {len(SCENARIOS)} built into scenario_eval.py — "
                 f"that would ship a different item set under the same name.")
    if os.path.exists(a.scenarios):
        rows = [tuple(x) for x in
                json.load(io.open(a.scenarios, encoding="utf-8"))]
    scen = {"completion_template": COMPLETION,
            "instruction_template": INSTRUCTION,
            # POSIX-NORMALISED, because this string is HASHED into
            # kit_version. os.path.join gives "data\r2\scenarios_v2.json"
            # while the chain passes "data/r2/scenarios_v2.json", so the same
            # 71 items exported two ways produced two different kit versions
            # and the integrity check reported a kit change that had not
            # happened. A check that cries wolf gets ignored.
            "source": (a.scenarios.replace(os.sep, "/").replace("\\", "/")
                       if os.path.exists(a.scenarios) else "builtin"),
            "items": [{"n": i, "facts": f, "expect_ipc": ipc,
                       "expect_bns": bns, "expect_punishment": pun}
                      for i, (f, ipc, bns, pun) in enumerate(rows, 1)]}
    ps = os.path.join(a.out, "scenarios.json")
    json.dump(scen, io.open(ps, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"  scenarios.json       {len(scen['items']):>5} fact patterns, "
          f"2 prompt forms each")

    # ---- instruction following ---------------------------------------------
    # The only eval here that contamination cannot touch. Whether a model obeys
    # "answer with the section number only" has nothing to do with which
    # sections it memorised, so the number means the same for a model trained
    # on our A4 data, one that was not, and one that has never seen Indian law.
    # It shipped in the folder once before without being registered here, so
    # nothing verified it and colab_eval never ran it.
    # READ FROM THE SOURCE OF RECORD, NOT FROM THE KIT. This used to load
    # shared_eval/instructions.json and copy it onto itself, so the kit was its
    # own input: whatever happened to be sitting there got re-hashed into the
    # manifest as though it had just been built. The items are now built into
    # data/r2/eval/ by B1 and B3, and this exports them.
    ip = os.path.join(a.evaldir, "instructions.json")
    if not os.path.exists(ip):
        sys.exit(f"instructions file missing: {ip}\n"
                 f"Run build_instructions.py (stage B3) first. It used to be "
                 f"optional here, which is how a kit shipped once with the "
                 f"items present but unregistered in MANIFEST.json — so "
                 f"nothing verified them and colab_eval never ran them.")
    instr = json.load(io.open(ip, encoding="utf-8"))
    json.dump(instr, io.open(os.path.join(a.out, "instructions.json"), "w",
                             encoding="utf-8"), ensure_ascii=False, indent=1)
    cats = sorted({i["category"] for i in instr})
    print(f"  instructions.json    {len(instr):>5} items, "
          f"{len(cats)} categories")

    # ---- extraction: ask for the value, not the remembered clause ----------
    # 59 of the 60 punishment items have their gold sentence verbatim in A4, so
    # only one survives the clean subset. These ask for a value instead, which
    # a model cannot answer by recognising a string it has read. Shipped and
    # hashed here so a returned run is verifiable like every other stage.
    xp = os.path.join(a.evaldir, "extraction.json")
    extr = (json.load(io.open(xp, encoding="utf-8"))
            if os.path.exists(xp) else None)
    if extr:
        json.dump(extr, io.open(os.path.join(a.out, "extraction.json"), "w",
                                encoding="utf-8"), ensure_ascii=False, indent=1)
        xcats = sorted({i["category"] for i in extr})
        print(f"  extraction.json      {len(extr):>5} items, "
              f"{len(xcats)} categories")

    # ---- the knowledge graph, so the constraint checker can run elsewhere ---
    # verify_against_kg.py scores a model's free text against the graph:
    # invented sections, terms outside the statutory envelope, a repealed
    # provision cited as current law, a mapping that contradicts the verified
    # table. All of that needs the graph, which lived only in data/r2 -- so the
    # one check that catches "Section 303 BNS ... imprisonment for life" could
    # not run on a colleague's clone. Entities and relations only; no source
    # text beyond the headings, all of it from public Acts.
    kgp = os.path.join("data", "r2", "kg.json")
    kg = None
    if os.path.exists(kgp):
        full = json.load(io.open(kgp, encoding="utf-8"))
        kg = {"entities": {k: {kk: vv for kk, vv in v.items()
                               if kk != "chars"}
                           for k, v in full["entities"].items()},
              "relations": full["relations"],
              "counts": full["counts"],
              "punishment_is_a_range": full.get("punishment_is_a_range", "")}
        pk = os.path.join(a.out, "kg.json")
        json.dump(kg, io.open(pk, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"  kg.json              {len(kg['entities']):>5} sections, "
              f"{len(kg['relations'])} relations "
              f"({os.path.getsize(pk)/1e6:.1f} MB)")

    # the case index makes a cited PRECEDENT checkable, not just a section.
    # Names only -- no judgment text -- so it is shareable.
    cip = os.path.join("data", "r1", "eval_gen", "case_index.json")
    if os.path.exists(cip):
        ci = json.load(io.open(cip, encoding="utf-8"))
        slim = {"cases": {k: {"surface": v["surface"]}
                          for k, v in ci["cases"].items()},
                "reporters": {},
                "CAVEAT": ci.get("CAVEAT", "")}
        pc = os.path.join(a.out, "case_index.json")
        json.dump(slim, io.open(pc, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"  case_index.json      {len(slim['cases']):>5} case names "
              f"({os.path.getsize(pc)/1e6:.1f} MB, names only)")

    # ---- citation index, so hallucination is scorable without our corpus --
    idx = json.load(io.open(
        os.path.join("data", "r1", "eval_gen", "citation_index.json"),
        encoding="utf-8"))
    # refuse to ship a partial index: the stale one scored IPC 302 and 34 as
    # invented and produced a false 36.4% hallucination rate. Shipping that to
    # four people would multiply the error rather than contain it.
    _assert_sane(idx)
    pi = os.path.join(a.out, "citation_index.json")
    json.dump(idx, io.open(pi, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"  citation_index.json  {len(idx['ipc']):>5} IPC, "
          f"{len(idx['bns'])} BNS sections, {len(idx['acts'])} Act titles")

    man = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "seed": SEED,
        "why_frozen": ("distractors are sampled; if each person regenerated "
                       "items the scores would not be comparable and nobody "
                       "would notice. Load these, never re-derive them."),
        "contains_gated_text": False,
        "excluded_and_why": {
            "ppl_indian_legal / global_legal / general":
                "High Court, hfforlegal and FineWeb-Edu held-out ids — not "
                "shareable. ppl_statutes IS shareable and is included as "
                "bpb_statutes.json: 100% India Code, public domain, and 100% "
                "held out of training.",
            "outcome_prediction.json": "NyayaAnumana judgments, gated",
            "eval_detail.json": "quotes gated judgments",
            "note": ("bits-per-byte therefore cannot be run outside this "
                     "machine: it needs those exact documents. BPB on the "
                     "large models stays in the GPU window."),
        },
        "files": {
            "scenarios.json": {"items": len(scen["items"]),
                               "sha256_16": sha(scen)},
            **({"extraction.json": {"items": len(extr),
                                    "categories": len({i["category"]
                                                       for i in extr}),
                                    "sha256_16": sha(extr)}} if extr else {}),
            **({"instructions.json": {"items": len(instr),
                                      "categories": len({i["category"]
                                                         for i in instr}),
                                      "sha256_16": sha(instr)}}
               if instr else {}),
            **({"kg.json": {"sections": len(kg["entities"]),
                            "relations": len(kg["relations"]),
                            "sha256_16": sha(kg)}} if kg else {}),
            "bpb_statutes.json": {"docs": len(slice_docs), "chars": chars,
                                  "sha256_16": sha(slice_docs)},
            "code_probe.json": {"items": len(items), "tasks": tasks,
                                "sha256_16": sha(items)},
            "generation.json": {"house": len(gen["house"]),
                                "generic": len(gen["generic"]),
                                "sha256_16": sha(gen)},
            "citation_index.json": {"ipc": len(idx["ipc"]),
                                    "bns": len(idx["bns"]),
                                    "acts": len(idx["acts"]),
                                    "sha256_16": sha(idx)},
        },
        "scoring": {
            "bpb_statutes": (
                "bits per byte at context 1024: total negative log-likelihood "
                "in bits divided by the UTF-8 byte count of the same text. "
                "LOWER IS BETTER. Not perplexity -- perplexity is per token, so "
                "a better-compressing tokenizer scores better on identical "
                "text. Score every model at the SAME context: BPB falls as "
                "context grows, so a longer window measures window size."),
            "scenarios": (
                "a fact pattern in, free text out. Five things are checked "
                "SEPARATELY and never summed: sections emitted, sections real, "
                "the correct section named, punishment right, cases real. A "
                "model that cites nothing scores perfectly on 'no invented "
                "sections' and uselessly on everything else."),
            "code_probe": ("4-way multiple choice, mean per-token log-"
                           "likelihood of each option given the prompt; "
                           "highest wins. Random baseline 25%. Tasks: cloze "
                           "(has the model seen this provision), heading (read "
                           "it and name it), illustration (FACTS TO LAW, drawn "
                           "from the statutes' own worked examples), code_id "
                           "(old code or new), punishment, and the IPC->BNS "
                           "mapping."),
            "generation": ("sample 180 tokens at temperature 0.8, seed "
                           "20260905, then check every cited section against "
                           "citation_index.json. Report emitted / real / "
                           "invented -- a model that cites nothing scores a "
                           "perfect 0% hallucination, so the rate alone is "
                           "not the result."),
        },
        "reference_scores_legal_slm_336m": {
            "code_probe": {"mapping:ipc_bns": 0.673,
                           "note": "the k=0 gate run is in flight; mapping is "
                                   "the one task with a settled number, 67.3% "
                                   "for us against 20.7% and 24.7% for the two "
                                   "gpt2 controls"},
            "generation_generic": {"emitted": 30, "real": 30, "invented": 0},
        },
    }
    # A KIT VERSION, so a drifting item set is detectable rather than implied.
    # `instructions.json` is GENERATED FROM THE GRAPH, so expanding the graph
    # moved 2 of its 78 items (multi_part samples sections that carry a
    # punishment envelope, and the expansion added 355 of those). Returned runs
    # are grouped by the code_probe hash, which did NOT change, so two runs
    # scored on different instruction items would have been pooled silently.
    # This digest covers every shipped file, so any drift changes it.
    man["kit_version"] = hashlib.sha256(
        "".join(f"{k}:{v['sha256_16']}" for k, v in
                sorted(man["files"].items())).encode()).hexdigest()[:12]
    print(f"  kit_version          {man['kit_version']}")

    pm = os.path.join(a.out, "MANIFEST.json")
    json.dump(man, io.open(pm, "w", encoding="utf-8"), indent=2)
    print(f"\n  MANIFEST.json        seed {SEED}, no gated text")
    print(f"\nwrote {a.out}/ — safe to share")
    return 0


if __name__ == "__main__":
    sys.exit(main())
