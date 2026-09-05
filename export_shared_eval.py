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
    ap.add_argument("--n", type=int, default=150, help="items per probe task")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    import eval_code_mapping as E
    from eval_generation import PROMPTS, _assert_sane
    from generic_prompts import build as generic_build

    # ---- code probe: recall for each code, plus the IPC->BNS mapping -------
    items = []
    for c in E.FILES:
        rows = E.load_code(c)
        items += E.recall_items(c, rows, a.n, SEED)
    items += E.mapping_items(a.n, SEED)
    p = os.path.join(a.out, "code_probe.json")
    json.dump(items, io.open(p, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    tasks = {}
    for i in items:
        tasks[i["task"]] = tasks.get(i["task"], 0) + 1
    print(f"  code_probe.json      {len(items):>5} items  {tasks}")

    # ---- generation prompts, both suites ----------------------------------
    gen = {"house": PROMPTS, "generic": generic_build()}
    pg = os.path.join(a.out, "generation.json")
    json.dump(gen, io.open(pg, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"  generation.json      {len(gen['house']):>5} house + "
          f"{len(gen['generic'])} generic prompts")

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
            "ppl_*.json": "held-out NyayaAnumana / IL-TUR text, gated",
            "outcome_prediction.json": "NyayaAnumana judgments, gated",
            "eval_detail.json": "quotes gated judgments",
            "note": ("bits-per-byte therefore cannot be run outside this "
                     "machine: it needs those exact documents. BPB on the "
                     "large models stays in the GPU window."),
        },
        "files": {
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
            "code_probe": ("4-way multiple choice, mean per-token log-"
                           "likelihood of each option given the prompt; "
                           "highest wins. Random baseline 25%."),
            "generation": ("sample 180 tokens at temperature 0.8, seed "
                           "20260905, then check every cited section against "
                           "citation_index.json. Report emitted / real / "
                           "invented -- a model that cites nothing scores a "
                           "perfect 0% hallucination, so the rate alone is "
                           "not the result."),
        },
        "reference_scores_legal_slm_336m": {
            "code_probe": {"recall:bns": 0.350, "recall:bnss": 0.217,
                           "recall:bsa": 0.317, "mapping:ipc_bns": 0.683,
                           "note": "n=60 run; recall:bnss at chance is "
                                   "expected, that corpus has no BNSS"},
            "generation_generic": {"emitted": 30, "real": 30, "invented": 0},
        },
    }
    pm = os.path.join(a.out, "MANIFEST.json")
    json.dump(man, io.open(pm, "w", encoding="utf-8"), indent=2)
    print(f"\n  MANIFEST.json        seed {SEED}, no gated text")
    print(f"\nwrote {a.out}/ — safe to share")
    return 0


if __name__ == "__main__":
    sys.exit(main())
