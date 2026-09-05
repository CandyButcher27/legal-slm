#!/usr/bin/env python3
"""
collect_results.py — one readable results file from the scattered eval outputs.

    python collect_results.py --out data/r1/reports/results.json

Round 1 produced three JSON files in three different shapes: `eval_report.json`
(our checkpoints, BPB plus two downstream tasks), `benchmark.json` (external
models, BPB only) and optionally `bns_probe.json`. Comparing them meant holding
full-precision floats side by side by eye, which is how a wrong number gets
quoted.

This merges them into one document that answers the questions actually asked of
it — how do we compare, what did the anneal cost, what is the margin — with
numbers rounded to the precision they are meaningful at, and every baseline
stated next to the score it qualifies.

IT WRITES THE CAVEATS INTO THE ARTIFACT. The contamination asymmetry and the
fixed-context handicap are not footnotes to be remembered; they are fields, so
that anyone reading the file later cannot quote a margin without also reading
why it is a lower bound.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
from datetime import datetime

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SLICES = ["general", "global_legal", "indian_legal", "statutes"]
DOMAIN = ["indian_legal", "statutes"]      # what the corpus was built for


def load(p):
    if p and os.path.exists(p):
        return json.load(io.open(p, encoding="utf-8"))
    return None


def _wilson(k, n, z=1.96):
    """95% interval on a proportion. Small-n rates need this stated, not
    implied: 0 invented out of 4 is compatible with a true rate near 50%."""
    if not n:
        return [0.0, 100.0]
    import math
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * max(0.0, c - h), 1), round(100 * min(1.0, c + h), 1)]


def r4(x):
    return round(float(x), 4) if x is not None else None


def pct(x):
    return round(100.0 * float(x), 1) if x is not None else None


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--eval", default=os.path.join("data", "r1", "reports",
                                                  "eval_report.json"))
    a.add_argument("--benchmark", default=os.path.join("data", "r1", "reports",
                                                       "benchmark.json"))
    a.add_argument("--bns-probe", default=os.path.join("data", "r1", "reports",
                                                       "bns_probe.json"))
    a.add_argument("--generation", default=os.path.join(
        "data", "r1", "reports", "generation_citations.json"))
    a.add_argument("--out", default=os.path.join("data", "r1", "reports",
                                                 "results.json"))
    a.add_argument("--md", default="RESULTS.md")
    a = a.parse_args()

    ev, bm, probe = load(a.eval), load(a.benchmark), load(a.bns_probe)
    gen = load(a.generation)
    if not ev:
        sys.exit(f"no eval report at {a.eval}")

    ours = {r["checkpoint"]: r for r in ev["results"]}
    final = ours.get("final.pt") or list(ours.values())[-1]
    pre = ours.get("predecay.pt")

    # ---- one BPB table, ours and the controls together -------------------
    table = {}
    for name, row in (bm or {}).get("results", {}).items():
        table[name] = {"params_m": round(row["params"] / 1e6),
                       "external": True,
                       "bpb": {s: r4(row["bpb"].get(s)) for s in SLICES}}
    for ck, row in ours.items():
        table[f"ours/{ck}"] = {"params_m": round(row["params"] / 1e6),
                               "external": False,
                               "bpb": {s: r4(row["bpb"].get(s)) for s in SLICES}}

    # ---- margins against the best EXTERNAL model, per slice ---------------
    margins = {}
    for s in SLICES:
        ext = {k: v["bpb"][s] for k, v in table.items()
               if v["external"] and v["bpb"][s] is not None}
        if not ext:
            continue
        bk = min(ext, key=ext.get)
        mine = table[f"ours/{final['checkpoint']}"]["bpb"][s]
        margins[s] = {
            "ours": mine,
            "best_external": {"model": bk, "bpb": ext[bk],
                              "params_m": table[bk]["params_m"]},
            "we_win": bool(mine < ext[bk]),
            "relative_pct": round(100.0 * (ext[bk] - mine) / ext[bk], 1),
        }

    # ---- what the anneal did, slice by slice ------------------------------
    anneal = None
    if pre:
        anneal = {"note": ("predecay.pt is the model immediately before the "
                           "learning-rate decay; final.pt is after it. "
                           "Negative delta = improved."),
                  "bpb": {s: {"predecay": r4(pre["bpb"][s]),
                              "final": r4(final["bpb"][s]),
                              "delta": r4(final["bpb"][s] - pre["bpb"][s])}
                          for s in SLICES}}

    def task_block(row):
        st, oc = row.get("statute_id"), row.get("outcome")
        out = {}
        if st:
            out["statute_identification"] = {
                "format": "4-way multiple choice",
                "n": st["n"],
                "accuracy_pct": {k: pct(v) for k, v in st["accuracy"].items()},
                "baselines_pct": {"random": pct(st["random_baseline"]),
                                  "always_longest": pct(st["longest_choice_baseline"])},
                "note": ("sum is unnormalised and favours short answers; mean "
                         "and byte are length-normalised. They disagree, and "
                         "the disagreement is the finding."),
            }
        if oc:
            out["outcome_prediction"] = {
                "format": "binary accept/reject",
                "n": oc["n"],
                "accuracy_pct": {"raw": pct(oc["raw"]["accuracy"]),
                                 "calibrated": pct(oc["calibrated"]["accuracy"])},
                "recall_pct": {"accept": pct(oc["raw"]["recall_accept"]),
                               "reject": pct(oc["raw"]["recall_reject"])},
                "predicts_accept_pct": pct(oc["raw"]["predicted_accept_frac"]),
                "baseline_pct": pct(oc["majority_baseline"]),
                "note": ("the set is 50/50, so predicts_accept near 50% means "
                         "calibrated. A split between the two recalls is the "
                         "signal a headline accuracy hides."),
            }
        return out

    doc = {
        "model": "legalslm/legal-slm-336m",
        "generated": datetime.now().isoformat(timespec="seconds"),
        "run": {
            "params_m": round(final["params"] / 1e6, 1),
            "params_non_embedding_m": round(final["params_non_embedding"] / 1e6, 1),
            "tokens_b": round(final["tokens"] / 1e9, 3),
            "steps": final["step"],
            "tokens_per_param": round(final["tokens"] / final["params"], 1),
            "architecture": "RMSNorm + RoPE + SwiGLU + GQA(16q/4kv), tied embeddings",
            "tokenizer": ev.get("tokenizer"),
        },
        "bits_per_byte": {
            "what": "total NLL in bits divided by UTF-8 bytes of the same text",
            "why": ("perplexity is per token, so a model with a better-"
                    "compressing tokenizer scores better on identical text. "
                    "Bytes give every model the same denominator."),
            "context": (bm or {}).get("context"),
            "chars_per_slice": final.get("bpb_chars_per_slice"),
            "lower_is_better": True,
            "by_model": table,
            "margin_vs_best_external": margins,
        },
        "anneal_effect": anneal,
        "downstream": {ck: task_block(row) for ck, row in ours.items()},
        "bns_mapping_probe": probe,
        "generation_citations": ({
            "what": ("free-form generation from 40 prompts, temperature 0.8, "
                     "seed 20260905. Every cited section is checked against an "
                     "index of real IPC and BNS sections and India Code Act "
                     "titles, so hallucination is scored without a rater."),
            "why": ("every other measurement here is a RANKING eval: the model "
                    "scores candidate continuations we supply and the best one "
                    "wins. That measures what it prefers among our options, "
                    "never what it emits unprompted. This is the only "
                    "generation measurement in the suite."),
            "read_the_pair_not_the_rate": (
                "`emitted` is a behaviour, not a fixed denominator -- all three "
                "models saw the identical 40 prompts. A model that never cites "
                "scores a perfect 0%, so the rate alone rewards silence. "
                "Qwen2.5-0.5B's 0.0% rests on 4 citations and its 95% Wilson "
                "interval runs to 49%: that is not evidence of accuracy."),
            "by_model": gen,
            "confidence": {k: {
                "invented_of_emitted": f"{v['invented']}/{v['emitted']}",
                "wilson_95_pct": _wilson(v["invented"], v["emitted"]),
            } for k, v in gen.items()},
            "limitation": (
                "Denominators of 4-18 events are too small to separate these "
                "rates with confidence. The defensible claim is the ordering "
                "and direction, not the percentages. A forced-citation prompt "
                "format -- every prompt ending mid-citation so any coherent "
                "continuation must emit a section number -- would give ~40 "
                "events per model and equal denominators by construction."),
        } if gen else {"status": "NOT RUN — see eval_generation.py"}),
        "caveats": [
            "Contamination is asymmetric and favours the external models. This "
            "corpus was decontaminated against these exact eval sets (415,481 "
            "documents removed, and the packer asserts none reached a shard). "
            "The comparison models have no such guarantee, and pile-of-law and "
            "Indian Kanoon scrapes are plausible in several of their "
            "pretraining sets. Our margins are a LOWER bound; theirs may "
            "include memorisation.",
            "Every model is scored at the same context, ours included. BPB "
            "falls as context grows, so scoring an 8192-context model at its "
            "native length against ours at 1024 would measure window size. "
            "Handicapping the longer-context models is the conservative "
            "direction.",
            "We are the weakest model here on general text. That is the cost "
            "of the corpus mixture and is reported at the same prominence as "
            "the wins.",
            "predecay.pt beats final.pt on outcome prediction. BPB improved on "
            "every slice while that task lost ground: compression and "
            "usefulness are different measurements.",
        ],
    }
    if not probe:
        doc["bns_mapping_probe"] = {
            "status": "NOT RUN",
            "why_it_matters": ("augment_bns added 51.8M tokens of IPC-to-BNS "
                               "correspondence notes across 801,714 documents "
                               "and nothing in this report tests whether the "
                               "model learned the mapping. Run "
                               "eval_bns_mapping.py."),
        }

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(doc, io.open(a.out, "w", encoding="utf-8"), indent=2)
    print(f"wrote {a.out}")

    # ---- a rendered table, because JSON is not a reading format ----------
    L = []
    L.append("# Round 1 results\n")
    r = doc["run"]
    L.append(f"`{doc['model']}` — {r['params_m']}M parameters "
             f"({r['params_non_embedding_m']}M non-embedding), "
             f"{r['tokens_b']}B tokens, {r['tokens_per_param']} per parameter.\n")
    L.append(f"{r['architecture']}\n")
    L.append("\n## Bits per byte "
             f"(context {doc['bits_per_byte']['context']}, lower is better)\n")
    L.append("| model | params | " + " | ".join(SLICES) + " |")
    L.append("|---|---|" + "---|" * len(SLICES))
    for k, v in sorted(table.items(), key=lambda x: -x[1]["params_m"]):
        cells = " | ".join(f"{v['bpb'][s]:.4f}" if v["bpb"][s] else "--"
                           for s in SLICES)
        nm = f"**{k}**" if not v["external"] else k
        L.append(f"| {nm} | {v['params_m']}M | {cells} |")
    L.append("\n## Margin against the best external model\n")
    L.append("| slice | ours | best external | | verdict |")
    L.append("|---|---|---|---|---|")
    for s in SLICES:
        m = margins.get(s)
        if not m:
            continue
        b = m["best_external"]
        verdict = (f"**we win {m['relative_pct']:.1f}%**" if m["we_win"]
                   else f"we lose {-m['relative_pct']:.1f}%")
        L.append(f"| {s} | {m['ours']:.4f} | {b['bpb']:.4f} | "
                 f"{b['model']} ({b['params_m']}M) | {verdict} |")
    if anneal:
        L.append("\n## What the anneal did\n")
        L.append("| slice | predecay | final | delta |")
        L.append("|---|---|---|---|")
        for s in SLICES:
            d = anneal["bpb"][s]
            L.append(f"| {s} | {d['predecay']:.4f} | {d['final']:.4f} | "
                     f"{d['delta']:+.4f} |")
    if gen:
        L.append("\n## Citation hallucination "
                 "(free-form generation, 40 prompts)\n")
        L.append("| model | emitted | real | invented | rate | 95% CI |")
        L.append("|---|---|---|---|---|---|")
        for k, v in gen.items():
            lo, hi = _wilson(v["invented"], v["emitted"])
            L.append(f"| {k} | {v['emitted']} | {v['existing']} | "
                     f"{v['invented']} | {v['hallucination_pct']}% | "
                     f"{lo}–{hi}% |")
        L.append("\n`emitted` is a behaviour, not a denominator — all three saw "
                 "the same 40 prompts. A model that never cites scores a "
                 "perfect 0%, so read the pair, not the rate.\n")
    L.append("\n## Caveats\n")
    for c in doc["caveats"]:
        L.append(f"- {c}")
    io.open(a.md, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"wrote {a.md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
