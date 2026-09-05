#!/usr/bin/env python3
"""
collect_generation.py — one file with every prompt and every model's answer.

    python collect_generation.py

`results.json` reports that we hallucinate 5.6% of citations and gpt2-medium
55.6%. It cannot show you WHICH prompt, what each model actually wrote, or
whether they fail on the same ones. `eval_generation.py` writes one file per
model, so comparing them means opening three files and matching by index.

This merges them into one record per prompt: the prompt as the model saw it,
the expected answer, and every model's generated text side by side with its
citation audit. That is the difference between a rate and a finding.

SHAREABLE, unlike `eval_detail.json`. The 40 prompts here are hand-written in
`eval_generation.PROMPTS`, not carved from the held-out sets, so nothing in
this file reproduces gated NyayaAnumana or IL-TUR text. The outputs are model
generations and the citation index is built from India Code and the public
IPC/BNS mapping table.

THE `expect` FIELD IS NOT AUTO-SCORED. It records what a correct answer looks
like so a human can judge; only the citation audit is mechanical. Do not read
"expect" as a label the numbers were computed against.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
from datetime import datetime

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

GEN = os.path.join("data", "r1", "eval_gen")
# file stem -> label used in results.json, so the two reports agree
MODELS = {"ours-final": "legal-slm-336m",
          "gpt2-medium": "gpt2-medium",
          "Qwen2.5-0.5B": "Qwen2.5-0.5B"}


def wilson(k, n, z=1.96):
    if not n:
        return [0.0, 100.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * max(0.0, c - h), 1), round(100 * min(1.0, c + h), 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-dir", default=GEN)
    ap.add_argument("--prompt-set", default="house",
                    choices=["house", "generic"],
                    help="which suite to collect; generic_* files are the "
                         "neutral-prose set written for cross-model comparison")
    ap.add_argument("--out", default=None)
    ap.add_argument("--md", default=None)
    a = ap.parse_args()
    # named for the suite: the two sets measure different things and both are
    # kept, so one must not overwrite the other's report
    base_name = ("generation_detail" if a.prompt_set == "house"
                 else "generation_detail_generic")
    a.out = a.out or os.path.join("data", "r1", "reports", f"{base_name}.json")
    a.md = a.md or os.path.join("data", "r1", "reports", f"{base_name}.md")

    loaded = {}
    for stem, label in MODELS.items():
        pre = "generic_" if a.prompt_set == "generic" else ""
        p = os.path.join(a.gen_dir, f"{pre}gen_{stem}.json")
        if os.path.exists(p):
            loaded[label] = json.load(io.open(p, encoding="utf-8"))
        else:
            print(f"  missing {p} — skipping {label}")
    if not loaded:
        sys.exit(f"no gen_*.json under {a.gen_dir}")

    lens = {k: len(v) for k, v in loaded.items()}
    if len(set(lens.values())) != 1:
        sys.exit(f"models disagree on prompt count {lens} — cannot align")
    base = next(iter(loaded.values()))

    items = []
    for i, ref in enumerate(base):
        rec = {"id": ref.get("id"), "fmt": ref["fmt"],
               "prompt": ref["prompt"], "expect": ref.get("expect"),
               "models": {}}
        for label, rows in loaded.items():
            r = rows[i]
            # alignment is by index; verify rather than assume
            if r["prompt"] != ref["prompt"]:
                sys.exit(f"prompt {i} differs between models — not aligned")
            rec["models"][label] = {
                "output": r["output"],
                "citations_emitted": r["emitted"],
                "citations_real": r["existing"],
                "citations_invented": r["invented"],
            }
        items.append(rec)

    summary = {}
    for label, rows in loaded.items():
        e = sum(r["emitted"] for r in rows)
        ok = sum(r["existing"] for r in rows)
        bad = sum(len(r["invented"]) for r in rows)
        spoke = sum(1 for r in rows if r["emitted"])
        summary[label] = {
            "citations_emitted": e, "real": ok, "invented": bad,
            "hallucination_pct": round(100 * bad / max(1, e), 1),
            "wilson_95_pct": wilson(bad, e),
            "prompts_cited_on": spoke, "prompts_silent": len(rows) - spoke,
            "citations_per_prompt": round(e / max(1, len(rows)), 2),
        }

    by_fmt = {}
    for f in sorted({r["fmt"] for r in items}):
        sel = [r for r in items if r["fmt"] == f]
        by_fmt[f] = {"n_prompts": len(sel), "per_model": {
            lb: {"emitted": sum(r["models"][lb]["citations_emitted"] for r in sel),
                 "invented": sum(len(r["models"][lb]["citations_invented"])
                                 for r in sel)}
            for lb in loaded}}

    doc = {
        "what": ("every generation prompt with every model's answer side by "
                 "side, plus the citation audit for each"),
        "generated": datetime.now().isoformat(timespec="seconds"),
        "sampling": "temperature 0.8, seed 20260905, 180 new tokens",
        "shareable": ("yes — the 40 prompts are hand-written, not carved from "
                      "the held-out sets, so no gated source text appears "
                      "here. Contrast eval_detail.json, which quotes "
                      "NyayaAnumana judgments and must stay local."),
        "expect_field": ("what a correct answer looks like, for human "
                         "judgement. NOT auto-scored — only the citation "
                         "audit is mechanical."),
        "read_the_pair_not_the_rate": (
            "citations_emitted is a behaviour, not a fixed denominator: all "
            "models saw the identical prompts. A model that never cites scores "
            "a perfect 0%, so the rate alone rewards silence. Denominators "
            "here are small; see wilson_95_pct before quoting any rate."),
        "summary": summary,
        "by_format": by_fmt,
        "items": items,
    }
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(doc, io.open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"wrote {a.out} ({os.path.getsize(a.out)/1024:.0f} KB, "
          f"{len(items)} prompts x {len(loaded)} models)")

    # --- readable side-by-side, because JSON is not a reading format -------
    L = ["# Generation outputs, side by side\n",
         f"{len(items)} prompts x {len(loaded)} models. "
         "Temperature 0.8, seed 20260905.\n",
         "\n## Summary\n",
         "| model | emitted | real | invented | rate | 95% CI | cited on | per prompt |",
         "|---|---|---|---|---|---|---|---|"]
    for lb, v in summary.items():
        lo, hi = v["wilson_95_pct"]
        L.append(f"| {lb} | {v['citations_emitted']} | {v['real']} | "
                 f"{v['invented']} | {v['hallucination_pct']}% | {lo}–{hi}% | "
                 f"{v['prompts_cited_on']}/{len(items)} | "
                 f"{v['citations_per_prompt']} |")
    L.append("\n`emitted` is a behaviour, not a denominator. A model that never "
             "cites scores a perfect 0%, so read the pair, not the rate.\n")
    for r in items:
        L.append(f"\n---\n\n## {r['id']} · {r['fmt']}\n")
        vis = r["prompt"].split("|>")[-1].strip()
        L.append(f"**Prompt** … {vis}\n")
        if r.get("expect"):
            L.append(f"**Expected** — {r['expect']}\n")
        for lb, m in r["models"].items():
            inv = (" · **invented " + ", ".join(m["citations_invented"]) + "**"
                   if m["citations_invented"] else "")
            L.append(f"\n**{lb}** — {m['citations_emitted']} citations, "
                     f"{m['citations_real']} real{inv}\n")
            L.append("> " + " ".join(m["output"].split())[:900] + "\n")
    io.open(a.md, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"wrote {a.md} ({os.path.getsize(a.md)/1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
