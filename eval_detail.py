#!/usr/bin/env python3
"""
eval_detail.py — per-item eval text and every model's answer, side by side.

    python eval_detail.py --ckpt data/r1/ckpt/model_bf16.pt \
        --hf openai-community/gpt2-medium Qwen/Qwen2.5-0.5B \
        --out data/r1/reports/eval_detail.json

`results.json` reports that we score 73.2% on statute identification and a
control scores 41%. It cannot tell you WHICH items, whether the failures are
concentrated in one Act, or whether two models fail on the same questions. That
is the difference between a number and a finding.

This writes one record per item: the prompt text as the model saw it, the
choices, the correct answer, and what each model picked — plus its margin over
the runner-up, so a confident wrong answer is distinguishable from a coin flip.

**THE OUTPUT CONTAINS EVAL TEXT FROM GATED SOURCES.** The outcome-prediction
items are NyayaAnumana judgments, which is why `data/base/eval2` and
`legalslm/legal-slm-eval` are private. Anything written here inherits that:
keep it private, and do not paste excerpts into public writeups. The statute
items come from India Code and are public, which is why they are separable
below via --tasks.

SCORING IS MEAN PER-TOKEN LOG-LIKELIHOOD, WHICH IS ONE OF evaluate.py's THREE.
The highest-scoring continuation wins. evaluate.py reports `sum`, `mean` and
`byte`; these picks reconstruct `mean` and NOT the `sum` headline. On statute
identification that is the difference between 54.2% and 73.2%, and between a
3-point margin over gpt2-medium and a 22-point one. `mean` is the honest choice
for per-item inspection because `sum` systematically prefers short answers, but
quoting a margin from this file against the headline in results.json would be
comparing two different measurements.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

GATED = {"outcome"}          # tasks whose text may not be redistributed


@torch.no_grad()
def pick(fwd, enc, prompt, choices, device, max_ctx=1024):
    """Return (index, per-choice mean logprob). Prompt is left-truncated."""
    pid = enc(prompt)
    scores = []
    for ch in choices:
        cid = enc(ch)[:max_ctx - 1]
        room = max_ctx - len(cid)
        p = pid[-room:] if len(pid) > room else pid
        ids = torch.tensor([p + cid], device=device)
        logits = fwd(ids[:, :-1])
        lp = F.log_softmax(logits.float(), dim=-1)
        tok = lp.gather(2, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        scores.append(tok[0, len(p) - 1:].mean().item())
    best = max(range(len(scores)), key=lambda i: scores[i])
    return best, scores


def statute_items(eval_dir, n):
    d = json.load(io.open(os.path.join(eval_dir, "statute_id.json"),
                          encoding="utf-8"))[:n]
    out = []
    for it in d:
        out.append({"id": it["id"], "act": it["act"],
                    "prompt": it["question"] + "\n\nAnswer:",
                    "choices": [" " + c for c in it["choices"]],
                    "choice_labels": it["choices"],
                    "gold": it["answer"]})
    return out


def outcome_items(eval_dir, n, ctx_chars=6000):
    d = json.load(io.open(os.path.join(eval_dir, "outcome_prediction.json"),
                          encoding="utf-8"))[:n]
    lab = ["accept", "reject"]
    out = []
    for it in d:
        out.append({"id": it["uid"], "court": it.get("court"),
                    "year": it.get("year"),
                    "prompt": it["text"][-ctx_chars:] + "\n\nThe appeal is",
                    "choices": [" allowed", " dismissed"],
                    "choice_labels": lab,
                    "gold": lab.index(it["label"])})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", action="append", default=[])
    p.add_argument("--tokenizer", default=os.path.join(
        "data", "base", "tokenizer_v2", "bpe_32768_v2.json"))
    p.add_argument("--hf", nargs="*", default=[])
    p.add_argument("--eval-dir", default=os.path.join("data", "base", "eval2"))
    p.add_argument("--tasks", nargs="*", default=["statute", "outcome"],
                   choices=["statute", "outcome"],
                   help="statute is India Code (public); outcome is "
                        "NyayaAnumana (gated, keep private)")
    p.add_argument("--n-statute", type=int, default=500)
    p.add_argument("--n-outcome", type=int, default=150)
    p.add_argument("--prompt-chars", type=int, default=1200,
                   help="how much prompt text to STORE per item; scoring "
                        "always uses the full window")
    p.add_argument("--out", default=os.path.join("data", "r1", "reports",
                                                 "eval_detail.json"))
    p.add_argument("--device", default=None)
    a = p.parse_args()

    dev = a.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    tasks = {}
    if "statute" in a.tasks:
        tasks["statute"] = statute_items(a.eval_dir, a.n_statute)
    if "outcome" in a.tasks:
        tasks["outcome"] = outcome_items(a.eval_dir, a.n_outcome)
    print(f"device {dev} · " + " · ".join(f"{k} {len(v)} items"
                                          for k, v in tasks.items()))

    models = []
    for path in a.ckpt:
        from train import GPT, Config
        from tokenizers import Tokenizer
        obj = torch.load(path, map_location="cpu", weights_only=False)
        known = set(Config.__dataclass_fields__)
        cfg = Config(**{k: v for k, v in obj["config"].items() if k in known})
        m = GPT(cfg)
        m.load_state_dict({(k[len("_orig_mod."):] if k.startswith("_orig_mod.")
                            else k): v.float()
                           for k, v in obj["model"].items()}, strict=True)
        tk = Tokenizer.from_file(a.tokenizer)
        models.append((f"ours/{os.path.basename(path)}", m.to(dev).eval(),
                       lambda x, m=m: m(x)[0],
                       lambda s, tk=tk: tk.encode(s).ids))
    for name in a.hf:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tk = AutoTokenizer.from_pretrained(name)
        m = AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.float32).to(dev).eval()
        models.append((name, m, lambda x, m=m: m(x).logits,
                       lambda s, tk=tk: tk(s, add_special_tokens=False)["input_ids"]))
    print("models: " + ", ".join(n for n, *_ in models))

    detail, summary = {}, {}
    for tname, items in tasks.items():
        recs = []
        for it in items:
            r = {k: it[k] for k in ("id", "gold", "choice_labels")}
            r["gold_label"] = it["choice_labels"][it["gold"]]
            r["prompt"] = it["prompt"][:a.prompt_chars]
            r["prompt_truncated_for_storage"] = len(it["prompt"]) > a.prompt_chars
            r["predictions"] = {}
            recs.append(r)
        for name, _, fwd, enc in models:
            right = 0
            for r, it in zip(recs, items):
                bi, sc = pick(fwd, enc, it["prompt"], it["choices"], dev)
                srt = sorted(sc, reverse=True)
                r["predictions"][name] = {
                    "pick": bi,
                    "label": it["choice_labels"][bi],
                    "correct": bool(bi == it["gold"]),
                    # margin over the runner-up: separates a confident wrong
                    # answer from a coin flip, which accuracy alone cannot.
                    "margin": round(srt[0] - srt[1], 4),
                    "logprobs": [round(x, 4) for x in sc],
                }
                right += int(bi == it["gold"])
            summary.setdefault(tname, {})[name] = {
                "accuracy_pct": round(100.0 * right / max(1, len(recs)), 1),
                "n": len(recs)}
            print(f"  {tname:9s} {name:34s} "
                  f"{100.0*right/max(1,len(recs)):5.1f}%")
        detail[tname] = recs

    # where do models AGREE on a wrong answer? that is a data problem, not a
    # model problem, and it is invisible in per-model accuracy.
    consensus = {}
    for tname, recs in detail.items():
        both_wrong = [r["id"] for r in recs
                      if r["predictions"] and
                      all(not v["correct"] for v in r["predictions"].values())]
        consensus[tname] = {
            "items_every_model_got_wrong": len(both_wrong),
            "pct": round(100.0 * len(both_wrong) / max(1, len(recs)), 1),
            "examples": both_wrong[:10],
            "note": ("items every model fails are worth inspecting: usually a "
                     "mislabelled or genuinely ambiguous eval item rather than "
                     "a shared blind spot."),
        }

    doc = {
        "WARNING": ("Contains evaluation text. The 'outcome' task is "
                    "NyayaAnumana judgments from a gated source — keep this "
                    "file private and do not quote excerpts publicly. The "
                    "'statute' task is India Code and is public."
                    if "outcome" in detail else
                    "Contains India Code statute text (public)."),
        "eval_dir": a.eval_dir,
        "device": dev,
        "scoring": ("mean per-token log-likelihood of each continuation given "
                    "the prompt; highest wins. Identical to evaluate.py, so "
                    "these picks reconstruct the aggregate scores."),
        "summary_accuracy_pct": summary,
        "all_models_wrong": consensus,
        "items": detail,
    }
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(doc, io.open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\nwrote {a.out} ({os.path.getsize(a.out)/1e6:.1f} MB)")
    for t, c in consensus.items():
        print(f"  {t}: every model wrong on {c['items_every_model_got_wrong']} "
              f"items ({c['pct']}%) — inspect these first")
    return 0


if __name__ == "__main__":
    sys.exit(main())
