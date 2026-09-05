#!/usr/bin/env python3
"""
eval_kit_v2.py — score any kit item file, at any shot count.

    python eval_kit_v2.py --items shared_eval_v2/kit_v2_items.json \
        --ckpt data/r1/ckpt/model_bf16.pt --k 0 --out data/r1/reports/kit/ours_k0.json

One scorer for every task, so a new task is a new item generator rather than a
new script with its own conventions. Items are {task, prompt, choices, answer}.

FEW-SHOT AND ZERO-SHOT ARE THE SAME EVAL AT DIFFERENT k. `--k 5` prepends five
solved items drawn from the SAME task, never the item being scored, using a
seed derived from the item index so the exemplars are fixed per item and the run
reproduces. The delta between k=0 and k=5 is the measurement: a model that gains
nothing from five worked examples has no in-context learning, which at 332M is a
real possibility rather than a bug.

Scoring is mean per-token log-likelihood of each option given the prompt. That
is one of the three measures evaluate.py reports, chosen here because `sum`
systematically prefers short options and these tasks have options of uneven
length.

RESUMABLE BY DESIGN: if --out already exists the run exits immediately. The
overnight chain relies on that, because this machine has restarted mid-run once
already.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def build_prompt(it, same_task, idx, k):
    """k solved exemplars from the same task, then the item itself."""
    if not k:
        return it["prompt"]
    rnd = random.Random(20260906 + idx)
    pool = [x for x in same_task if x is not it]
    shots = rnd.sample(pool, min(k, len(pool)))
    parts = []
    for s in shots:
        parts.append(s["prompt"] + s["choices"][s["answer"]])
    parts.append(it["prompt"])
    return "\n\n".join(parts)


@torch.no_grad()
def score(fwd, enc, items, k, max_ctx=1024, log_every=100):
    by_task = {}
    for i in items:
        by_task.setdefault(i["task"], []).append(i)
    out, per = {}, []
    for task, sel in sorted(by_task.items()):
        right, t0 = 0, time.time()
        for n, it in enumerate(sel):
            prompt = build_prompt(it, sel, n, k)
            pid = enc(prompt)
            sc = []
            for ch in it["choices"]:
                cid = enc(ch)[:max_ctx - 1]
                room = max_ctx - len(cid)
                p = pid[-room:] if len(pid) > room else pid
                ids = torch.tensor([p + cid], device=DEV)
                lp = F.log_softmax(fwd(ids[:, :-1]).float(), dim=-1)
                tok = lp.gather(2, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
                sc.append(tok[0, len(p) - 1:].mean().item())
            pick = max(range(len(sc)), key=lambda j: sc[j])
            right += int(pick == it["answer"])
            per.append({"task": task, "key": it.get("key"), "pick": pick,
                        "gold": it["answer"], "correct": bool(pick == it["answer"])})
            if n and n % log_every == 0:
                print(f"    {task} {n}/{len(sel)}  "
                      f"{(time.time()-t0)/n:.2f}s/item", flush=True)
        out[task] = {"accuracy": round(right / max(1, len(sel)), 4),
                     "n": len(sel)}
        print(f"  k={k}  {task:16s} {100*right/max(1,len(sel)):5.1f}%  "
              f"({len(sel)} items, {time.time()-t0:.0f}s)", flush=True)
    return out, per


def main():
    global DEV
    p = argparse.ArgumentParser()
    p.add_argument("--items", required=True)
    p.add_argument("--ckpt")
    p.add_argument("--hf")
    p.add_argument("--tokenizer", default=os.path.join(
        "data", "base", "tokenizer_v2", "bpe_32768_v2.json"))
    p.add_argument("--k", type=int, default=0)
    p.add_argument("--tasks", nargs="*", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default=None)
    a = p.parse_args()

    if os.path.exists(a.out):
        print(f"  {a.out} exists — skipping (resumable chain)")
        return 0

    DEV = a.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    items = json.load(io.open(a.items, encoding="utf-8"))
    if a.tasks:
        items = [i for i in items if i["task"] in a.tasks]
    if a.limit:
        seen = {}
        keep = []
        for i in items:
            c = seen.get(i["task"], 0)
            if c < a.limit:
                keep.append(i)
                seen[i["task"]] = c + 1
        items = keep

    if a.ckpt:
        from tokenizers import Tokenizer
        from train import GPT, Config
        obj = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        known = set(Config.__dataclass_fields__)
        cfg = Config(**{x: y for x, y in obj["config"].items() if x in known})
        m = GPT(cfg)
        m.load_state_dict({(x[len("_orig_mod."):] if x.startswith("_orig_mod.")
                            else x): v.float()
                           for x, v in obj["model"].items()}, strict=True)
        m = m.to(DEV).eval()
        tk = Tokenizer.from_file(a.tokenizer)
        fwd, enc = (lambda x: m(x)[0]), (lambda s: tk.encode(s).ids)
        name = f"ours:{os.path.basename(a.ckpt)}"
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tk = AutoTokenizer.from_pretrained(a.hf)
        m = AutoModelForCausalLM.from_pretrained(
            a.hf, dtype=torch.float16 if DEV.startswith("cuda")
            else torch.float32).to(DEV).eval()
        fwd = lambda x: m(x).logits
        enc = lambda s: tk(s, add_special_tokens=False)["input_ids"]
        name = a.hf

    print(f"{name} · {len(items)} items · k={a.k} · {DEV}", flush=True)
    res, per = score(fwd, enc, items, a.k)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"model": name, "k": a.k, "items_file": a.items,
               "random_baseline": 0.25, "device": DEV,
               "results": res, "per_item": per},
              io.open(a.out, "w", encoding="utf-8"), indent=1)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
