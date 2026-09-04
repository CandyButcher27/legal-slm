#!/usr/bin/env python3
"""
eval_bns_mapping.py — did the BNS augmentation actually teach anything?

    # our model
    python eval_bns_mapping.py --ckpt data/r1/ckpt/final.pt \
        --tokenizer data/base/tokenizer_v2/bpe_32768_v2.json

    # controls that have never seen our corpus
    python eval_bns_mapping.py --hf openai-community/gpt2-medium Qwen/Qwen2.5-0.5B

THE GAP THIS FILLS. Round 1 measured bits-per-byte on four slices, statute
identification and outcome prediction. None of them tests IPC-to-BNS knowledge,
which is exactly what `augment_bns` was built to teach: 51.8M tokens of
correspondence notes appended to 801,714 documents, plus the mapping table
itself upweighted 30x. That intervention went into a 12B-token run entirely
unvalidated.

THE TEST. 534 IPC-to-BNS pairs with known-correct answers, posed as four-way
multiple choice against distractors sampled from the 457 real BNS targets, and
scored by continuation likelihood — the same method as the statute task, so a
base model can answer without instruction tuning. Random is 25%.

THE PROMPT IS DELIBERATELY NOT ONE OF THE TEN TRAINING TEMPLATES. `augment_bns`
rotates ten phrasings ("has been re-enacted as", "corresponds to", "now appears
as"...). Reusing one would measure template recall rather than knowledge of the
mapping. The phrasing here is close enough in register to be answerable and
different enough that a model which merely memorised a sentence pattern gains
nothing.

WHAT IT CAN AND CANNOT SEPARATE. It answers "does this model know the mapping".
It cannot separate the appended notes from the 30x-weighted mapping file, since
both shipped in the same corpus — that needs an ablation run with
`--no-weights` or `bns_annotated` filtering, which is a Round 2 experiment.
The external models are the control: they never saw either.

CONTAMINATION RUNS AGAINST US HERE TOO. IPC-to-BNS correspondence tables are
published widely on the open web. A general model may have absorbed them from
CommonCrawl, so a high score from a control is not necessarily surprising and
does not invalidate ours.
"""
from __future__ import annotations

import argparse
import ast
import csv
import glob
import io
import json
import math
import os
import random
import sys

import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# Neutral phrasing: same register as the corpus, none of the ten templates.
PROMPT = ("Under the Bharatiya Nyaya Sanhita, 2023, the offence previously "
          "punishable under Section {ipc} of the Indian Penal Code, 1860 is "
          "now Section")


def load_pairs(cache=os.path.join("hf_cache", "hub")):
    d = glob.glob(os.path.join(
        cache, "datasets--nandhakumarg--IPC_and_BNS_transformation",
        "snapshots", "*"))
    if not d:
        sys.exit("IPC/BNS table not found in hf_cache — cannot build the probe")
    pairs = {}
    for row in csv.DictReader(io.open(
            os.path.join(d[0], "IPC and BNS transformation .csv"),
            encoding="utf-8", errors="replace")):
        try:
            r = ast.literal_eval(row["response"])
        except Exception:
            continue
        i = str(r.get("IPC Section", "")).strip()
        b = str(r.get("BNS Section", "")).strip()
        # Repealed provisions have no target and cannot be scored.
        if i and b and "repeal" not in b.lower():
            pairs[i] = b
    return pairs


def build_items(pairs, n, seed=20260904):
    rnd = random.Random(seed)
    targets = sorted(set(pairs.values()))
    keys = sorted(pairs)
    rnd.shuffle(keys)
    items = []
    for ipc in keys[:n]:
        gold = pairs[ipc]
        pool = [t for t in targets if t != gold]
        choices = rnd.sample(pool, 3) + [gold]
        rnd.shuffle(choices)
        items.append({"ipc": ipc, "choices": choices,
                      "answer": choices.index(gold)})
    return items


@torch.no_grad()
def score(fwd, enc, items, device):
    """Pick the choice with the highest mean per-token log-likelihood.

    Mean rather than sum: section numbers vary in length ("103" against
    "318(4)"), and an unnormalised sum would systematically prefer the short
    ones regardless of correctness.
    """
    right = 0
    per_choice_len = []
    for it in items:
        prompt = PROMPT.format(ipc=it["ipc"])
        pid = enc(prompt)
        best, best_s = None, -1e9
        for ci, ch in enumerate(it["choices"]):
            cid = enc(" " + ch)
            per_choice_len.append(len(cid))
            ids = torch.tensor([pid + cid], device=device)
            logits = fwd(ids[:, :-1])
            lp = F.log_softmax(logits.float(), dim=-1)
            tgt = ids[:, 1:]
            tok = lp.gather(2, tgt.unsqueeze(-1)).squeeze(-1)
            s = tok[0, len(pid) - 1:].mean().item()
            if s > best_s:
                best_s, best = s, ci
        right += int(best == it["answer"])
    return right / max(1, len(items)), sum(per_choice_len) / len(per_choice_len)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", action="append", default=[],
                   help="our checkpoint(s); needs --tokenizer")
    p.add_argument("--tokenizer", default=os.path.join(
        "data", "base", "tokenizer_v2", "bpe_32768_v2.json"))
    p.add_argument("--hf", nargs="*", default=[],
                   help="huggingface causal LMs to use as controls")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--out", default=os.path.join("data", "bns_probe.json"))
    p.add_argument("--device", default=None)
    a = p.parse_args()

    dev = a.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    pairs = load_pairs()
    items = build_items(pairs, a.n)
    print(f"device {dev} · {len(pairs)} known pairs · {len(items)} probe items "
          f"· 4-way · random = 25.0%")
    print(f"prompt: {PROMPT.format(ipc='302')} ___\n")

    results = {}

    for path in a.ckpt:
        from train import GPT, Config
        from tokenizers import Tokenizer
        obj = torch.load(path, map_location="cpu", weights_only=False)
        known = set(Config.__dataclass_fields__)
        cfg = Config(**{k: v for k, v in obj["config"].items() if k in known})
        m = GPT(cfg)
        sd = {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v.float()
              for k, v in obj["model"].items()}
        m.load_state_dict(sd, strict=True)
        m.to(dev).eval()
        tk = Tokenizer.from_file(a.tokenizer)
        acc, alen = score(lambda x: m(x)[0], lambda s: tk.encode(s).ids,
                          items, dev)
        name = f"ours:{os.path.basename(path)}"
        results[name] = {"accuracy": acc, "params": m.n_params()}
        print(f"  {name:34s} {acc:6.1%}   (mean choice length {alen:.1f} tokens)")
        del m
        if dev.startswith("cuda"):
            torch.cuda.empty_cache()

    for name in a.hf:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        try:
            tk = AutoTokenizer.from_pretrained(name)
            m = AutoModelForCausalLM.from_pretrained(
                name, dtype=torch.float32).to(dev).eval()
        except Exception as e:
            print(f"  {name:34s} SKIP {type(e).__name__}")
            continue
        acc, alen = score(lambda x: m(x).logits,
                          lambda s: tk(s, add_special_tokens=False)["input_ids"],
                          items, dev)
        results[name] = {"accuracy": acc,
                         "params": sum(q.numel() for q in m.parameters())}
        print(f"  {name:34s} {acc:6.1%}   (mean choice length {alen:.1f} tokens)")
        del m
        if dev.startswith("cuda"):
            torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"n_items": len(items), "prompt": PROMPT, "random": 0.25,
               "results": results},
              io.open(a.out, "w", encoding="utf-8"), indent=1)
    print(f"\nwrote {a.out}")
    if results:
        best_ctrl = max((v["accuracy"] for k, v in results.items()
                         if not k.startswith("ours:")), default=None)
        ours = max((v["accuracy"] for k, v in results.items()
                    if k.startswith("ours:")), default=None)
        if ours is not None and best_ctrl is not None:
            print(f"\n  ours {ours:.1%} vs best control {best_ctrl:.1%} "
                  f"— margin {ours-best_ctrl:+.1%}")
            print("  A margin near zero means the augmentation taught nothing "
                  "measurable\n  and the 51.8M tokens spent on it should be "
                  "reconsidered for Round 2.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
