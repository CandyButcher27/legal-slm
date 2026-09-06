#!/usr/bin/env python3
"""
eval_code_mapping.py — does the model know the 2023 criminal codes?

    # validity check BEFORE the corpus changes: BNSS/BSA must score at chance
    python eval_code_mapping.py --ckpt data/r1/ckpt/model_bf16.pt \
        --tokenizer data/base/tokenizer_v2/bpe_32768_v2.json \
        --out data/r1/reports/code_probe_pre.json

    # after the Round 2 corpus adds them
    python eval_code_mapping.py --ckpt data/r2/ckpt/model_bf16.pt --code all

`eval_bns_mapping.py` loads only `nandhakumarg/IPC_and_BNS_transformation`, so
it can score IPC->BNS and nothing else. Round 2 adds BNS, BNSS and BSA to the
corpus; without a probe covering all three, that addition ships unmeasured --
and it was exactly such a probe, written after the fact, that showed the IPC/BNS
augmentation had worked (74.0% against 29.0% for the best control).

TWO TASKS, because they fail differently.

`recall` gives the section number and asks the model to continue into the
provision. It needs no correspondence table, so it works for BNSS and BSA where
no published IPC-style mapping exists. Scored as a 4-way choice between the real
section text and three other sections from the same code, which keeps the
distractors in-register: a model cannot win by preferring legal prose.

`mapping` gives the old section and asks for the new number. It exists only for
IPC->BNS, the one pair with a published table. Kept here so one script covers
both and the Round 1 number stays comparable.

THIS PROBE IS SELF-VALIDATING ON THE ROUND 1 MODEL. That corpus contains zero
BNSS and zero BSA, so a Round 1 checkpoint MUST score at chance on those two.
A materially above-chance result means the probe leaks -- distractors too easy,
or the answer inferable from the prompt -- and it has to be fixed before it can
judge anything. `--expect-chance` turns that into an assertion.

Distractors are drawn with a fixed seed and the item set is written to the
report, so the same items can be re-scored against a later checkpoint.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import sys

import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

REPO = "GSMS-B/indian-legal-sections-bns-bnss-bsa-2023"
FILES = {"bns": "bns_sections.json", "bnss": "bnss_sections.json",
         "bsa": "bsa_sections.json"}
FULL = {"bns": "Bharatiya Nyaya Sanhita, 2023",
        "bnss": "Bharatiya Nagarik Suraksha Sanhita, 2023",
        "bsa": "Bharatiya Sakshya Adhiniyam, 2023"}

# Every record is wrapped in a retrieval preamble --
#   "[Context: This section is from BNS 2023, CHAPTER VI ... ]"
# on 1,059 of 1,059 records, 14.8% of all characters. It is an artifact of how
# the set was built for RAG, not statute text, and it would leak the answer
# here: the preamble names the section and its title. Strip it in both the probe
# and the corpus converter.
CONTEXT = re.compile(r"^\s*\[Context:.*?\]\s*", re.S)


def load_code(code, cache=None):
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(REPO, FILES[code], repo_type="dataset")
    rows = json.load(io.open(p, encoding="utf-8"))
    out = []
    for r in rows:
        body = CONTEXT.sub("", r["text"]).strip()
        if len(body) < 120:            # too short to be a fair 4-way item
            continue
        out.append({"num": str(r["section_number"]).strip(),
                    "title": r["section_title"].strip(),
                    "body": body})
    return out


def recall_items(code, rows, n, seed):
    """Given the section number, pick its text from four same-code options."""
    rnd = random.Random(seed)
    rows = [r for r in rows if r["body"]]
    keys = list(range(len(rows)))
    rnd.shuffle(keys)
    items = []
    for i in keys[:n]:
        gold = rows[i]
        pool = [j for j in range(len(rows)) if j != i]
        wrong = [rows[j] for j in rnd.sample(pool, 3)]
        # first 220 chars: enough to identify, short enough that the ranking is
        # not dominated by length differences between provisions
        choices = [gold["body"][:220]] + [w["body"][:220] for w in wrong]
        order = list(range(4))
        rnd.shuffle(order)
        items.append({
            "task": f"recall:{code}",
            "section": gold["num"],
            "prompt": (f"Section {gold['num']} of the {FULL[code]} provides "
                       f"as follows.\n\n"),
            "choices": [choices[k] for k in order],
            "answer": order.index(0),
        })
    return items


def mapping_items(n, seed):
    """IPC -> BNS section number. Only pair with a published table."""
    import ast
    import csv
    import glob
    d = glob.glob(os.path.join(ROOT, "hf_cache", "hub",
                               "datasets--nandhakumarg--IPC_and_BNS_transformation",
                               "snapshots", "*"))
    if not d:
        print("  IPC/BNS table absent from hf_cache — skipping mapping task")
        return []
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
        if i and b and "repeal" not in b.lower():
            pairs[i] = b
    rnd = random.Random(seed)
    targets = sorted(set(pairs.values()))
    keys = sorted(pairs)
    rnd.shuffle(keys)
    items = []
    for k in keys[:n]:
        gold = pairs[k]
        # A distractor sharing the gold's BASE section is not an alternative,
        # it is the same provision at different granularity -- "331" against
        # "331(2, 4)" has two defensible answers. Found by external review of
        # the mapping pack: 13 of 534 items offered such a sibling.
        base = gold.split("(")[0].strip()
        # A distractor equal to the IPC number already in the prompt is
        # copyable: the model can score by matching or by avoiding the number
        # it just read, neither of which is knowledge. no_leak catches these
        # and aborts the build, which is how they were found.
        pool = [t for t in targets
                if t != gold and t.split("(")[0].strip() != base
                and t.split("(")[0].strip() != k.strip()
                and t.strip() != k.strip()]
        if len(pool) < 3:
            continue
        wrong = rnd.sample(pool, 3)
        opts = [gold] + wrong
        order = list(range(4))
        rnd.shuffle(order)
        items.append({
            "task": "mapping:ipc_bns",
            "section": k,
            "prompt": (f"Under the {FULL['bns']}, the offence previously "
                       f"punishable under Section {k} of the Indian Penal "
                       f"Code, 1860 is now Section"),
            "choices": [f" {opts[j]}" for j in order],
            "answer": order.index(0),
        })
    return items


@torch.no_grad()
def score(fwd, enc, items, device, max_ctx=1024):
    right = 0
    per = []
    for it in items:
        pid = enc(it["prompt"])
        best, sc = None, []
        for ch in it["choices"]:
            cid = enc(ch)[:max_ctx - 1]
            room = max_ctx - len(cid)
            p = pid[-room:] if len(pid) > room else pid
            ids = torch.tensor([p + cid], device=device)
            logits = fwd(ids[:, :-1])
            lp = F.log_softmax(logits.float(), dim=-1)
            tok = lp.gather(2, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
            sc.append(tok[0, len(p) - 1:].mean().item())
        best = max(range(4), key=lambda i: sc[i])
        right += int(best == it["answer"])
        per.append({"section": it["section"], "pick": best,
                    "correct": bool(best == it["answer"])})
    return right / max(1, len(items)), per


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", action="append", default=[])
    p.add_argument("--tokenizer", default=os.path.join(
        "data", "base", "tokenizer_v2", "bpe_32768_v2.json"))
    p.add_argument("--hf", nargs="*", default=[])
    p.add_argument("--code", default="all",
                   choices=["all", "bns", "bnss", "bsa"])
    p.add_argument("--n", type=int, default=150,
                   help="items per task")
    p.add_argument("--seed", type=int, default=20260905)
    p.add_argument("--expect-chance", nargs="*", default=[],
                   help="task prefixes that MUST score near chance on this "
                        "checkpoint, e.g. recall:bnss recall:bsa for a Round 1 "
                        "model. Exits 2 if any exceeds the tolerance.")
    p.add_argument("--chance-tol", type=float, default=0.15,
                   help="how far above 25%% counts as a leak (default 0.15, "
                        "so anything over 40%%)")
    p.add_argument("--out", default=os.path.join(
        "data", "r1", "reports", "code_probe.json"))
    p.add_argument("--device", default=None)
    a = p.parse_args()

    dev = a.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    codes = list(FILES) if a.code == "all" else [a.code]
    items = []
    for c in codes:
        rows = load_code(c)
        got = recall_items(c, rows, a.n, a.seed)
        print(f"  {c:5s} {len(rows):>4} sections -> {len(got)} recall items")
        items += got
    items += mapping_items(a.n, a.seed)
    tasks = sorted({i["task"] for i in items})
    print(f"device {dev} · {len(items)} items across {len(tasks)} tasks\n")

    models = []
    for path in a.ckpt:
        from tokenizers import Tokenizer
        from train import GPT, Config
        obj = torch.load(path, map_location="cpu", weights_only=False)
        known = set(Config.__dataclass_fields__)
        cfg = Config(**{k: v for k, v in obj["config"].items() if k in known})
        m = GPT(cfg)
        m.load_state_dict({(k[len("_orig_mod."):]
                            if k.startswith("_orig_mod.") else k): v.float()
                           for k, v in obj["model"].items()}, strict=True)
        tk = Tokenizer.from_file(a.tokenizer)
        models.append((f"ours:{os.path.basename(path)}", m.to(dev).eval(),
                       lambda x, m=m: m(x)[0],
                       lambda s, tk=tk: tk.encode(s).ids))
    for name in a.hf:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tk = AutoTokenizer.from_pretrained(name)
        m = AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.float32).to(dev).eval()
        models.append((name, m, lambda x, m=m: m(x).logits,
                       lambda s, tk=tk: tk(s, add_special_tokens=False)["input_ids"]))

    results, failures = {}, []
    for name, _, fwd, enc in models:
        results[name] = {}
        for t in tasks:
            sel = [i for i in items if i["task"] == t]
            acc, _ = score(fwd, enc, sel, dev)
            results[name][t] = {"accuracy": round(acc, 4), "n": len(sel)}
            flag = ""
            if any(t.startswith(x) for x in a.expect_chance):
                if acc > 0.25 + a.chance_tol:
                    flag = "  <-- LEAK: expected chance"
                    failures.append((name, t, acc))
                else:
                    flag = "  (at chance, as expected)"
            print(f"  {name:34s} {t:18s} {100*acc:5.1f}%{flag}")

    doc = {"probe": "eval_code_mapping.py", "n_per_task": a.n, "seed": a.seed,
           "random_baseline": 0.25, "device": dev,
           "tasks": {t: sum(1 for i in items if i["task"] == t) for t in tasks},
           "note": ("recall gives the section number and asks which text is "
                    "the provision, choosing among four sections of the SAME "
                    "code so distractors stay in-register. mapping gives the "
                    "IPC section and asks for the BNS number. A Round 1 "
                    "checkpoint must score at chance on recall:bnss and "
                    "recall:bsa -- that corpus contains neither code."),
           "results": results}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(doc, io.open(a.out, "w", encoding="utf-8"), indent=2)
    print(f"\nwrote {a.out}")
    if failures:
        print("\nPROBE VALIDATION FAILED — these must be at chance:")
        for n, t, acc in failures:
            print(f"  {n} {t} {100*acc:.1f}%")
        print("The probe is leaking and cannot judge the Round 2 corpus.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
