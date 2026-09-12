#!/usr/bin/env python3
"""Score the Level-2 MCQ set under THREE normalisations, for us or for any
comparison model.

TWO DIAGNOSTICS, ONE SCRIPT
---------------------------
G is 45% of the Level-2 composite and we measure 23.3% on MMLU against a 25%
chance baseline (z = -0.52) -- no signal at all -- while reading comprehension
sits at 40.0% (z = +1.90). Before spending pretraining tokens on general data,
two things are worth knowing, and neither has been checked.

(1) IS 23.3% EVEN A KNOWLEDGE FAILURE?

`colab_eval.rank()` scores a choice by the MEAN token log-probability. That is
one of at least three defensible reductions, and on this model they have
already been measured disagreeing badly. Round 1, statute identification, the
same items and the same checkpoints:

    sum   66.6 -> 73.2      unnormalised
    mean  61.0 -> 54.0      per token
    byte  57.0 -> 53.2      per byte

A twelve-point spread, and the methods disagreed on the DIRECTION of the
change. Our model has an unusual output-length prior -- the anneal shifted it
-- and multiple-choice log-likelihood scoring is acutely sensitive to that.
If the same spread exists on MMLU then some of our 23.3% is a scoring artefact
rather than absent knowledge, and the competition's harness will use whichever
reduction it uses.

    sum   = sum of token log-probs         favours SHORT choices
    mean  = sum / number of tokens         favours choices of any length,
                                           but is skewed by tokenizer quirks
    byte  = sum / number of UTF-8 bytes    tokenizer-independent, which is why
                                           benchmark_external.py used bits per
                                           byte to compare across vocabularies

All three are computed from ONE forward pass per choice, so the sweep costs the
same as a single scoring run.

(2) DOES MORE DATA FIX MMLU AT THIS SCALE?

Pass `--hf` to score a comparison model on the identical items. The question
is whether a model of our size, trained on far more data, escapes chance:

    pythia-410m     405M,  ~300B tokens     25x our token count
    SmolLM2-360M    362M,  ~4T tokens
    Qwen2.5-0.5B    494M,  ~18T tokens

If pythia-410m is still at chance after 25x the tokens, more general data
demonstrably does not fix G at 332M and the question is closed with evidence.
If Qwen is well clear of chance, general data deserves real weight and the
argument changes.

    python mcq_norms.py --ckpt model_bf16.pt --device cuda --out norms_ours.json
    python mcq_norms.py --hf EleutherAI/pythia-410m --device cuda --out norms_pythia.json
"""
import argparse, io, json, math, os, sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

TAGS = "<|jur:in|><|doc:commentary|><|court:na|><|era:bns|><|decade:2020|>"


def wilson(k, n, z=1.96):
    """Wilson interval. Used rather than the normal approximation because at
    n=180 and p near 0.25 the normal interval misbehaves at the edges, and the
    whole question here is whether we are distinguishable from chance."""
    if not n:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def z_vs_chance(k, n, p0=0.25):
    if not n:
        return float("nan")
    return (k / n - p0) / math.sqrt(p0 * (1 - p0) / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=os.path.join("data", "r2", "eval", "l2_mcq.json"))
    ap.add_argument("--ckpt", help="our checkpoint")
    ap.add_argument("--hf", help="a Hugging Face model id instead")
    ap.add_argument("--tokenizer",
                    default=os.path.join("data", "base", "tokenizer_v2",
                                         "bpe_32768_v2.json"))
    ap.add_argument("--tags", default=TAGS,
                    help="structural prefix for our checkpoints; ignored for --hf")
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-ctx", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="mcq_norms.json")
    a = ap.parse_args()

    if not (a.ckpt or a.hf):
        raise SystemExit("pass --ckpt or --hf")

    items = json.load(io.open(a.items, encoding="utf-8"))
    if a.limit:
        items = items[:a.limit]

    import torch
    import torch.nn.functional as F
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------ the model
    if a.hf:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tk = AutoTokenizer.from_pretrained(a.hf)
        md = AutoModelForCausalLM.from_pretrained(a.hf).to(dev).eval()
        name = a.hf
        prefix = ""                       # comparison models get no tags

        def enc(s):
            return tk(s, add_special_tokens=False)["input_ids"]

        def logits_of(ids):
            return md(ids).logits
    else:
        from tokenizers import Tokenizer
        from train import GPT, Config
        tk = Tokenizer.from_file(a.tokenizer)
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        known = set(Config.__dataclass_fields__)
        cfg = Config(**{k: v for k, v in ck["config"].items() if k in known})
        md = GPT(cfg)
        md.load_state_dict({(k[len("_orig_mod."):]
                             if k.startswith("_orig_mod.") else k): v.float()
                            for k, v in ck["model"].items()}, strict=True)
        md.to(dev).eval()
        name = "ours:" + os.path.basename(a.ckpt)
        prefix = a.tags

        def enc(s):
            return tk.encode(s, add_special_tokens=False).ids

        def logits_of(ids):
            return md(ids)[0]

    # ------------------------------------------------------------- scoring
    @torch.no_grad()
    def score(prompt, choices):
        """Per-choice (sum, mean, byte) log-probability.

        ONE forward pass per choice, reduced three ways. The token log-probs
        are the expensive part and they are identical across reductions, so
        computing all three costs nothing beyond the arithmetic -- which is
        the whole reason this sweep is affordable.
        """
        out = []
        pid = enc(prefix + prompt)
        for ch in choices:
            cid = enc(ch)[:a.max_ctx - 1]
            room = a.max_ctx - len(cid)
            p = pid[-room:] if len(pid) > room else pid
            ids = torch.tensor([p + cid], device=dev)
            lg = logits_of(ids[:, :-1])
            lp = F.log_softmax(lg.float(), dim=-1)
            tokv = lp.gather(2, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
            tail = tokv[0, len(p) - 1:]
            s = float(tail.sum().item())
            n_tok = max(1, tail.numel())
            n_byte = max(1, len(ch.encode("utf-8")))
            out.append((s, s / n_tok, s / n_byte))
        return out

    print("\n  %s  ·  %d items  ·  %s\n" % (name, len(items), dev))

    NORMS = ("sum", "mean", "byte")
    tasks = sorted({i["task"] for i in items})
    right = {(t, n): 0 for t in tasks for n in NORMS}
    total = {t: 0 for t in tasks}
    rows = []

    for idx, it in enumerate(items):
        sc = score(it["prompt"], it["choices"])
        picks = {}
        for j, nm in enumerate(NORMS):
            pick = max(range(len(sc)), key=lambda i: sc[i][j])
            picks[nm] = pick
            right[(it["task"], nm)] += (pick == it["answer"])
        total[it["task"]] += 1
        rows.append({"task": it["task"], "subject": it.get("subject"),
                     "gold": it["answer"], "picks": picks,
                     "scores": [[round(x, 4) for x in c] for c in sc]})
        if idx % 25 == 0:
            print("    %d/%d" % (idx, len(items)), flush=True)

    # -------------------------------------------------------------- report
    print("\n  %-10s %-6s %7s %8s %18s  %s"
          % ("task", "norm", "acc", "z", "95% CI", ""))
    res = {}
    for t in tasks:
        n = total[t]
        for nm in NORMS:
            k = right[(t, nm)]
            lo, hi = wilson(k, n)
            z = z_vs_chance(k, n)
            flag = "ABOVE CHANCE" if lo > 0.25 else ("below" if hi < 0.25 else "")
            print("  %-10s %-6s %6.1f%% %+8.2f   [%5.1f%%, %5.1f%%]  %s"
                  % (t, nm, 100 * k / n, z, 100 * lo, 100 * hi, flag))
            res["%s/%s" % (t, nm)] = {"correct": k, "n": n,
                                      "acc": round(k / n, 4),
                                      "z_vs_chance": round(z, 3),
                                      "ci95": [round(lo, 4), round(hi, 4)]}
        print()

    # The spread across reductions IS the finding for diagnostic 1. If it is
    # wide, our headline number is partly an artefact of one arbitrary choice.
    for t in tasks:
        accs = [right[(t, nm)] / total[t] for nm in NORMS]
        spread = 100 * (max(accs) - min(accs))
        print("  %-10s spread across normalisations: %.1f points  %s"
              % (t, spread,
                 "<- the reduction is doing real work" if spread >= 5 else ""))

    json.dump({"model": name, "items_file": a.items, "n_items": len(items),
               "device": dev, "results": res, "items": rows},
              io.open(a.out, "w", encoding="utf-8"), indent=1)
    print("\n  wrote %s\n" % a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
