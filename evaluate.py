#!/usr/bin/env python3
"""
evaluate.py — score a checkpoint on the held-out suite carved by stage 5.3b.

    python evaluate.py --ckpt ckpt/final.pt
    python evaluate.py --ckpt ckpt/predecay.pt --ckpt ckpt/final.pt   # compare

Three tasks, all from `data/eval2`, none of which the model has seen: stage 5.3b
removed every one of these documents from the corpus by `uid` before packing,
and stage 5.8 additionally dropped any training document whose text overlapped
them. `rehearse.py` re-checks the exclusion held.

    1. BPB          bits per byte on four slices  (general, global_legal,
                    indian_legal, statutes) — the headline number
    2. statute_id   4-way multiple choice: which Act does this section belong to
    3. outcome      binary accept/reject on Supreme Court appeals

WHY BITS PER BYTE AND NOT PERPLEXITY. Perplexity is per token, so a model whose
tokenizer compresses better scores better while predicting exactly the same
text — and our tokenizer is a custom 32K BPE trained on this corpus, so a
perplexity comparison against any published model would be meaningless in our
favour. Dividing the same total negative log-likelihood by UTF-8 bytes gives
every model an identical denominator. That is the figure worth quoting.

WHY FOUR SLICES AND NOT ONE. A blended validation loss averages away the thing
most likely to go wrong: the last 10% of training anneals onto statutes and
Indian judgments, and if `general` degrades while `statutes` improves, that is
catastrophic forgetting. One number hides it precisely when it matters. Compare
`predecay.pt` against `final.pt` on this table and the forgetting, if any, is
the difference between the two `general` rows.

WHAT THE MULTIPLE CHOICE ACTUALLY MEASURES. A 336M base model is not
instruction-tuned, so it is not "answering". Each choice is scored as a
continuation of the prompt and the highest-likelihood one wins. Three
normalisations are reported because they disagree and the disagreement is
informative: `sum` favours short answers, `mean` divides by tokens, `byte`
divides by UTF-8 bytes and is the one comparable across tokenizers. Random is
25%; anything inside a couple of points of that is noise, not knowledge.

THE BINARY TASK NEEDS A CALIBRATED NUMBER TO BE READABLE. Base models have
strong priors over single verbaliser tokens, so raw cloze accuracy on a
balanced set routinely lands at 50% by predicting one class for everything.
Per-class recall is printed alongside so a degenerate predictor is visible, and
a calibrated accuracy is reported: the eval set is exactly 1000/1000 by
construction, so thresholding the score margin at its own median removes the
prior without touching the labels. Raw accuracy is the honest headline;
calibrated accuracy says whether there is any signal underneath the prior.
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from train import GPT, Config, SliceVal  # noqa: E402


def load_model(path, device):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    # Config may gain fields between runs (arch, n_kv_head, ffn_hidden were
    # added after the first checkpoints existed); ignore anything this build
    # does not know rather than failing to load an otherwise valid model.
    known = {f for f in Config.__dataclass_fields__}
    cfg = Config(**{k: v for k, v in obj["config"].items() if k in known})
    model = GPT(cfg)
    # STRIP THE torch.compile PREFIX. compile() returns an OptimizedModule that
    # wraps the real module, and its state_dict keys are all prefixed with
    # "_orig_mod.". A checkpoint saved from a compiled model therefore cannot be
    # loaded into a plain GPT, which is what every consumer builds. Strip it on
    # the way in so a checkpoint is loadable regardless of whether the run that
    # produced it used --compile.
    sd = {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v.float()
          for k, v in obj["model"].items()}
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model, cfg, obj.get("step", 0), obj.get("tokens", 0)


# ------------------------------------------------------------ likelihood

@torch.no_grad()
def score_continuations(model, cfg, device, autocast, pairs, batch=8):
    """Total NLL in nats of each continuation given its prompt.

    `pairs` is a list of (prompt_ids, cont_ids). Returns, per pair, the summed
    negative log-likelihood of the continuation tokens only, along with their
    token and byte counts, so the caller can normalise however it likes.

    The prompt is left-truncated, never the continuation: a section of statute
    can be longer than the context window and the part nearest the answer is
    the end, so dropping from the front loses the least.
    """
    out = []
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        rows, spans = [], []
        for i in idx:
            p, c = pairs[i]
            c = c[:cfg.seq_len - 1]
            room = cfg.seq_len - len(c)
            p = p[-room:] if len(p) > room else p
            rows.append(p + c)
            spans.append((len(p), len(c)))
        width = max(len(r) for r in rows)
        # right padding: padded positions are never scored, so the pad id is
        # arbitrary and 0 (<|endoftext|>) costs nothing
        x = torch.zeros(len(rows), width, dtype=torch.long)
        for j, r in enumerate(rows):
            x[j, :len(r)] = torch.tensor(r, dtype=torch.long)
        x = x.to(device)
        with autocast:
            logits, _ = model(x[:, :-1])
        logp = F.log_softmax(logits.float(), dim=-1)
        tgt = x[:, 1:]
        tok_lp = logp.gather(2, tgt.unsqueeze(-1)).squeeze(-1)
        for j, i in enumerate(idx):
            np_, nc = spans[j]
            # continuation token t sits at position np_+t, predicted from
            # position np_+t-1, which is index np_+t-1 of the shifted tensor
            lo, hi = np_ - 1, np_ - 1 + nc
            out.append((i, -tok_lp[j, lo:hi].sum().item(), nc))
    res = [None] * len(pairs)
    for i, nll, nc in out:
        res[i] = (nll, nc)
    return res


# ---------------------------------------------------------------- tasks

def task_statute_id(model, cfg, device, autocast, tok, path, limit=None):
    items = json.load(io.open(path, encoding="utf-8"))
    if limit:
        items = items[:limit]
    pairs, meta = [], []
    for qi, it in enumerate(items):
        prompt = it["question"] + "\n\nAnswer:"
        pid = tok.encode(prompt).ids
        for ci, ch in enumerate(it["choices"]):
            cont = " " + ch
            pairs.append((pid, tok.encode(cont).ids))
            meta.append((qi, ci, len(cont.encode("utf-8"))))
    scored = score_continuations(model, cfg, device, autocast, pairs)

    nq = len(items)
    best = {k: [(None, math.inf)] * nq for k in ("sum", "mean", "byte")}
    for (qi, ci, nbytes), (nll, ntok) in zip(meta, scored):
        for k, v in (("sum", nll),
                     ("mean", nll / max(1, ntok)),
                     ("byte", nll / max(1, nbytes))):
            if v < best[k][qi][1]:
                best[k][qi] = (ci, v)
    gold = [it["answer"] for it in items]
    acc = {k: sum(int(best[k][i][0] == gold[i]) for i in range(nq)) / nq
           for k in best}
    # a model that always picks the longest option would score this much; if
    # `sum` accuracy is near it, the metric is measuring length, not knowledge
    longest = sum(int(max(range(len(items[i]["choices"])),
                          key=lambda c: len(items[i]["choices"][c])) == gold[i])
                  for i in range(nq)) / nq
    return {"n": nq, "accuracy": acc, "random_baseline": 0.25,
            "longest_choice_baseline": longest}


def task_outcome(model, cfg, device, autocast, tok, path, limit=None,
                 max_ctx_chars=12000):
    items = json.load(io.open(path, encoding="utf-8"))
    if limit:
        items = items[:limit]
    # NyayaAnumana ships these already cut at the CJPE point — the disposal
    # sentence is removed upstream, verified at 1/2000 leakage — so the tail of
    # the text is the reasoning immediately before the decision. Keep the tail.
    verbal = {"accept": " allowed", "reject": " dismissed"}
    tail = "\n\nThe appeal is"
    pairs, meta = [], []
    for qi, it in enumerate(items):
        pid = tok.encode(it["text"][-max_ctx_chars:] + tail).ids
        for lab in ("accept", "reject"):
            pairs.append((pid, tok.encode(verbal[lab]).ids))
            meta.append((qi, lab))
    scored = score_continuations(model, cfg, device, autocast, pairs)

    nq = len(items)
    per = [{} for _ in range(nq)]
    for (qi, lab), (nll, ntok) in zip(meta, scored):
        per[qi][lab] = nll / max(1, ntok)
    gold = [it["label"] for it in items]
    # margin > 0 means the model prefers "accept"
    margin = np.array([per[i]["reject"] - per[i]["accept"] for i in range(nq)])
    raw = np.where(margin > 0, "accept", "reject")
    cal = np.where(margin > np.median(margin), "accept", "reject")
    g = np.array(gold)

    def summarise(pred):
        return {
            "accuracy": float((pred == g).mean()),
            "recall_accept": float((pred[g == "accept"] == "accept").mean()),
            "recall_reject": float((pred[g == "reject"] == "reject").mean()),
            "predicted_accept_frac": float((pred == "accept").mean()),
        }

    return {"n": nq, "majority_baseline": float(max((g == "accept").mean(),
                                                    (g == "reject").mean())),
            "raw": summarise(raw), "calibrated": summarise(cal)}


# --------------------------------------------------------------- report

def evaluate_one(path, args, tok, device, autocast):
    t0 = time.time()
    model, cfg, step, tokens = load_model(path, device)
    print(f"\n{'='*74}\n{os.path.basename(path)}  —  step {step:,}, "
          f"{tokens/1e9:.2f}B tokens, {model.n_params()/1e6:.1f}M params"
          f"\n{'='*74}", flush=True)

    print("  [1/3] bits per byte", flush=True)
    sv = SliceVal(args.eval_dir, tok, cfg.seq_len, device,
                  max_chars=args.bpb_chars)
    bpb = sv.report(model, autocast, batch=args.batch)
    model.eval()
    for k in sorted(bpb):
        print(f"        {k:16s} {bpb[k]:.4f}")

    res = {"checkpoint": os.path.basename(path), "step": step,
           "tokens": tokens, "params": model.n_params(),
           "params_non_embedding": model.n_params(embedding=False),
           "bpb": bpb, "bpb_chars_per_slice": args.bpb_chars}

    st = os.path.join(args.eval_dir, "statute_id.json")
    if os.path.exists(st) and not args.bpb_only:
        print("  [2/3] statute identification (4-way)", flush=True)
        res["statute_id"] = task_statute_id(model, cfg, device, autocast, tok,
                                            st, args.limit)
        a = res["statute_id"]["accuracy"]
        print(f"        sum {a['sum']:.1%}   mean {a['mean']:.1%}   "
              f"byte {a['byte']:.1%}   (random 25.0%, longest "
              f"{res['statute_id']['longest_choice_baseline']:.1%})")

    oc = os.path.join(args.eval_dir, "outcome_prediction.json")
    if os.path.exists(oc) and not args.bpb_only:
        print("  [3/3] outcome prediction (binary)", flush=True)
        res["outcome"] = task_outcome(model, cfg, device, autocast, tok, oc,
                                      args.limit)
        r, c = res["outcome"]["raw"], res["outcome"]["calibrated"]
        print(f"        raw        {r['accuracy']:.1%}  "
              f"(accept {r['recall_accept']:.1%} / reject "
              f"{r['recall_reject']:.1%}, predicts accept "
              f"{r['predicted_accept_frac']:.1%} of the time)")
        print(f"        calibrated {c['accuracy']:.1%}  "
              f"(accept {c['recall_accept']:.1%} / reject "
              f"{c['recall_reject']:.1%})   majority baseline "
              f"{res['outcome']['majority_baseline']:.1%}")

    res["seconds"] = round(time.time() - t0, 1)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return res


def compare(results):
    """Print the delta table. This is where forgetting shows up."""
    if len(results) < 2:
        return
    slices = sorted(results[0]["bpb"])
    w = max(len(r["checkpoint"]) for r in results)
    print(f"\n{'='*74}\nCOMPARISON — bits per byte, lower is better\n{'='*74}")
    print(f"  {'checkpoint':{w}s} " + " ".join(f"{s:>14s}" for s in slices))
    base = results[0]
    for r in results:
        cells = []
        for s in slices:
            v = r["bpb"].get(s, float("nan"))
            d = v - base["bpb"].get(s, v)
            cells.append(f"{v:8.4f}{'':>6s}" if r is base
                         else f"{v:8.4f} {d:+6.4f}")
        print(f"  {r['checkpoint']:{w}s} " + " ".join(f"{c:>14s}" for c in cells))
    print("\n  A positive delta on `general` or `global_legal` alongside a "
          "negative one on\n  `statutes` or `indian_legal` is the anneal "
          "trading breadth for specialism.\n  Small is expected; large is "
          "catastrophic forgetting and is worth acting on.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", action="append", required=True,
                   help="checkpoint to score; repeat to compare several")
    p.add_argument("--tokenizer", default="data/tokenizer/bpe_32768.json")
    p.add_argument("--eval-dir", default="data/eval2")
    p.add_argument("--out", default="data/eval_report.json")
    p.add_argument("--bpb-chars", type=int, default=4_000_000,
                   help="characters per slice for BPB; train.py uses 500k for "
                        "speed, evaluation should use more")
    p.add_argument("--limit", type=int, default=None,
                   help="cap items per downstream task (smoke tests)")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--bpb-only", action="store_true")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    autocast = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if device == "cuda"
                else torch.autocast(device_type="cpu", dtype=torch.bfloat16))
    print(f"device {device}  tokenizer {args.tokenizer} "
          f"(vocab {tok.get_vocab_size():,})  eval {args.eval_dir}")

    paths = []
    for c in args.ckpt:
        hits = sorted(glob.glob(c))
        if not hits:
            sys.exit(f"no checkpoint matches {c}")
        paths.extend(hits)

    results = [evaluate_one(pth, args, tok, device, autocast) for pth in paths]
    compare(results)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump({"tokenizer": args.tokenizer, "eval_dir": args.eval_dir,
               "device": device, "results": results},
              io.open(args.out, "w", encoding="utf-8"), indent=1)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
