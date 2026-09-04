#!/usr/bin/env python3
"""
benchmark_external.py — score off-the-shelf models on OUR held-out sets.

    python benchmark_external.py --models HuggingFaceTB/SmolLM2-360M Qwen/Qwen2.5-0.5B \
        --eval-dir data/eval2 --out data/benchmark.json

    # then compare against ours
    python evaluate.py --ckpt ckpt/final.pt --tokenizer .../bpe_32768_v2.json

THIS IS ONLY POSSIBLE BECAUSE THE METRIC IS BITS PER BYTE. Perplexity is per
TOKEN, so a model whose tokenizer compresses better scores better while
predicting exactly the same text — and ours is a custom 32K BPE trained on this
corpus, which would flatter it against anything else. Dividing the same total
negative log-likelihood by UTF-8 BYTES gives every model an identical
denominator, and that is the whole reason the number is worth quoting.

    BPB = (sum NLL in nats / ln 2) / bytes of the same text

THREE THINGS ARE HELD FIXED so the comparison means something.

  SAME TEXT. Every model sees the identical held-out documents in the identical
  order, capped at the same character count per slice.

  SAME CONTEXT WINDOW. BPB falls as context grows, so a 2048-context model
  evaluated at 2048 against ours at 1024 would win on window size rather than
  on modelling. Everything is scored at --seq-len, default 1024, which is what
  ours was trained at. Longer-context models are therefore handicapped to our
  window; that is the conservative direction and it is stated rather than hidden.

  SAME BYTE ACCOUNTING. Bytes are counted for the tokens actually scored, so
  dropping a ragged tail cannot inflate anyone's score.

CONTAMINATION CUTS AGAINST US, NOT FOR US. Our corpus was decontaminated
against these eval sets: 13-gram Bloom filtering removed 415,481 documents, and
the packer asserts no held-out document reached a shard. The comparison models
have no such guarantee — pile-of-law, Indian Kanoon scrapes and CommonCrawl are
all plausible in their pretraining, and several of these eval documents are
public. So an external model may have literally seen this text. Any margin we
show is therefore a lower bound on the real one, and any margin they show may
be memorisation. State this whenever the numbers are quoted.

ENCODER MODELS CANNOT BE SCORED HERE. law-ai/InLegalBERT and similar are
masked language models: they have no left-to-right factorisation, so there is
no next-token likelihood to accumulate and no comparable BPB. Excluded by
design, not by oversight.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def load_slices(eval_dir, max_chars):
    """The same documents, in the same order, for every model."""
    import glob
    out = {}
    for f in sorted(glob.glob(os.path.join(eval_dir, "ppl_*.json"))):
        name = os.path.basename(f)[4:-5]
        docs = json.load(io.open(f, encoding="utf-8"))
        texts, chars = [], 0
        for d in docs:
            t = d.get("text") if isinstance(d, dict) else d
            if not t:
                continue
            texts.append(t)
            chars += len(t)
            if chars >= max_chars:
                break
        out[name] = texts
    return out


@torch.no_grad()
def bpb_for(model, tok, texts, seq_len, device, eos_id, batch=4):
    """Bits per byte over one slice, windowed at seq_len.

    Mirrors train.SliceVal exactly: concatenate the documents separated by the
    model's own end-of-text token, cut into seq_len+1 windows, sum the NLL of
    the shifted targets, divide by the UTF-8 bytes of the tokens actually
    scored.
    """
    ids, nbytes = [], 0
    for t in texts:
        ids.extend(tok(t, add_special_tokens=False)["input_ids"])
        if eos_id is not None:
            ids.append(eos_id)
        nbytes += len(t.encode("utf-8"))
    step = seq_len + 1
    n = len(ids) // step
    if n == 0:
        return None, 0, 0
    used = n * step / max(1, len(ids))
    arr = torch.tensor(ids[:n * step], dtype=torch.long).view(n, step)

    total = 0.0
    for i in range(0, n, batch):
        w = arr[i:i + batch].to(device)
        x, y = w[:, :-1], w[:, 1:]
        with torch.autocast(device_type=device.split(":")[0],
                            dtype=torch.bfloat16):
            logits = model(x).logits
        total += F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(),
                                 y.reshape(-1), reduction="sum").item()
    return total / math.log(2) / max(1.0, nbytes * used), n, int(nbytes * used)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--eval-dir", default=os.path.join("data", "eval2"))
    ap.add_argument("--out", default=os.path.join("data", "benchmark.json"))
    ap.add_argument("--max-chars", type=int, default=1_000_000,
                    help="per slice; more is slower and barely moves the number")
    ap.add_argument("--seq-len", type=int, default=1024,
                    help="context for EVERY model, so window size is not a "
                         "confound. Ours was trained at 1024.")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    dev = a.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    slices = load_slices(a.eval_dir, a.max_chars)
    # REFUSE TO RUN ON NOTHING. An unset $TEAM turned --eval-dir into "/eval2",
    # which matched no files, and the script then loaded five models and scored
    # zero bytes with each before failing on the output path. Silence for the
    # whole of that is worse than an error on the first line.
    if not slices or not any(slices.values()):
        sys.exit(f"no ppl_*.json found under {a.eval_dir!r} — check the path "
                 f"(an unset shell variable is the usual cause)")
    print(f"device {dev}  context {a.seq_len}  slices: "
          + ", ".join(f"{k} ({len(v)} docs)" for k, v in slices.items()))
    # Fail on the output path now, not after an hour of GPU work.
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    with io.open(a.out, "w", encoding="utf-8") as fh:
        fh.write("{}")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    results = {}
    for name in a.models:
        print(f"\n{'='*70}\n{name}\n{'='*70}", flush=True)
        t0 = time.time()
        try:
            tok = AutoTokenizer.from_pretrained(name)
            model = AutoModelForCausalLM.from_pretrained(
                name, dtype=torch.bfloat16).to(dev).eval()
        except Exception as e:
            print(f"  SKIP: {type(e).__name__}: {str(e)[:140]}")
            continue
        npar = sum(p.numel() for p in model.parameters())
        eos = tok.eos_token_id
        print(f"  {npar/1e6:.0f}M params, vocab {len(tok):,}, eos={eos}")
        row = {"params": npar, "vocab": len(tok), "bpb": {}}
        for sl, texts in slices.items():
            b, nwin, nb = bpb_for(model, tok, texts, a.seq_len, dev, eos,
                                  a.batch)
            row["bpb"][sl] = b
            print(f"    {sl:16s} {b:.4f}   ({nwin} windows, {nb/1e6:.1f} MB)",
                  flush=True)
        row["seconds"] = round(time.time() - t0, 1)
        results[name] = row
        del model
        if dev.startswith("cuda"):
            torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"context": a.seq_len, "max_chars": a.max_chars,
               "eval_dir": a.eval_dir, "results": results},
              io.open(a.out, "w", encoding="utf-8"), indent=1)

    if results:
        sl = sorted(next(iter(results.values()))["bpb"])
        w = max(len(k) for k in results)
        print(f"\n{'='*70}\nBITS PER BYTE at context {a.seq_len} "
              f"(lower is better)\n{'='*70}")
        print(f"  {'model':{w}s} {'params':>8s} " + " ".join(f"{s:>13s}" for s in sl))
        for k, v in sorted(results.items(), key=lambda x: -x[1]["params"]):
            cells = " ".join(f"{v['bpb'][s]:13.4f}" if v['bpb'][s] else
                             f"{'--':>13s}" for s in sl)
            print(f"  {k:{w}s} {v['params']/1e6:7.0f}M {cells}")
        print("\n  Ours is not in this table — run evaluate.py and add it by hand,\n"
              "  and read the contamination note at the top of this file before\n"
              "  quoting any margin.")
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
