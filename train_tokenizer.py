#!/usr/bin/env python3
"""
train_tokenizer.py — stage 5.10, train and compare candidate tokenizers.

Trains byte-level BPE at 16K and 32K on a stratified sample of the enriched
corpus, then measures which one actually costs less compute for our text.

THE DECISION RULE. Vocabulary is not free: with tied embeddings at d_model=1024
a 16K vocab costs 16.8M parameters and 32K costs 33.6M, against a 302M
transformer body. So 32K raises FLOPs per token by 5.3%, and

    32K wins if and only if it emits more than 5.0% fewer tokens on our text.

That is a falsifiable criterion, and it is why this script exists rather than
defaulting to 32K because it is conventional.

MUST RUN AFTER DEDUPLICATION. India Code is 92.8% duplicate by character and
the High Court set 34.5%. Trained on pre-dedup text, BPE merges would be
dominated by whatever repeats most — Income-tax Act s.10 appears 2,241 times —
and the vocabulary would be optimised for one section of one Act.

WHAT IS NOT TESTED HERE. The tokenizer research summary proposes four variants;
this covers A (16K) and B (32K). Variant C (32K SentencePiece) needs a
different library and pipeline, and variant D (legal multi-word) needs the
whitespace pre-tokenizer disabled so merges can span spaces, which changes
decoding behaviour and is untested. Neither belongs on a one-shot 20-hour
training run. They are the genuine research contribution and are better
measured against this run as a baseline.

STRUCTURAL TOKENS. Reserved for the fields that are actually populated:
jurisdiction, doc_type, court_level and law_era are set on every document;
`court` itself has ~25 sparse values and stays metadata; `year` is 0% on every
global source, so it is emitted as a decade bucket rather than an exact year.

    python run_stage.py 5.10 train_tokenizer.py -- --src data/enriched
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SRC = r"D:\SLM++\data\enriched"
OUT = r"D:\SLM++\data\tokenizer"
REPORT = r"D:\SLM++\data\tokenizer_report.json"

D_MODEL = 1024
BODY_PARAMS = 12 * 24 * D_MODEL * D_MODEL      # 302M, d=1024 L=24

SPECIAL = (
    ["<|endoftext|>", "<|pad|>"]
    + [f"<|jur:{j}|>" for j in ("in", "us", "au", "ca", "eu", "uk", "wo", "xx")]
    + [f"<|doc:{d}|>" for d in ("judgment", "statute", "bill", "contract",
                                "commentary", "instruction", "web")]
    + [f"<|court:{c}|>" for c in ("supreme", "high", "district",
                                "tribunal", "foreign", "unknown", "na")]
    # `both` and `wo` were missing from the first build and the packer emitted
    # them anyway, fragmenting 693 documents' prefixes into seven text tokens
    # each. The tag vocabulary is closed, so anything enrich_court can write
    # must be reserved here; pack_corpus now refuses to start otherwise.
    + [f"<|era:{e}|>" for e in ("ipc", "bns", "both", "na")]
    + [f"<|decade:{d}|>" for d in ("pre1950", "1950", "1960", "1970", "1980",
                                   "1990", "2000", "2010", "2020", "unk")]
)

# Held-out probes: the things the research summary says to judge on.
CITATIONS = ["Section 302 IPC", "Section 103 BNS", "AIR 1973 SC 1461",
             "(2019) 4 SCC 1", "Criminal Appeal No. 1234 of 2005",
             "W.P.(C) No. 373 of 1996", "2021 SCC OnLine SC 456"]
PHRASES = ["Supreme Court of India", "High Court of Judicature at Bombay",
           "with respect to", "subject to the provisions of this Act",
           "learned counsel for the petitioner", "beyond reasonable doubt",
           "the impugned judgment and order dated",
           "writ petition is disposed of with the aforesaid directions"]


def sample_texts(src, per_slice_mb, seed=20260902):
    """Stratified sample: cap each slice, so a big source cannot dominate."""
    rnd = random.Random(seed)
    budget = defaultdict(lambda: per_slice_mb * 1_000_000)
    train, held = defaultdict(list), defaultdict(list)
    for f in sorted(glob.glob(os.path.join(src, "*.parquet"))):
        for b in pq.ParquetFile(f).iter_batches(batch_size=500,
                                                columns=["text", "slice"]):
            for r in b.to_pylist():
                sl = r["slice"]
                if sl.endswith(("QUARANTINE", "MASKED")):
                    continue
                if budget[sl] <= 0:
                    continue
                t = r["text"]
                budget[sl] -= len(t)
                (held if rnd.random() < 0.02 else train)[sl].append(t)
    return train, held


def train_one(texts, vocab_size, path):
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIAL,
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                             show_progress=False)
    tok.train_from_iterator(texts, trainer=tr)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tok.save(path)
    return tok


def measure(tok, held):
    """Tokens, words and bytes per slice on held-out text."""
    out = {}
    for sl, docs in sorted(held.items()):
        if not docs:
            continue
        nt = nw = nb = 0
        for t in docs:
            nt += len(tok.encode(t).ids)
            nw += len(t.split())
            nb += len(t.encode("utf-8"))
        out[sl] = dict(docs=len(docs), tokens=nt, words=nw, bytes=nb,
                       tok_per_word=nt / max(1, nw),
                       bytes_per_tok=nb / max(1, nt))
    return out


def probe(tok, items):
    return {s: len(tok.encode(s).ids) for s in items}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--per-slice-mb", type=int, default=120,
                    help="sampling budget per slice, in MB of text")
    ap.add_argument("--vocabs", default="16384,32768")
    a = ap.parse_args()

    if not glob.glob(os.path.join(a.src, "*.parquet")):
        print(f"no parquet in {a.src} — has stage 5.7 finished?")
        return 1

    print(f"[1/4] sampling up to {a.per_slice_mb} MB per slice from {a.src}")
    train, held = sample_texts(a.src, a.per_slice_mb)
    for sl in sorted(train):
        mb = sum(len(t) for t in train[sl]) / 1e6
        print(f"    {sl:22s}{len(train[sl]):>9,} docs  {mb:7.1f} MB  "
              f"held {len(held[sl]):,}")
    flat = [t for sl in train for t in train[sl]]
    print(f"    total {len(flat):,} documents, "
          f"{sum(len(t) for t in flat)/1e6:.0f} MB")

    vocabs = [int(v) for v in a.vocabs.split(",")]
    results = {}
    for V in vocabs:
        print(f"\n[2/4] training byte-level BPE, vocab {V:,} "
              f"({len(SPECIAL)} reserved structural tokens)", flush=True)
        path = os.path.join(a.out, f"bpe_{V}.json")
        tok = train_one(flat, V, path)
        print(f"    saved -> {path}")
        print(f"[3/4] measuring vocab {V:,} on held-out text", flush=True)
        results[V] = dict(per_slice=measure(tok, held),
                          citations=probe(tok, CITATIONS),
                          phrases=probe(tok, PHRASES),
                          path=path)

    print(f"\n[4/4] comparison")
    print(f"\n  {'slice':22s}" + "".join(f"{'V='+str(V):>22s}" for V in vocabs))
    print(f"  {'':22s}" + "".join(f"{'tok/word':>11}{'B/tok':>11}" for _ in vocabs))
    all_slices = sorted({s for V in vocabs for s in results[V]["per_slice"]})
    for sl in all_slices:
        line = f"  {sl:22s}"
        for V in vocabs:
            d = results[V]["per_slice"].get(sl)
            line += (f"{d['tok_per_word']:>11.3f}{d['bytes_per_tok']:>11.2f}"
                     if d else f"{'-':>11}{'-':>11}")
        print(line)

    if len(vocabs) == 2:
        lo, hi = min(vocabs), max(vocabs)
        tl = sum(d["tokens"] for d in results[lo]["per_slice"].values())
        th = sum(d["tokens"] for d in results[hi]["per_slice"].values())
        p_lo = BODY_PARAMS + lo * D_MODEL
        p_hi = BODY_PARAMS + hi * D_MODEL
        cost = p_hi / p_lo - 1
        saving = 1 - th / max(1, tl)
        print(f"\n  parameters   V={lo:,}: {p_lo/1e6:.0f}M      "
              f"V={hi:,}: {p_hi/1e6:.0f}M")
        print(f"  V={hi:,} costs {100*cost:+.1f}% compute per token")
        print(f"  V={hi:,} emits {100*saving:+.1f}% fewer tokens on the same text")
        verdict = (f"V={hi:,} WINS by {100*(saving-cost):.1f}% net"
                   if saving > cost else
                   f"V={lo:,} WINS: the {100*saving:.1f}% token saving does not "
                   f"cover the {100*cost:.1f}% parameter cost")
        print(f"\n  ==> {verdict}")
        # total compute is proportional to params x tokens
        print(f"  relative total compute   V={lo:,}: 1.000   "
              f"V={hi:,}: {(p_hi/p_lo)*(th/max(1,tl)):.3f}")
        results["verdict"] = verdict

    print(f"\n  citation efficiency (tokens per citation)")
    for s in CITATIONS:
        print(f"    {s:44s}" + "".join(f"{results[V]['citations'][s]:>8}" for V in vocabs))
    print(f"\n  legal phrase efficiency (tokens per phrase)")
    for s in PHRASES:
        print(f"    {s[:44]:44s}" + "".join(f"{results[V]['phrases'][s]:>8}" for V in vocabs))

    json.dump({str(k): v for k, v in results.items()},
              open(REPORT, "w", encoding="utf-8"), indent=1)
    print(f"\n  report -> {REPORT}")
    print("  Freeze the winner before packing: after packing the tokenizer "
          "cannot change without retraining.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
