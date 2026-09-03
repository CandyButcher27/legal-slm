#!/usr/bin/env python3
"""
sample_packing.py — dump N packing inputs beside the exact tokens they produce.

    python sample_packing.py                       # 100 samples -> data/packing_samples.json
    python sample_packing.py --n 20 --out x.json

Stage 5.11 turns a corpus row into a run of uint16 token ids and then throws the
row away. Once 12B tokens are in shards there is no way to look at a document
again, so this writes the correspondence down while both halves still exist:
for each sampled document, the input record as `pack_corpus` sees it, and the
output token ids as `pack_corpus` would emit them.

IT CALLS THE REAL FUNCTIONS. `prefix_tokens`, `weight_of`, `is_anneal` and
`repeats` are imported from pack_corpus rather than reimplemented, so this file
cannot drift from what actually gets packed — if the packer changes, so does
the sample. Re-run it after any change to the packer and diff the output.

EVERY SAMPLE IS ROUND-TRIP CHECKED. `roundtrip_exact` records whether decoding
the emitted ids reproduces prefix + text + eot character for character. A false
there means the tokenizer is lossy on that document, which would be invisible
in the shards themselves.

The sample is stratified across all sources rather than taken from the head of
the interleave, because the first shard is dominated by whichever sources have
the longest rows and is not representative of the corpus.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys

import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from pack_corpus import (SEED, decade_tag, is_anneal, prefix_tokens,  # noqa: E402
                         repeats, weight_of)

COLS = ["uid", "id", "text", "slice", "source", "jurisdiction",
        "doc_type", "law_era", "year", "court_level"]

# Beyond this the full id list stops being readable and starts being a blob;
# the true counts are still recorded, and head/tail are kept.
FULL_IF_TOKENS_UNDER = 3000
HEAD_IDS, TAIL_IDS = 256, 64


def collect(src, per_file, rnd, extra_cols):
    """Reservoir-sample rows from every source file."""
    out = []
    files = sorted(f for f in os.listdir(src) if f.endswith(".parquet"))
    for base in files:
        pf = pq.ParquetFile(os.path.join(src, base))
        have = set(pf.schema_arrow.names)
        cols = [c for c in COLS + extra_cols if c in have]
        keep, n = [], 0
        for b in pf.iter_batches(batch_size=2000, columns=cols):
            for r in b.to_pylist():
                if not r.get("text"):
                    continue
                n += 1
                if len(keep) < per_file:
                    keep.append(r)
                else:
                    j = rnd.randrange(n)
                    if j < per_file:
                        keep[j] = r
            if n >= 40000:          # enough for a fair sample; whole-file
                break               # scans over 23 files would cost minutes
        for r in keep:
            out.append((base, r))
    return out


def build(base, r, tok, cache, eot):
    prefix_ids = prefix_tokens(r, tok, cache)
    text_ids = tok.encode(r["text"]).ids
    ids = prefix_ids + text_ids + [eot]

    prefix_str = tok.decode(prefix_ids, skip_special_tokens=False)
    want = prefix_str + r["text"] + "<|endoftext|>"
    got = tok.decode(ids, skip_special_tokens=False)

    w = weight_of(r)
    k = repeats(r["uid"], w)
    text = r["text"]

    sample = {
        "input": {
            "file": base,
            "uid": r.get("uid"),
            "id": r.get("id"),
            "source": r.get("source"),
            "slice": r.get("slice"),
            "jurisdiction": r.get("jurisdiction"),
            "doc_type": r.get("doc_type"),
            "court_level": r.get("court_level"),
            "law_era": r.get("law_era"),
            "year": r.get("year"),
            "bns_annotated": r.get("bns_annotated"),
            "text_chars": len(text),
            "text_bytes": len(text.encode("utf-8")),
        },
        "packing_decisions": {
            "decade_tag": decade_tag(r.get("year")),
            "weight": w,
            "repeats_emitted": k,
            "in_anneal_pool": bool(is_anneal(r)),
            "why_weight": _why(r, w),
        },
        "output": {
            "prefix_string": prefix_str,
            "prefix_ids": prefix_ids,
            "eot_id": eot,
            "n_prefix_tokens": len(prefix_ids),
            "n_text_tokens": len(text_ids),
            "n_total_tokens": len(ids),
            "bytes_per_token": round(len(text.encode("utf-8")) /
                                     max(1, len(text_ids)), 3),
            "roundtrip_exact": got == want,
        },
    }
    if len(ids) <= FULL_IF_TOKENS_UNDER:
        sample["input"]["text"] = text
        sample["output"]["token_ids"] = ids
        sample["output"]["truncated_in_this_file"] = False
    else:
        sample["input"]["text_head"] = text[:1500]
        sample["input"]["text_tail"] = text[-500:]
        sample["output"]["token_ids_head"] = ids[:HEAD_IDS]
        sample["output"]["token_ids_tail"] = ids[-TAIL_IDS:]
        sample["output"]["truncated_in_this_file"] = True
    return sample


def _why(r, w):
    dt, sl = r.get("doc_type"), r.get("slice")
    lvl, yr = r.get("court_level"), r.get("year") or 0
    jur = (r.get("jurisdiction") or "").lower()[:2]
    if dt == "statute" and sl == "statutes":
        return "statute in the statutes slice: 3.0x, highest value per token"
    if jur != "in":
        return f"jurisdiction {jur or 'unset'!r} is not IN: court weights do not apply"
    if lvl == "supreme":
        return ("Indian Supreme Court, " +
                ("2015 or later: 3.0x" if yr >= 2015 else "pre-2015: 2.0x"))
    if lvl == "high" and yr >= 2015:
        return "Indian High Court, 2015 or later: 1.5x"
    return "no upsampling rule matched: 1.0x"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join("data", "augmented"))
    ap.add_argument("--tokenizer",
                    default=os.path.join("data", "tokenizer", "bpe_32768.json"))
    ap.add_argument("--out", default=os.path.join("data", "packing_samples.json"))
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    eot = tok.token_to_id("<|endoftext|>")
    assert eot is not None, "tokenizer has no <|endoftext|>"

    rnd = random.Random(SEED)
    nfiles = len([f for f in os.listdir(a.src) if f.endswith(".parquet")])
    per_file = max(2, a.n // max(1, nfiles) + 2)
    pool = collect(a.src, per_file, rnd, ["bns_annotated"])
    print(f"{len(pool):,} candidates from {nfiles} sources")

    # Round-robin by source so no single file dominates the 100, then keep a
    # deliberate quota of the rarer, more interesting kinds.
    by_file = {}
    for base, r in pool:
        by_file.setdefault(base, []).append(r)
    for v in by_file.values():
        rnd.shuffle(v)

    picked, seen = [], set()

    def take(r, base):
        if r["uid"] in seen:
            return False
        seen.add(r["uid"])
        picked.append((base, r))
        return True

    quotas = [("bns-annotated", lambda r: r.get("bns_annotated"), 8),
              ("statutes", lambda r: r.get("slice") == "statutes", 8),
              ("posttrain", lambda r: r.get("slice") == "posttrain", 5),
              ("indian supreme", lambda r: (r.get("court_level") == "supreme"
                                            and (r.get("jurisdiction") or "").lower()[:2] == "in"), 6)]
    for name, pred, want in quotas:
        got = 0
        for base, rows in by_file.items():
            for r in rows:
                if got >= want:
                    break
                if pred(r) and take(r, base):
                    got += 1
        print(f"  quota {name:16s} {got}/{want}")

    keys = list(by_file)
    i = 0
    while len(picked) < a.n and any(by_file[k] for k in keys):
        rows = by_file[keys[i % len(keys)]]
        i += 1
        if rows:
            take(rows.pop(), keys[(i - 1) % len(keys)])
    picked = picked[:a.n]

    cache = {}
    samples = [build(base, r, tok, cache, eot) for base, r in picked]

    bad = [s["input"]["uid"] for s in samples if not s["output"]["roundtrip_exact"]]
    tot_tok = sum(s["output"]["n_total_tokens"] for s in samples)
    doc = {
        "what_this_is": ("100 corpus documents beside the exact token ids stage "
                         "5.11 emits for them. Produced by calling pack_corpus's "
                         "own prefix_tokens / weight_of / is_anneal / repeats."),
        "format": ("Each document is packed as a 5-token structural prefix, then "
                   "the text, then <|endoftext|>. Documents are concatenated into "
                   "a flat uint16 stream; a 1024-token training window that starts "
                   "mid-document therefore carries no prefix."),
        "source": a.src,
        "tokenizer": a.tokenizer,
        "vocab": tok.get_vocab_size(),
        "eot_id": eot,
        "special_tokens": sorted(
            (i, s) for s, i in tok.get_vocab().items() if s.startswith("<|")),
        "n_samples": len(samples),
        "roundtrip_exact_all": not bad,
        "roundtrip_failures": bad,
        "total_output_tokens": tot_tok,
        "mean_tokens_per_document": round(tot_tok / max(1, len(samples)), 1),
        "note_on_truncation": (f"Documents over {FULL_IF_TOKENS_UNDER} tokens have "
                               f"text_head/text_tail and token_ids_head/tail "
                               f"instead of the full lists; n_total_tokens is "
                               f"always the true count."),
        "samples": samples,
    }
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(doc, io.open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\nwrote {a.out}  ({os.path.getsize(a.out)/1e6:.1f} MB)")
    print(f"  {len(samples)} samples, {tot_tok:,} output tokens, "
          f"round-trip exact on {len(samples)-len(bad)}/{len(samples)}")
    if bad:
        print(f"  ROUND-TRIP FAILED on {len(bad)}: {bad[:5]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
