#!/usr/bin/env python3
"""Pack a small Round-2 OVERLAY that appends to the existing 12B shard set.

WHY AN OVERLAY RATHER THAN A RE-PACK
------------------------------------
Weights are realised only as repetition at pack time -- there is no sampler at
train time -- so changing the Round-2 mix normally means re-packing. It cannot
be done in the time available: `data/augmented2`, `data/dedup` and `data/clean`
are all empty, so a re-pack would first have to re-run filter, dedup, eval
carve, decontamination and augmentation over 8.9M rows, and the 12B pack alone
took 177 minutes.

`train.py` makes the overlay legitimate rather than a workaround:

    298:  self.files = sorted(glob.glob(os.path.join(path, "*.bin")))
    850:  "It is also a fraction of the CURRENT shard set,
     851:  so appending new shards moves what that fraction points at."
    972:  "the anneal shards are reached during the WSD decay"

Shards are read in CURRICULUM ORDER from a sorted glob, and appending was
anticipated. Shards numbered above the existing set therefore land at the end
of the stream, which is exactly where the WSD decay reads -- the anneal
position, for free. `--start-index` must be set past the last existing shard or
the overlay would sort into the middle of the run and be read at full LR.

WHAT GOES IN, AND WHAT DELIBERATELY DOES NOT
--------------------------------------------
Real text only. A4 v4 -- 17k grammatically perfect generated assertions -- cost
12.3 points on extraction and moved scenario by nothing, so generated legal
claims are not repeated here at weight. The overlay is:

  format_v2     the format-teaching items (v2: de-templated legal half), whose gold answers are each verified
                by the scorer that grades them
  bare Acts     BNS / BNSS / BSA section text, and the repealed IPC / CrPC /
                Evidence sections, all extracted not generated

EVERY DOCUMENT IS FOLLOWED BY <|endoftext|>, which is the same fix the SFT path
needed for a different reason: 36 of 36 base-model generations ran to --max-new
without ever emitting it, because pretraining had only ever shown eot after
LONG documents. A few thousand short documents that end cleanly teach "the
answer is complete" where 12B tokens of judgments taught "a long document
ended".

Usage:
    python pack_overlay.py --start-index 121 --out data/r2/overlay
"""
import argparse, glob, io, json, os, sys

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pack_corpus as PC        # prefix_tokens/repeats/ShardWriter, not reimplemented

# Tags per source family. These must each encode to EXACTLY five reserved ids;
# the check below is not optional -- `<|era:both|>` once degraded into seven
# ordinary text tokens across 693 documents and was invisible in the shards.
TAGS_FORMAT = {"jurisdiction": "in", "doc_type": "commentary",
               "court_level": "na", "law_era": "bns", "year": 2023}
TAGS_STATUTE = {"jurisdiction": "in", "doc_type": "statute",
                "court_level": "na", "law_era": "bns", "year": 2023}
TAGS_REPEALED = dict(TAGS_STATUTE, law_era="ipc")

# In-force codes carry more weight than repealed ones: the model must answer
# with current law. The repealed codes are present so the mapping questions
# have a grounded ancestor, not so the model reproduces them as current.
PLAN = [
    ("format_v2", "jsonl",   "data/r2/format_v2.jsonl",        TAGS_FORMAT,   30.0),
    ("bns",       "parquet", "data/r2/clean/bns__sections.parquet",  TAGS_STATUTE,  12.0),
    ("bnss",      "parquet", "data/r2/clean/bnss__sections.parquet", TAGS_STATUTE,  12.0),
    ("bsa",       "parquet", "data/r2/clean/bsa__sections.parquet",  TAGS_STATUTE,  12.0),
    ("ipc",       "parquet", "data/r2/clean/ipc__sections.parquet",  TAGS_REPEALED,  4.0),
    ("crpc",      "parquet", "data/r2/clean/crpc__sections.parquet", TAGS_REPEALED,  4.0),
    ("evid",      "parquet", "data/r2/clean/evid__sections.parquet", TAGS_REPEALED,  4.0),
]


def rows_from(kind, path, tags):
    """Yield (doc_id, text) with the tag fields attached."""
    if kind == "jsonl":
        for i, line in enumerate(io.open(path, encoding="utf-8")):
            r = json.loads(line)
            yield dict(tags, _id="%s:%d" % (os.path.basename(path), i),
                       text=r["text"])
    else:
        t = pq.read_table(path, columns=["id", "text"]).to_pylist()
        for r in t:
            if r["text"] and r["text"].strip():
                yield dict(tags, _id=str(r["id"]), text=r["text"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("data", "r2", "overlay"))
    ap.add_argument("--tokenizer",
                    default=os.path.join("data", "base", "tokenizer_v2",
                                         "bpe_32768_v2.json"))
    ap.add_argument("--start-index", type=int, required=True,
                    help="first shard number. MUST be past the last shard of "
                         "the existing set, or the overlay sorts into the "
                         "middle of the run and is read at full LR.")
    ap.add_argument("--shard-tokens", type=int, default=50_000_000)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    tok = Tokenizer.from_file(a.tokenizer)
    eot = tok.token_to_id("<|endoftext|>")
    if eot is None:
        raise SystemExit("tokenizer has no <|endoftext|>")

    # ---------------------------------------------------- tag validation
    # Done BEFORE any packing, because a fragmented tag is invisible once it is
    # in a .bin and cannot be emitted cleanly at inference either.
    cache = {}
    print("  tag check")
    for name, _, _, tags, _ in PLAN:
        ids = PC.prefix_tokens(tags, tok, cache)
        ok = len(ids) == 5
        print("    %-10s %-38s %d ids  %s"
              % (name, tok.decode(ids), len(ids), "ok" if ok else "SPLIT"))
        if not ok:
            raise SystemExit(
                "tag for %s is not five reserved ids. Packing it would write a "
                "control token as ordinary prose -- the <|era:both|> defect. "
                "Reserve it in train_tokenizer.SPECIAL first." % name)

    # ------------------------------------------------------------- pack
    w = PC.ShardWriter(a.out, a.shard_tokens, a.force)
    w.idx = a.start_index                      # append, never overwrite
    stats = {}
    for name, kind, path, tags, weight in PLAN:
        if not os.path.exists(path):
            print("    MISSING %s -- skipped" % path)
            continue
        n_doc = n_tok = 0
        batch, ids_batch = [], []
        for r in rows_from(kind, path, tags):
            batch.append(r)
            ids_batch.append(r["text"])
            if len(batch) >= 500:
                n_d, n_t = _emit(w, tok, batch, ids_batch, cache, eot, weight)
                n_doc += n_d; n_tok += n_t
                batch, ids_batch = [], []
        if batch:
            n_d, n_t = _emit(w, tok, batch, ids_batch, cache, eot, weight)
            n_doc += n_d; n_tok += n_t
        stats[name] = (n_doc, n_tok, weight)
        print("    %-10s %6d docs  x%-5.1f  %12s tokens"
              % (name, n_doc, weight, "{:,}".format(n_tok)))

    w.close()                                  # flush the tail shard

    man = {"generated": __import__("datetime").datetime.now().isoformat(),
           "start_index": a.start_index, "total_tokens": int(w.total),
           "shards": w.files,
           "sources": {k: {"docs": v[0], "tokens": v[1], "weight": v[2]}
                       for k, v in stats.items()}}
    with io.open(os.path.join(a.out, "overlay_manifest.json"), "w",
                 encoding="utf-8") as fh:
        json.dump(man, fh, indent=2)

    print("\n  %s tokens in %d shard(s), numbered from %04d"
          % ("{:,}".format(w.total), len(w.files), a.start_index))
    print("  wrote %s" % os.path.join(a.out, "overlay_manifest.json"))
    return 0


def _emit(w, tok, batch, texts, cache, eot, weight):
    """Encode a batch and write each document `repeats()` times.

    Batched because per-document encode() measured 0.138M tok/s against
    0.402M for encode_batch -- the same 4x the 12B pack needed.
    """
    encs = tok.encode_batch(texts, add_special_tokens=False)
    n_doc = n_tok = 0
    for r, e in zip(batch, encs):
        pre = PC.prefix_tokens(r, tok, cache)
        ids = pre + e.ids + [eot]
        k = PC.repeats(r["_id"], weight)
        for _ in range(k):
            w.add(ids)
            n_tok += len(ids)
        n_doc += 1
    return n_doc, n_tok


if __name__ == "__main__":
    raise SystemExit(main())
