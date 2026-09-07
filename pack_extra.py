#!/usr/bin/env python3
"""
pack_extra.py — tokenise a JSONL item set into .bin shards.          [A6, add]

    python pack_extra.py --in data/r2/a4_v2.jsonl \
        --tokenizer data/base/tokenizer_v2/bpe_32768_v2.json \
        --out data/r2/shards_extra --repeats 4

WHY NOT pack_corpus.py

`pack_corpus` reads the full converted corpus, applies per-source weights,
interleaves by quota and writes 121 shards over three hours. None of that is
wanted here: this input is one small JSONL, already deduplicated by
construction, and the whole point is to ADD to an existing shard set without
repacking 12B tokens. train.py's loader globs `*.bin` and never reads
manifest.json, so a new file dropped into the shard directory is picked up
with no other change.

SHARD ORDER IS CURRICULUM ORDER. The loader walks the concatenated shards
linearly -- `base = progress * span` -- so where a shard sorts decides WHEN the
model sees it. Names default to `zz_extra_*.bin` so these sort last and land in
the final phase, which is where the Day 4 deck (and MiniCPM) puts the
highest-quality and instruction-shaped data. Pass --prefix to place them
elsewhere.

REPEATS ARE CAPPED, DELIBERATELY. The same deck's data-constrained slide puts
the value of a repeat at roughly that of fresh data up to about four epochs and
near zero by forty. Round 1 packed one file at 30x, which was well inside the
dead zone and cost real compute for no learning. --repeats defaults to 4 and
warns above it.

EVERY DOCUMENT CARRIES THE FIVE STRUCTURAL TAGS the model was trained with, and
they are verified to be single reserved ids before anything is written: a tag
the tokenizer never reserved fragments into seven ordinary text tokens and
stops being a control signal, which is invisible in the shards. That is the
same check pack_corpus.validate_tags() makes, for the same reason.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
from datetime import datetime

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# statute register, Indian jurisdiction, current era. `bare_act` and everything
# derived from it is statutory text; the Q&A forms are commentary about it, but
# they describe current law and belong in the same era.
TAGS = {
    "default": "<|jur:in|><|doc:statute|><|court:na|><|era:bns|><|decade:2020|>",
    "qa": "<|jur:in|><|doc:commentary|><|court:na|><|era:bns|><|decade:2020|>",
}
QA_KINDS = {"qa_offence_to_section", "qa_section_to_offence", "qa_punishment",
            "qa_offence_punishment", "qa_mapping", "qa_repealed",
            "qa_contrast", "qa_ancestor", "abstain_sentence", "abstain_served"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True, help="directory for the .bin files")
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--prefix", default="zz_extra_",
                    help="shard name prefix; decides WHERE in the curriculum "
                         "these land, because the loader walks shards in "
                         "sorted order")
    ap.add_argument("--shard-tokens", type=int, default=100_000_000)
    ap.add_argument("--seed", type=int, default=20260907)
    a = ap.parse_args()

    if a.repeats > 4:
        print(f"  WARNING: --repeats {a.repeats} is past the ~4-epoch point "
              f"where repeated data stops paying. Round 1 used 30x and it was "
              f"wasted compute.")

    import numpy as np
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(a.tokenizer)

    # a tag that is not a single reserved id silently becomes seven text tokens
    for name, tag in TAGS.items():
        ids = tk.encode(tag, add_special_tokens=False).ids
        parts = tag.count("<|")
        if len(ids) != parts:
            sys.exit(f"tag set '{name}' is not reserved: {tag!r} encodes to "
                     f"{len(ids)} ids for {parts} tags. Rebuild the tokenizer "
                     f"or fix the tags; a fragmented tag is not a control "
                     f"signal.")
    eot = tk.token_to_id("<|endoftext|>")
    print(f"  tags verified: {len(TAGS)} sets, each one id per tag; "
          f"eot={eot}")

    rows = [json.loads(l) for l in io.open(a.inp, encoding="utf-8")]
    texts = [TAGS["qa" if r["kind"] in QA_KINDS else "default"] + r["text"]
             for r in rows]
    enc = tk.encode_batch(texts, add_special_tokens=False)

    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    order = np.concatenate([rng.permutation(len(rows)) for _ in range(a.repeats)])

    buf, written, files, total = [], 0, [], 0
    def flush():
        nonlocal buf, written
        if not buf:
            return
        p = os.path.join(a.out, f"{a.prefix}{written:04d}.bin")
        np.asarray(buf, dtype=np.uint16).tofile(p)
        files.append((os.path.basename(p), len(buf)))
        print(f"    {os.path.basename(p)}  {len(buf):,} tokens")
        buf, written = [], written + 1

    for i in order:
        buf.extend(enc[i].ids)
        buf.append(eot)
        total += len(enc[i].ids) + 1
        if len(buf) >= a.shard_tokens:
            flush()
    flush()

    uniq = sum(len(e.ids) + 1 for e in enc)
    man = {"generated": datetime.now().isoformat(timespec="seconds"),
           "source": a.inp, "items": len(rows), "repeats": a.repeats,
           "unique_tokens": uniq, "packed_tokens": total, "shards": files,
           "note": ("dropped into an existing shard directory, these are "
                    "picked up by train.py's glob without a repack; the "
                    "prefix decides where in the curriculum they fall")}
    json.dump(man, io.open(os.path.join(a.out, "extra_manifest.json"), "w",
                           encoding="utf-8"), indent=1)
    print(f"\n  {len(rows):,} items, {uniq:,} unique tokens")
    print(f"  x{a.repeats} -> {total:,} packed tokens in {len(files)} shard(s)")
    print(f"  wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
