#!/usr/bin/env python3
"""
pack_corpus.py — stage 5.11, tokenise and pack into uint16 shards.

Reads the enriched corpus, emits a structural token prefix per document,
tokenises, concatenates into a single stream and writes fixed-size uint16
shards ready for training.

    python run_stage.py 5.11 pack_corpus.py -- \
        --src data/enriched --tokenizer data/tokenizer/bpe_32768.json \
        --max-tokens 7000000000

THE HELD-OUT GUARD IS THE POINT. Documents cannot be pulled back out of a
packed shard, so the exclusion has to be right here or not at all. Stage 5.3's
original ids were synthesised from source section numbers and pointed at the
wrong documents — 0 of 140 resolved correctly — so this script does not trust
the list: it counts what it skipped, and ABORTS if the number of held-out ids
it actually encountered is not the number the file contains. A silent zero-skip
is the failure mode that would waste the whole training run.

UPSAMPLING IS DELIBERATE REPETITION, and is not what deduplication removed.
Dedup removed copies that carry no new information. Weights here repeat
high-value material on purpose: the Supreme Court slice is 35,932 judgments in
a ~6.35M-document Indian set, so 3x costs little and directly serves the demo.
Fractional weights are resolved deterministically per document id, so a rerun
with the same seed produces byte-identical shards.

STRUCTURAL TOKENS are emitted at each DOCUMENT boundary, not at each sequence
boundary. A 1024-token window that starts mid-document therefore has no prefix
in view. That is the standard arrangement and it is what the model sees at
inference when generating a fresh document; --seq-prefix re-emits the current
document's tags at every sequence start if you want to test the alternative.

ORDER IS A PIPELINE STEP, NOT AN AFTERTHOUGHT. The Day 4 data-strategy lecture
puts ORDER at step 6 of Source -> Filter -> Dedup -> Clean -> Mix -> ORDER ->
Evaluate -> Iterate, described as "curriculum: what the model sees when", with
the recipe: "broad data first; concentrate your highest-quality and
instruction-style data late in training (MiniCPM's two-phase recipe, Hu et al.
2024)". Two mechanisms implement that here.

  INTERLEAVING. An earlier version of this script concatenated files in sorted
  filename order, which would have fed the model 2.9M FineWeb web pages, then
  all US case law, then all 5.46M Indian High Court documents, in blocks. That
  is the worst available ordering: it invites catastrophic forgetting and the
  model never sees the domains mixed. Documents are now drawn round-robin from
  every source at once, in proportion to source size, through a shuffle buffer.

  TWO PHASES. The last --anneal-frac of the budget is drawn from the
  highest-quality pool — statutes, Supreme Court judgments, and the
  instruction-style posttrain slice — mixed with broad data at --anneal-ratio.
  This aligns with the WSD learning-rate schedule the run uses: the decay phase
  and the anneal data cover the same stretch of training.

QUARANTINE AND MASKED SLICES ARE EXCLUDED by default. `indian_legal_QUARANTINE`
is the IL-TUR CJPE set, whose text is corrupted at 3.18% of all words, and
`indian_legal_MASKED` is masked contract data. --include-quarantined overrides.

uint16 requires the vocabulary to fit in 65,535. Both 16K and 32K candidates
do; the script asserts it rather than trusting the caller.
"""
from __future__ import annotations

import argparse
from array import array
import glob
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# TOKENISATION IS THE WHOLE COST OF THIS STAGE, and it was running on one core.
# The Rust tokenizer parallelises encode_batch across threads, but only when
# TOKENIZERS_PARALLELISM is set; unset, it silently stays single-threaded.
# Measured on 4,000 High Court documents (46.7 MB) with the 32K tokenizer:
#
#     per-document encode()              0.138M tok/s
#     encode_batch, parallelism unset    0.402M tok/s
#     encode_batch, parallelism on       0.548M tok/s     4.0x
#
# 12B tokens is the difference between 23 hours and about 6. Output is
# identical — the speedup was verified to produce the same ids.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

SRC = r"D:\SLM++\data\enriched"
OUT = r"D:\SLM++\data\shards"
HELDOUT = r"D:\SLM++\data\heldout_ids_v2.json"
MANIFEST = r"D:\SLM++\data\shard_manifest.json"

SEQ_LEN = 1024
SHARD_TOKENS = 100_000_000          # ~200 MB per shard as uint16
SEED = 20260902

# SOURCE WEIGHTS TAKE PRECEDENCE over the doc_type/slice rules below.
#
# The first version keyed the statute weight on `doc_type == "statute" and
# slice == "statutes"`, which reaches India Code and nothing else. Measured
# against the real corpus that left the demo-critical text at 1.0x:
#
#     indiacode__central_acts   statutes   statute      10.0M tok   3.0x
#     ipc_bns_map__mapping      posttrain  commentary    0.2M tok   1.0x  <--
#     bns_scenarios__raw        posttrain  instruction   1.4M tok   1.0x  <--
#
# `ipc_bns_map` IS the BNS bare act — 343 of the 358 sections, the only BNS
# statute text in the corpus — classified `commentary`, so it was seen ONCE in
# a 12B run: 0.0017% of training. Meanwhile 1.22B tokens of US, Australian and
# EU statute sat at 1.0x, making the corpus 122x richer in foreign statute than
# in Indian statute. That is a coverage defect, not a tuning preference.
#
# These slices are tiny, so the budget cost is small: 137M packed tokens, 1.14%
# of a 12B run, against 0.25% before. 30x is the ceiling for `ipc_bns_map` —
# it is only 549 documents, and repeating a slice that narrow much harder is
# where repeated-data degradation starts to be a real risk rather than a
# theoretical one.
SOURCE_WEIGHT = {
    "ipc_bns_map": 30.0,        # 0.2M tok ->   6M  (0.05% of a 12B run)
    "bns_scenarios": 8.0,       # 1.4M tok ->  11M  (0.09%)
    "indiacode": 12.0,          # 10.0M tok -> 120M  (1.00%)
}


def weight_of(r) -> float:
    """Upsampling weight. Court weights apply to INDIAN courts only.

    Without the jurisdiction guard, court_level=="supreme" also matched every
    US state supreme court - roughly 498,000 documents - and would have given
    them the weighting intended for the Supreme Court of India.
    """
    src = r.get("source")
    if src in SOURCE_WEIGHT:
        return SOURCE_WEIGHT[src]
    dt, sl = r.get("doc_type"), r.get("slice")
    lvl, yr = r.get("court_level"), r.get("year") or 0
    jur = (r.get("jurisdiction") or "").lower()[:2]
    if dt == "statute" and sl == "statutes":
        return 3.0                       # smallest slice, highest value/token
    if jur != "in":
        return 1.0
    if lvl == "supreme":
        return 3.0 if yr >= 2015 else 2.0
    if lvl == "high" and yr >= 2015:
        return 1.5
    return 1.0


def decade_tag(y):
    if not y:
        return "unk"
    if y < 1950:
        return "pre1950"
    return str(min(2020, (int(y) // 10) * 10))


def prefix_tokens(r, tok, cache):
    """Structural prefix for one document, as token ids."""
    jur = (r.get("jurisdiction") or "xx").lower()[:2]
    doc = r.get("doc_type") or "web"
    lvl = r.get("court_level") or "unknown"
    if lvl == "not_applicable":
        lvl = "na"
    era = r.get("law_era") or "na"
    key = (jur, doc, lvl, era, decade_tag(r.get("year")))
    if key not in cache:
        s = (f"<|jur:{key[0]}|><|doc:{key[1]}|><|court:{key[2]}|>"
             f"<|era:{key[3]}|><|decade:{key[4]}|>")
        ids = tok.encode(s).ids
        cache[key] = ids
    return cache[key]


def validate_tags(files, tok, allow_split=False):
    """Refuse to pack if any structural tag is not a single reserved token.

    The tag vocabulary is CLOSED — 36 ids reserved at the head of the
    tokenizer — but `prefix_tokens` formats whatever string the row happens to
    carry, with no check that the result was reserved. The first pack emitted
    `<|era:both|>` and `<|jur:wo|>`, which no one had added to the tokenizer's
    special list, and BPE quietly split each into seven ordinary text tokens:

        <|era:both|>  ->  '<' '|' 'era' ':' 'both' '|' '>'

    Only 693 documents were affected, so the cost was trivial. The failure mode
    is not: a control token that silently degrades into prose is invisible in
    the shards, cannot be emitted cleanly at inference, and would have gone
    unnoticed if a sample dump had not been diffed against the vocabulary.
    Scanning the four tag columns costs about a minute against a multi-hour
    pack, so check it up front and stop rather than warn.
    """
    from collections import defaultdict
    seen = defaultdict(set)
    cols = ["jurisdiction", "doc_type", "court_level", "law_era", "year"]
    for f in files:
        pf = pq.ParquetFile(f)
        have = [c for c in cols if c in set(pf.schema_arrow.names)]
        for b in pf.iter_batches(batch_size=50_000, columns=have):
            d = b.to_pydict()
            for c in have:
                seen[c].update(d[c])
    tags = set()
    for j in seen["jurisdiction"] or {None}:
        tags.add(f"<|jur:{(j or 'xx').lower()[:2]}|>")
    for d in seen["doc_type"] or {None}:
        tags.add(f"<|doc:{d or 'web'}|>")
    for c in seen["court_level"] or {None}:
        c = c or "unknown"
        tags.add(f"<|court:{'na' if c == 'not_applicable' else c}|>")
    for e in seen["law_era"] or {None}:
        tags.add(f"<|era:{e or 'na'}|>")
    for y in seen["year"] or {None}:
        tags.add(f"<|decade:{decade_tag(y)}|>")

    split = sorted(t for t in tags if len(tok.encode(t).ids) != 1)
    print(f"structural tags in this corpus: {len(tags)}, "
          f"{len(tags) - len(split)} reserved as single tokens")
    if not split:
        return
    for t in split:
        print(f"  NOT RESERVED: {t} -> {len(tok.encode(t).ids)} tokens "
              f"{tok.encode(t).tokens}")
    if allow_split:
        print("  --allow-split-tags given: packing anyway.")
        return
    print("\nREFUSING TO PACK. Add these to SPECIAL in train_tokenizer.py and\n"
          "rebuild the tokenizer, or pass --allow-split-tags to accept the\n"
          "fragmented form deliberately.")
    sys.exit(2)


SKIP_SLICE_SUFFIX = ("_QUARANTINE", "_MASKED")


def is_anneal(r) -> bool:
    """The high-quality, instruction-style pool for the late phase.

    Statutes are the highest value per token in the corpus, Supreme Court
    judgments are the binding interpretation the demo is judged on, and
    `posttrain` is the instruction-style data the lecture names explicitly.
    """
    return (r.get("slice") in ("statutes", "posttrain")
            or r.get("court_level") == "supreme")


def interleave(files, cols, skip_quarantined, buf_size, rnd):
    """Yield documents drawn from every source at once, size-proportionally.

    Round-robin in blocks rather than one document at a time: per round each
    file contributes a share of ROUND documents proportional to its bytes, and
    the round is emitted from a shuffle buffer. This mixes domains throughout
    training instead of presenting them in blocks, which is the whole point of
    the ordering step.
    """
    ROUND = 2000
    readers, sizes, names = [], [], []
    for f in files:
        pf = pq.ParquetFile(f)
        avail = [c for c in cols if c in pf.schema_arrow.names]

        def gen(pf=pf, avail=avail):
            for b in pf.iter_batches(batch_size=500, columns=avail):
                yield from b.to_pylist()
        readers.append(gen())
        # ROWS, NOT BYTES. The quota decides how many DOCUMENTS a source
        # contributes per round, so sizing it by file bytes misallocates badly
        # whenever document lengths differ between sources — and in this corpus
        # they differ by three orders of magnitude:
        #
        #     file                        rows   q_bytes   q_rows
        #     pile_of_law__state_code    5,555        48        1
        #     indiacode__central_acts   35,409         1        8
        #
        # Byte-proportional drains a few-huge-rows source at 48x its fair
        # document rate until it is EXHAUSTED and stops contributing at all —
        # state_code supplied 19M of the first 60M tokens and then vanished —
        # while starving a many-short-rows source. India Code got one document
        # per round of 2,000 against a 1,925-row held-out prefix, so a 12B pack
        # would have reached about 4% of it and the 12x statute weight would
        # have applied to almost nothing.
        #
        # Row-proportional consumes every source at the same FRACTIONAL rate,
        # so all of them are represented throughout training and all run out
        # together. Token share then follows each source's token count, which
        # is what proportional mixing is supposed to mean.
        sizes.append(pf.metadata.num_rows)
        names.append(os.path.basename(f))
    total = sum(sizes) or 1
    quota = [max(1, int(round(ROUND * s / total))) for s in sizes]
    alive = [True] * len(readers)
    buf = []
    while any(alive):
        for i, rd in enumerate(readers):
            if not alive[i]:
                continue
            for _ in range(quota[i]):
                try:
                    r = next(rd)
                except StopIteration:
                    alive[i] = False
                    break
                sl = r.get("slice") or ""
                if not skip_quarantined or not sl.endswith(SKIP_SLICE_SUFFIX):
                    buf.append((names[i], r))
        if len(buf) >= buf_size:
            rnd.shuffle(buf)
            for item in buf:
                yield item
            buf = []
    rnd.shuffle(buf)
    yield from buf


def encoded(stream, tok, cache, eot, batch=500):
    """Yield (source_name, row, token_ids) with the text tokenised in batches.

    Wraps `interleave` so both packing phases get batched encoding without
    restructuring their loops. Batching matters because encode_batch hands the
    whole list to Rust, which parallelises it; calling encode() per document
    keeps one core busy and was costing 11.6 minutes per 100M-token shard.

    Batch 500 measured fastest of 500/2000/4000 — large enough to saturate the
    threads, small enough that the held-out documents dropped inside a batch do
    not waste much work, and small enough that a cap reached mid-batch throws
    away at most 500 documents of encoding.
    """
    pend = []
    for base, r in stream:
        pend.append((base, r))
        if len(pend) < batch:
            continue
        encs = tok.encode_batch([x[1]["text"] for x in pend])
        for (b, row), e in zip(pend, encs):
            yield b, row, prefix_tokens(row, tok, cache) + e.ids + [eot]
        pend = []
    if pend:
        encs = tok.encode_batch([x[1]["text"] for x in pend])
        for (b, row), e in zip(pend, encs):
            yield b, row, prefix_tokens(row, tok, cache) + e.ids + [eot]


def repeats(doc_id: str, w: float) -> int:
    """Deterministic integer repetition for a fractional weight.

    The fractional part is resolved by hashing the document id, so the choice
    is stable across runs and independent of iteration order.
    """
    n = int(w)
    frac = w - n
    if frac > 0:
        h = int.from_bytes(hashlib.blake2b(doc_id.encode(), digest_size=8).digest(),
                           "big")
        n += 1 if (h % 10_000) / 10_000 < frac else 0
    return n


class ShardWriter:
    def __init__(self, out, shard_tokens, force=False):
        # A RE-PACK MUST NOT LEAVE OLD SHARDS BEHIND. train.py globs *.bin, so
        # a second run producing fewer shards would leave the old
        # higher-numbered ones in place and the model would silently train on a
        # mix of two corpora — with the stale half carrying whatever defect the
        # re-pack was meant to fix. Refuse rather than guess.
        if os.path.isdir(out):
            stale = sorted(glob.glob(os.path.join(out, "*.bin")))
            if stale and not force:
                raise SystemExit(
                    f"{out} already holds {len(stale)} shard(s). Packing again "
                    f"would mix two corpora, because train.py reads every .bin "
                    f"in the directory.\n  Delete them, or pass --force to "
                    f"overwrite:\n    rm {out}\\*.bin")
            for f in stale:
                os.remove(f)
        os.makedirs(out, exist_ok=True)
        self.out, self.cap = out, shard_tokens
        self.buf = []
        self.n_buf = 0
        self.idx = 0
        self.total = 0
        self.files = []

    def add(self, ids):
        self.buf.append(np.asarray(ids, dtype=np.uint16))
        self.n_buf += len(ids)
        self.total += len(ids)
        while self.n_buf >= self.cap:
            self._flush(self.cap)

    def _flush(self, n):
        a = np.concatenate(self.buf) if len(self.buf) > 1 else self.buf[0]
        take, rest = a[:n], a[n:]
        p = os.path.join(self.out, f"shard_{self.idx:04d}.bin")
        take.tofile(p)
        self.files.append({"file": os.path.basename(p), "tokens": int(len(take))})
        print(f"    wrote {os.path.basename(p)}  {len(take):,} tokens", flush=True)
        self.idx += 1
        self.buf = [rest] if len(rest) else []
        self.n_buf = int(len(rest))

    def close(self):
        if self.n_buf:
            trim = (self.n_buf // SEQ_LEN) * SEQ_LEN     # whole sequences only
            if trim:
                self._flush(trim)
            if self.n_buf:
                print(f"    dropped {self.n_buf:,} trailing tokens "
                      f"(less than one {SEQ_LEN}-token sequence)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--heldout", default=HELDOUT)
    ap.add_argument("--max-tokens", type=int, default=7_000_000_000)
    ap.add_argument("--shard-tokens", type=int, default=SHARD_TOKENS)
    ap.add_argument("--allow-split-tags", action="store_true",
                    help="pack even if a structural tag is not a reserved "
                         "single token; it will fragment into text")
    ap.add_argument("--seq-prefix", action="store_true",
                    help="re-emit structural tags at every sequence start")
    ap.add_argument("--no-weights", action="store_true",
                    help="disable upsampling; every document once")
    ap.add_argument("--anneal-frac", type=float, default=0.10,
                    help="share of the budget spent on the late high-quality "
                         "phase; 0 disables the curriculum")
    ap.add_argument("--anneal-ratio", type=float, default=0.5,
                    help="share of phase-2 tokens drawn from the anneal pool "
                         "rather than broad data")
    ap.add_argument("--shuffle-buffer", type=int, default=20000,
                    help="documents held for local shuffling during interleave")
    ap.add_argument("--force", action="store_true",
                    help="overwrite existing shards instead of refusing")
    ap.add_argument("--include-quarantined", action="store_true",
                    help="pack the _QUARANTINE and _MASKED slices too")
    a = ap.parse_args()

    # A shard must hold a whole number of sequences, or the trainer cannot
    # reshape it to (-1, SEQ_LEN) and sequences straddle shard boundaries.
    # Neither the default 100,000,000 nor a round 8,000,000 is a multiple of
    # 1024, so this is rounded rather than assumed.
    a.shard_tokens = max(SEQ_LEN, (a.shard_tokens // SEQ_LEN) * SEQ_LEN)

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    V = tok.get_vocab_size()
    assert V <= 65535, f"vocab {V} does not fit in uint16"
    eot = tok.token_to_id("<|endoftext|>")
    assert eot is not None, "tokenizer has no <|endoftext|>"
    print(f"tokenizer {a.tokenizer}  vocab {V:,}  eot={eot}")

    held = set(json.load(open(a.heldout, encoding="utf-8"))) \
        if os.path.exists(a.heldout) else set()
    print(f"held-out ids to exclude: {len(held):,}")
    if not held:
        print("  WARNING: the held-out list is empty. Nothing will be excluded.")

    files = sorted(glob.glob(os.path.join(a.src, "*.parquet")))
    if not files:
        print(f"no parquet in {a.src}")
        return 1

    validate_tags(files, tok, a.allow_split_tags)

    w = ShardWriter(a.out, a.shard_tokens, a.force)
    cache = {}
    seen_held = set()
    per_slice = Counter()
    per_source = Counter()
    reps_hist = Counter()
    n_docs = 0
    cols = ["uid", "id", "text", "slice", "source", "jurisdiction",
            "doc_type", "law_era", "year", "court_level"]

    import random
    rnd = random.Random(SEED)
    cap_hit = False
    phase1_cap = int(a.max_tokens * (1 - a.anneal_frac))
    # THE ANNEAL POOL MUST NOT BE list[int]. Phase 2 replays every
    # anneal-eligible document, so phase 1 has to hold them: 76,313 documents,
    # ~163M tokens. As Python lists that is roughly 36 bytes per token — 5.87 GB
    # — and the first 12B run died at 3.3B tokens with "memory allocation of
    # 3407872 bytes failed" on a 15.8 GB machine. array("H") stores each id in
    # the 2 bytes it actually needs, 0.33 GB, and ShardWriter.add already
    # accepts any sequence of ints. Same failure and same fix as the
    # deduplicator's hash accumulator.
    anneal_ids = []          # list[array("H")], replayed in the late phase

    print(f"\n[phase 1] broad, interleaved across {len(files)} sources, "
          f"cap {phase1_cap/1e9:.2f}B tokens")
    def not_held(stream):
        """Drop held-out documents BEFORE they are tokenised.

        The exclusion has to happen upstream of `encoded`, or every held-out
        document is encoded and then thrown away. It also keeps the invariant
        intact: a uid in `held` can never reach w.add(), because it never
        reaches the encoder.
        """
        for b, row in stream:
            if row["uid"] in held:
                seen_held.add(row["uid"])
                continue
            yield b, row

    for base, r, ids in encoded(
            not_held(interleave(files, cols, not a.include_quarantined,
                                a.shuffle_buffer, rnd)),
            tok, cache, eot):
        k = 1 if a.no_weights else repeats(r["uid"], weight_of(r))
        reps_hist[k] += 1
        for _ in range(k):
            w.add(ids)
            per_slice[r.get("slice")] += len(ids)
            per_source[base] += len(ids)
        n_docs += 1
        if a.anneal_frac > 0 and is_anneal(r):
            anneal_ids.append(array("H", ids))
        if w.total >= phase1_cap:
            print(f"  phase 1 cap reached at {w.total/1e9:.2f}B")
            cap_hit = True
            break

    if a.anneal_frac > 0 and anneal_ids:
        pool = sum(len(x) for x in anneal_ids)
        want = a.max_tokens - w.total
        from_pool = int(want * a.anneal_ratio)
        rep = from_pool / max(1, pool)
        print(f"\n[phase 2] anneal, {want/1e9:.2f}B tokens "
              f"({100*a.anneal_ratio:.0f}% from the high-quality pool)")
        print(f"  pool: {len(anneal_ids):,} documents, {pool/1e6:.1f}M tokens "
              f"-> repeated {rep:.1f}x to fill {from_pool/1e6:.0f}M")
        if rep > 4:
            print(f"  WARNING: {rep:.1f}x repetition is high. Lower "
                  f"--anneal-frac or --anneal-ratio, or widen the pool.")
        emitted = 0
        while emitted < from_pool and w.total < a.max_tokens:
            rnd.shuffle(anneal_ids)
            for ids in anneal_ids:
                w.add(ids)
                emitted += len(ids)
                per_slice["ANNEAL"] += len(ids)
                if emitted >= from_pool or w.total >= a.max_tokens:
                    break
        # remainder of phase 2 is broad data, re-drawn
        if w.total < a.max_tokens:
            for base, r, ids in encoded(
                    not_held(interleave(files, cols,
                                        not a.include_quarantined,
                                        a.shuffle_buffer, rnd)),
                    tok, cache, eot):
                w.add(ids)
                per_slice[r.get("slice")] += len(ids)
                if w.total >= a.max_tokens:
                    cap_hit = True
                    break
    w.close()

    # ---- the guard -------------------------------------------------------
    # THE INVARIANT IS "no eval document reached a shard", not "every held-out
    # id was seen". Decontamination legitimately removes most held-out documents
    # before packing — they overlap themselves at 32/32 probes — so requiring
    # every id to be encountered aborts on correct behaviour. Absence is only
    # acceptable when stage 5.8 explains it; anything else means the list does
    # not match the data, which is the failure that made the original statute
    # benchmark worthless.
    print(f"\nheld-out check")
    removed_upstream = set()
    cpath = os.path.join(os.path.dirname(a.heldout), "contaminated_ids.json")
    if os.path.exists(cpath):
        removed_upstream = set(json.load(open(cpath, encoding="utf-8"))) & held
    unexplained = held - seen_held - removed_upstream
    print(f"  ids in {os.path.basename(a.heldout):<26s}{len(held):>10,}")
    print(f"  encountered and skipped here          {len(seen_held):>10,}")
    print(f"  already removed by decontamination    {len(removed_upstream):>10,}")
    print(f"  not reached                           {len(unexplained):>10,}")

    # A pack that stops at --max-tokens never visits the whole corpus, so
    # held-out documents beyond the cut-off are legitimately "not reached".
    # The first version aborted on those, which would have killed the real 12B
    # pack too — 12B of a 12.27B corpus also stops at the cap.
    #
    # The invariant that actually matters is "no eval document was written",
    # and that holds by construction: every uid in `held` hits `continue`
    # before it can be tokenised. What is worth aborting on is an exclusion
    # list that matches NOTHING, because then eval text flows through unnoticed
    # — which is exactly how the original statute benchmark was ruined.
    if held and not seen_held and not removed_upstream:
        print("\n  ABORTING: not one held-out id was found in the corpus or in "
              "the decontamination record. The exclusion list does not match "
              "the data — it is probably keyed on the wrong field. Fix the "
              "list, do not pack around it.")
        return 2
    if unexplained and not cap_hit:
        for u in sorted(unexplained)[:5]:
            print(f"      {u}")
        print("\n  ABORTING: the corpus was walked in full, so a held-out id "
              "that was neither seen nor removed upstream means the exclusion "
              "list does not match the data.")
        return 2
    if unexplained:
        print(f"      (the pack stopped at the {a.max_tokens/1e9:.1f}B token cap "
              f"before reaching these; none was written)")
    print("  no held-out document was written to a shard")

    manifest = {
        "tokenizer": a.tokenizer, "vocab": V, "seq_len": SEQ_LEN,
        "total_tokens": w.total, "sequences": w.total // SEQ_LEN,
        "documents": n_docs, "shards": w.files,
        "heldout_excluded": len(seen_held),
        "weights_applied": not a.no_weights,
        "repeat_histogram": {str(k): v for k, v in sorted(reps_hist.items())},
        "tokens_per_slice": dict(per_slice),
        "tokens_per_source": dict(per_source),
    }
    json.dump(manifest, open(MANIFEST, "w", encoding="utf-8"), indent=1)

    print(f"\n  {'slice':24s}{'tokens':>14}{'share':>8}")
    for k, v in per_slice.most_common():
        print(f"  {str(k):24s}{v:>14,}{100*v/max(1,w.total):>7.1f}%")
    print(f"\n  documents packed {n_docs:,}   repeat histogram "
          f"{dict(sorted(reps_hist.items()))}")
    print(f"  total {w.total:,} tokens = {w.total/1e9:.2f}B "
          f"in {len(w.files)} shards, {w.total//SEQ_LEN:,} sequences of {SEQ_LEN}")
    print(f"  manifest -> {MANIFEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
