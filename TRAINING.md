# The data–training contract

`PIPELINE.md` says how the corpus was built. This says what the corpus
*promises* the trainer, what the trainer *assumes* about it, and which of those
assumptions cannot be checked automatically.

It exists because every serious bug found on 2026-09-03 lived in the gap between
the two: the packer wrote a curriculum the loader threw away, the trainer named
a device in a way that disabled bf16, and a tokenizer mismatch that would have
produced fluent nonsense passed every size check. None of those are visible from
either side alone. Loss still falls.

---

## The five contracts

| # | pack_corpus guarantees | train.py assumes | checked? |
|---|---|---|---|
| 1 | ids come from `bpe_32768_v2.json` | the `--tokenizer` given is that file | **yes** — decodes the shard head |
| 2 | broad data first, anneal last | reading position advances with the run | no — silent if broken |
| 3 | weights are already applied as repetition | nothing to weight at train time | n/a — nothing to get wrong |
| 4 | 5 structural tags per document, at document boundaries | tags are single reserved ids | **yes** — same head check |
| 5 | no held-out document is in any shard | eval sets are genuinely unseen | **yes** — asserted at pack time |

---

## 1. The tokenizer is not interchangeable

Shards are `uint16` token ids. They mean nothing without the exact tokenizer that
produced them.

`bpe_32768_v1.json` and `bpe_32768_v2.json` are **both 32,768 wide**, so a vocab
check cannot tell them apart. v2 reserves `<|era:both|>` and `<|jur:wo|>`, giving
38 specials at ids 0–37 against v1's 36 at 0–35 — so every *learned* token shifts
by 2. `'!'` is id 38 under v2 and 36 under v1.

Feed v2 shards to v1 and you get grammatical, confident, wrong text, with no
error raised anywhere.

`train.py` therefore decodes the first six ids of shard 0 and requires them to be
`<|endoftext|>` (optional, absent on the very first document) followed by the
jur/doc/court/era/decade run. Under the wrong tokenizer those ids land in the
wrong tag families and it aborts:

```
TOKENIZER DOES NOT MATCH THESE SHARDS.
  shard head decodes to: ['<|doc:judgment|>', '<|court:supreme|>', ...]
  expected: <|endoftext|> then jur/doc/court/era/decade tags
```

**The tokenizer ships inside the shard directory** for this reason. Use
`$SHARDS/bpe_32768_v2.json`, never a copy from elsewhere.

---

## 2. Order is data, and it is easy to discard

`pack_corpus` writes one contiguous stream in deliberate order:

```
shard_0000 .. shard_0107     phase 1, broad, 23 sources interleaved   10.80B tokens
shard_0108 .. shard_0120     phase 2, anneal: statutes + Supreme        1.20B tokens
                             Court + instruction data, 50/50 with broad
```

That ordering is the entire output of the curriculum stage. It is not recorded
in any metadata — it *is* the byte order of the files. A loader that samples
shards uniformly destroys it completely and reports nothing.

Which is what happened. `Shards.batch()` chose a shard at random, weighted by
size, on every sample from step 1 to the last, so anneal material appeared
uniformly throughout and the two-phase recipe was nullified. Its own docstring
claimed the opposite.

**The loader now maps reading position to elapsed wall-clock fraction**, not to
tokens consumed. That matters because the run is time-bounded: a strict
sequential cursor on a run that only reaches 9B tokens would never arrive at the
anneal shards at all, and the WSD decay — scheduled on the clock — would spend
its entire decay phase on broad data.

```
progress    shard    phase
      0%        0    broad
     90%      105    broad     <- WSD decay begins here
     95%      111    anneal
    100%      117    anneal
```

A window of `--data-window` (2% of the corpus) is sampled around that position,
so sequence boundaries vary between epochs without disturbing the macro order.
The stream is already locally shuffled — 23 sources interleaved through a
20,000-document buffer — so only the macro order needs preserving.

**Consequence:** if you shorten the run, the curriculum still completes. If you
lengthen it beyond the corpus, it does not wrap; position clamps at 100%.

---

## 3. Weights exist only as repetition, and only at pack time

There is no weight field in the shards, no sampler, no loss weighting. A weight
of 30 means the document's tokens were **written thirty times** into the stream.

```
repeat histogram {1: 6037276, 2: 63627, 3: 798, 8: 2480, 12: 22391, 30: 549}
                                              ^bns_scenarios ^indiacode ^ipc_bns_map
```

Fractional weights are resolved by hashing the document `uid`, so a repack with
the same seed is byte-identical.

**This is irreversible.** Changing `ipc_bns_map` from 30× to 20× means re-packing
— three hours — because `train.py` has no knob for it. That is why the weighting
defect (the BNS bare act classified `commentary` and therefore packed once in
12B tokens) had to be caught before the pack rather than during training.

---

## 4. Structural tags are conditioning the model must be given

Each document is written as:

```
<|jur:in|><|doc:judgment|><|court:high|><|era:both|><|decade:2010|>  …text…  <|endoftext|>
```

Six tokens of overhead, every tag a single reserved id. The closed vocabulary is
38 ids: 8 jurisdictions, 7 doc types, 7 court levels, 4 eras, 10 decades, plus
`<|endoftext|>` and `<|pad|>`.

Three consequences for training and inference:

- **Tags appear at document boundaries only.** A 1024-token window starting
  mid-document contains none. That is deliberate and matches inference, where
  the model generates a fresh document from its tags.
- **The model is trained to predict the tags too** — they are in the targets, not
  just the inputs. That teaches document structure.
- **At inference the tags must be emitted literally.** Writing "Bombay High
  Court" in a prompt does not activate `<|court:high|>`; those are ordinary text
  tokens. Conditioning is a programmatic prefix, not natural phrasing.

`pack_corpus.validate_tags()` refuses to pack if any tag the corpus would emit
is not a single reserved id, because a control token that silently fragments
into prose is invisible in the shards.

---

## 5. Held-out isolation spans three stages

Evaluation integrity is not one check. It is:

```
5.3b carve_eval_v2   ids taken FROM the document, never synthesised, and
                     carved AFTER dedup so a held-out document cannot survive
                     as a duplicate under another id
5.8  decontaminate   13-gram Bloom filter removes training documents that
                     overlap eval text, catching by TEXT what ids cannot
5.11 pack_corpus     skips held-out uids before tokenisation, and asserts
                     "no held-out document was written to a shard"
```

The final pack reported 2,233 skipped at pack time, 41,589 already removed by
decontamination, 161 unreached because the 12B cap stopped first.

**The eval sets are a separate private repo** (`legalslm/legal-slm-eval`, 290 MB)
because they contain gated-source text. Without them `train.py` prints
`no per-slice sets found — forgetting cannot be tracked` and trains anyway. That
silence is the danger: the anneal is exactly when forgetting is most likely, and
a blended loss hides it.

---

## 6. What is frozen after packing, and what is not

| frozen — needs a re-pack | tunable at train time |
|---|---|
| tokenizer and vocabulary | learning rate, warmup, decay fraction |
| upsampling weights | micro-batch, grad-accum, sequence length |
| curriculum order and anneal fraction | run length (`--end-by` / `--max-minutes`) |
| structural tag scheme | architecture (`--arch modern` / `legacy`) |
| which documents are held out | checkpoint cadence |

Architecture is deliberately in the right column: shards are ids, and ids are
architecture-independent. RMSNorm, RoPE, SwiGLU and GQA were added *after* the
corpus was packed and cost nothing to change.

---

## 7. The monitoring contract

`train.py` reports, every `--log-every` steps:

```
   step     loss        lr    gnorm      tok/s   MFU     mem   tokens   elapsed
```

- **gnorm leads, loss lags.** A spike here precedes divergence in the loss
  curve. An alert fires at 8× the running median rather than a fixed threshold,
  because healthy norms move by orders of magnitude between warmup and the
  stable phase.
- **Per-slice BPB** at every validation, on four held-out slices. The anneal
  concentrates on statutes and Supreme Court judgments; if `general` degrades
  while `statutes` improves, that is catastrophic forgetting. Comparing
  `predecay.pt` against `final.pt` with `evaluate.py` shows it as a delta table.
- **Two gates.** MFU at `--calib-steps` and loss at `--gate-step`. Both abort in
  minutes rather than at hour six.

---

## 8. Failure modes actually observed

Kept because each was silent, and each would have cost a full GPU block.

| what | why it was invisible |
|---|---|
| loader sampled shards uniformly | loss still falls; curriculum simply absent |
| `dev = "cuda:0"` broke `dev == "cuda"` | autocast fell to CPU device type, so no bf16 applied on GPU; MFU computed against a 1.0 TFLOPS pseudo-peak; gate 1 skipped |
| validation from the last shard's tail | 16,384 tokens of pure anneal data, reported as a normal val loss |
| `--hf-repo` pointing at a non-existent repo | `push()` swallows failures by design, so 19 h of training then a purged workspace |
| eval dir absent | prints one line, trains blind |
| tokenizer v1 on v2 shards | same vocab size; fluent wrong text |
| BNS bare act weighted 1× | the corpus looked complete; the most-cited law appeared once |

The common shape: **nothing errors.** Which is why the checks in `rehearse.py`
and the guards in `train.py` assert rather than warn.
