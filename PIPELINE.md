# Legal SLM corpus pipeline — the sequence to follow

What to run, in what order, with which script, to go from nothing to
`legalslm/legal-slm-shards` on the Hugging Face Hub: **12,000,002,846 tokens in
121 uint16 shards**, ready to train a ~336M-parameter Indian legal model.

This file plus `runs/` is the reproducibility record. Corpora are not in git —
they are hundreds of gigabytes and regenerable. Git holds the code, the reports,
the logs and this file. Given `hf_cache/`, every later stage rebuilds.

Status as of 2026-09-03: **complete through packing and upload.**

> **Paths changed after Round 1.** `data/` was reorganised into
> `base/`, `r1/`, `r2/` and `scratch/` on 2026-09-04 — see
> [`STORAGE.md`](STORAGE.md). The invocations below record what was
> actually run and are kept verbatim to match `runs/*.json`, so their
> paths are historical. Translate them before rerunning: `data/clean`
> is now `data/base/clean`, `data/decontaminated` is
> `data/r1/decontaminated`, `data/augmented2` is `data/r1/augmented`,
> `data/shards_v2` is `data/r1/shards`, and `data/eval2` is
> `data/base/eval2`.

---

## 0. Before you start

**Environment.** Python 3.12.10, venv at `D:\SLM++\.venv`. Always invoke as
`D:\SLM++\.venv\Scripts\python.exe`. The system Python lacks the pinned
torch/datasets/transformers and behaves differently without saying so.

**Disk.** The full pipeline keeps several copies of the corpus. Peak usage is
about 140 GB of intermediates plus 24 GB of shards. Stages write to a *new*
directory and never modify their input, so an intermediate can be deleted once
the next stage is verified — see [Disk](#disk-what-can-be-deleted).

**Memory.** The machine this was built on has 15.8 GB. That is the binding
constraint on several stages. **Do not run corpus scans or a second heavy
process while a stage is running** — doing so is what caused two of the failures
recorded below.

**Hub auth.** `hf auth login` before stages 5.0 and the upload. Several Tier A
datasets are gated in two steps: login turns 401 into 403, then you must click
"Agree and access repository" on each dataset page to get 200.

---

## 1. The sequence

Every stage is run through `run_stage.py`, which refuses a dirty working tree,
records the git commit, argv, library versions and input/output inventories into
`runs/<stage>__<timestamp>.json`, and writes a log under `runs/logs/`.

```bash
python run_stage.py <stage> <script.py> -- <args>
```

| # | stage | script | writes |
|---|---|---|---|
| 1 | 5.0 download | `download_corpus.py` | `hf_cache/` (73 GB, 19 repos) |
| 2 | 5.1 convert Tier A | `build_corpus.py` | `data/clean/` (schema v0) |
| 3 | 5.1b migrate schema | `build_corpus_v2.py --migrate` | `data/clean/` (schema v1) |
| 4 | 5.1c convert Tier B/C | `build_corpus_v2.py --tierbc --cap-tokens 3000000000` | `data/clean/` |
| 5 | 5.2 eval blocklist | `build_blocklist.py` | `blocklist_sigs.npy`, `blocklist_nums.json` |
| 6 | 5.5b quality filter | `filter_corpus_v2.py` | `data/filtered2/`, `data/rejected/` |
| 7 | 5.6a exact dedup | `dedup_corpus.py` | `data/dedup/`, `data/dedup_conflicts.parquet` |
| 8 | 5.7 court enrichment | `enrich_court.py` | `data/enriched/` (adds `uid`, `court_level`, `case_key`) |
| 9 | 5.3b carve eval | `carve_eval_v2.py` | `data/eval2/`, `data/heldout_ids_v2.json` |
| 10 | 5.8 decontaminate | `decontaminate.py` | `data/decontaminated/` |
| 11 | 5.9b BNS augmentation | `augment_bns_v2.py` | `data/augmented2/` |
| 12 | 5.10b tokenizer | `train_tokenizer.py` | `data/tokenizer_v2/bpe_32768_v2.json` |
| 13 | 5.11b pack | `pack_corpus.py` | `data/shards_v2/` (121 shards, 24 GB) |
| 14 | upload | `upload_shards.py` | `legalslm/legal-slm-shards` (private) |

**Order matters and is not the numeric order.** Eval carving (5.3b) must run
*after* deduplication, or a held-out document can survive as a duplicate under
another id that the packer's id-based exclusion will never catch. Carving
afterwards removes that failure mode by construction.

### The exact invocations that produced the current corpus

```bash
# 1-5. source through blocklist  (run 2026-09-01; records are reconstructed)
python run_stage.py 5.0  download_corpus.py
python run_stage.py 5.1  build_corpus.py
python run_stage.py 5.1b build_corpus_v2.py -- --migrate
python run_stage.py 5.1c build_corpus_v2.py -- --tierbc --cap-tokens 3000000000
python run_stage.py 5.2  build_blocklist.py

# 6. quality filter
python run_stage.py 5.5b filter_corpus_v2.py -- \
    --src data/clean --out data/filtered2 --skip-existing

# 7-13. the chain. chain_pipeline.py runs 5.6a -> 5.10 back to back and commits
# between stages; the final corpus was produced by running these individually.
python run_stage.py 5.6a  dedup_corpus.py   -- --src data/filtered2 --out data/dedup
python run_stage.py 5.7   enrich_court.py   -- --src data/dedup --out data/enriched
python run_stage.py 5.3b  carve_eval_v2.py  -- --src data/enriched
python run_stage.py 5.8   decontaminate.py  -- --src data/enriched \
    --eval data/eval2 --out data/decontaminated
python run_stage.py 5.9b  augment_bns_v2.py -- --src data/decontaminated \
    --out data/augmented2
python run_stage.py 5.10b train_tokenizer.py -- --src data/augmented2 \
    --out data/tokenizer_v2 --vocabs 32768
mv data/tokenizer_v2/bpe_32768.json data/tokenizer_v2/bpe_32768_v2.json

# 13. pack  (~3 h)
python run_stage.py 5.11b pack_corpus.py -- \
    --src data/augmented2 --out data/shards_v2 \
    --tokenizer data/tokenizer_v2/bpe_32768_v2.json \
    --heldout data/heldout_ids_v2.json --max-tokens 12000000000

# 14. upload  (~85 min)
cp data/shard_manifest.json data/shards_v2/manifest.json
cp data/tokenizer_v2/bpe_32768_v2.json data/shards_v2/
python upload_shards.py --repo legalslm/legal-slm-shards --src data/shards_v2
```

### Validate before the long steps, not after

Packing takes three hours and its phase-2 anneal does not execute until the last
10% of the budget. **Do a short full pack first** — it runs both phases in about
seven minutes — then validate it, then start the real one. Four separate defects
were caught this way, none of which would have surfaced before hour seven of a
blind run.

```bash
# a. does every structural tag exist as a single reserved token?  (~1 min)
#    pack_corpus runs this itself and exits 2 if not, but check early.
# b. smoke pack: both phases, held-out guard, weights, manifest    (~7 min)
python pack_corpus.py --src data/augmented2 --out data/shards_smoke \
    --tokenizer data/tokenizer_v2/bpe_32768_v2.json \
    --heldout data/heldout_ids_v2.json --max-tokens 400000000
# c. validate the result without repacking                          (~10 min)
python rehearse.py --src data/augmented2 --shards data/shards_smoke \
    --tokenizer data/tokenizer_v2/bpe_32768_v2.json \
    --heldout data/heldout_ids_v2.json --minutes 5
rm -rf data/shards_smoke        # then run the real pack

# during the real pack, in a second window:
python watch_pack.py --shards data/shards_v2 \
    --tokenizer data/tokenizer_v2/bpe_32768_v2.json --expect 120
```

`rehearse.py` checks five invariants and stops on the first failure: required
columns present and `uid` unique; the tokenizer round-trips; shards are
sequence-aligned with every id inside the vocabulary and decode to readable
text; no held-out document reached a shard; and training runs, loss falls,
per-slice BPB computes and a checkpoint reloads.

---

## 2. Which script is the final one

Several stages have a v1 and a v2. **Use the v2.** The v1 is kept because it
produced artifacts that still exist, so the code that made them still exists.

| use this | not this | why |
|---|---|---|
| `build_corpus_v2.py` | `build_corpus.py` | v1 wrote schema v0, 9 fields; v2 migrates to v1's 21-field schema and adds Tier B/C |
| `filter_corpus_v2.py` | `filter_corpus.py` | v1's alpha-ratio denominator included whitespace, discarding ~176M valid tokens |
| `carve_eval_v2.py` | `carve_eval.py` | v1 synthesised held-out ids from source section numbers; **0 of 140 resolved to the right document**. v2 takes ids from the document and refuses to write unless every one resolves |
| `augment_bns_v2.py` | `augment_bns.py` | v1 left annotated documents tagged `law_era="ipc"` while appending BNS text, and used only 3 lead phrasings across 801,714 documents |

**Verified 2026-09-03:** every stage that produced a surviving artifact was run
with the *current* committed version of its script. The two exceptions — 5.10 and
5.11 — were both superseded by 5.10b and 5.11b, which used the current file.

`handoff.py` and `chain_tierbc.py` were one-off orchestrators and are not part
of the sequence. `sample_docs.py`, `sample_packing.py`, `verify_datasets.py`,
`watch_pack.py` and `rehearse.py` are inspection tools, not stages.

---

## 3. What the pack produced

```
12,000,002,846 tokens · 6,127,121 documents · 121 shards · 24 GB · 177 min

slice                    tokens    share      repeat histogram
global_legal      5,432,280,183    45.3%      1x  6,037,276
indian_legal      3,667,142,367    30.6%      2x     63,627
general           2,211,550,268    18.4%      3x        798
ANNEAL              600,002,435     5.0%      8x      2,480   bns_scenarios
statutes             72,434,484     0.6%     12x     22,391   indiacode
posttrain            16,593,109     0.1%     30x        549   ipc_bns_map
```

Each document is `<|jur:..|><|doc:..|><|court:..|><|era:..|><|decade:..|>` then
the text then `<|endoftext|>` — 6 tokens of overhead, every tag a single
reserved id. Tags appear at **document** boundaries only.

Upsampling exists **only as repetition in the stream**. There is no weight field
in the shards and no sampler at training time, so a weighting mistake cannot be
corrected later — only re-packed.

---

## 4. Provenance notes and known gaps

- **`runs/5.5b__reconstructed.json` is reconstructed**, not recorded live: that
  stage was run directly rather than through `run_stage.py`. File mtimes and git
  history agree precisely. 21 of 23 outputs were written 2026-09-02 01:07–06:15;
  the other two, `bns_scenarios` and `ipc_bns_map`, were rewritten at 15:07:59
  after the `MIN_WORDS_SRC` fix in commit `38628a2`. That fix added a 15-word
  floor for exactly those two sources, so regenerating exactly those two files
  was complete. **`data/filtered2` is a deliberate mixture of two code versions.**
- Stages 5.0–5.5 have reconstructed records too — they predate `run_stage.py`.
  Everything from 5.6a onward has a live record.
- **Tokenizer v1 and v2 are not interchangeable.** v2 reserves
  `<|era:both|>` and `<|jur:wo|>`, so there are 38 specials at ids 0–37 instead
  of 36 at 0–35 and every *learned* id shifts by 2 (`'!'` is 38, was 36).
  Decoding v1 shards with v2 gives silently wrong text and no error.
  `data/tokenizer/bpe_32768_v1.json` is pinned for the older shards.
- **5.6b near-duplicate (MinHash) was never run.** Exact dedup only.
- **Eval carving takes a contiguous prefix** of each source file, so the first N
  documents of a source are all held out. If eval is ever re-carved, sample
  across the file instead — see `CLAUDE.md` for why this nearly cost the corpus
  its entire statutes slice.

---

## 5. Disk: what can be deleted

Stages never modify their input, so each intermediate is disposable once the
next stage is verified. In order of safety:

| directory | size | regenerate with |
|---|---|---|
| `data/filtered2` | 23 G | `filter_corpus_v2.py` from `data/clean` |
| `data/dedup` | 22 G | `dedup_corpus.py` from `data/filtered2` |
| `data/enriched` | 22 G | `enrich_court.py` — **keep if eval may be re-carved** |
| `data/decontaminated` | 21 G | `decontaminate.py` — keep, it regenerates `augmented2` |
| `data/augmented2` | 21 G | the pack input |
| `data/clean` | 25 G | re-downloading — expensive, keep |

`data/augmented` (v1) was deleted on 2026-09-03 to make room for the pack. It is
regenerable from `data/decontaminated` with `augment_bns.py`, which is committed.

---

## 6. Training on the result

**[`TRAINING.md`](TRAINING.md) is the companion to this file** — it documents the
contract between the corpus and the trainer: the tokenizer coupling, the
curriculum order the loader must preserve, why weights are irreversible after
packing, how structural tags are consumed, and the failure modes where nothing
errors. Read it before changing anything in `train.py`.

```bash
hf download legalslm/legal-slm-shards --repo-type dataset --local-dir shards
python train.py --shards shards --tokenizer shards/bpe_32768_v2.json \
    --out ckpt --max-minutes 1200 --hf-repo legalslm/legal-slm-336m
python evaluate.py --ckpt ckpt/predecay.pt --ckpt ckpt/final.pt
```

Budget ~45 GB on the training box: 24 GB of shards plus three ~4 GB checkpoints.
`train.py` reports per-slice bits-per-byte at every validation, which is how
catastrophic forgetting during the anneal becomes visible — a blended loss hides
it precisely when the curriculum makes it most likely.
