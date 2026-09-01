# Legal SLM — Indian legal corpus pipeline

Data pipeline for a ~300M-parameter Indian legal small language model: source
selection, conversion, filtering, deduplication, enrichment, evaluation
carve-out, decontamination, tokenizer selection and packing into training
shards.

This repository holds **code, measurements and plans**. It deliberately does
not hold the corpus — see [What is not here](#what-is-not-here).

## Current state

| stage | script | status |
|---|---|---|
| 5.0 download | `download_corpus.py` | done — 73 GB, 19 dataset repos |
| 5.1 convert to schema v1 | `build_corpus.py`, `build_corpus_v2.py` | done — 11.05M documents |
| 5.2 eval blocklist | `build_blocklist.py` | done, **result unverified** (see below) |
| 5.3 carve eval sets | `carve_eval.py` | superseded — its ids were wrong |
| 5.5 quality filter v1 | `filter_corpus.py` | superseded |
| 5.5b quality filter v2 | `filter_corpus_v2.py` | running |
| 5.6a exact dedup | `dedup_corpus.py` | written, tested |
| 5.6b near-duplicate | — | not written, deferred |
| 5.7 court + case key | `enrich_court.py` | written, tested |
| 5.3b re-carve eval | `carve_eval_v2.py` | written, tested |
| 5.8 decontamination | `decontaminate.py` | written, tested |
| 5.10 tokenizer A/B | `train_tokenizer.py` | written, tested |
| 5.11 pack to shards | `pack_corpus.py` | written, tested |
| training | `train.py` | written, proxy-tested on GPU |

`PIPELINE.md` is the authoritative stage map, with exact invocations and the
places where reproducibility is imperfect.

## Layout

```
*.py                  pipeline stages, one per file
run_stage.py          wrapper: runs a stage and records commit, argv, outputs
analysis/             the measurements behind every number quoted in the plans
analysis/scratch/     35 one-off scripts, rescued from a temp directory
runs/                 one JSON record per stage run, plus stdout logs
data/*.json           reports and id lists (no document text)
Legal_SLM_*.pdf       versioned plan and audit documents
PIPELINE.md           stage map, run records, reproducibility caveats
CLAUDE.md             accumulated findings about the corpus and the tools
```

## Running a stage

```bash
git add -A && git commit -m "..."          # run_stage refuses a dirty tree
python run_stage.py 5.6a dedup_corpus.py
```

Every run writes `runs/<stage>__<timestamp>.json` with the git commit, exact
argv, package versions, duration, and a before/after listing of output
directories including parquet row counts.

Use the venv Python (`D:\SLM++\.venv\Scripts\python.exe`), not the system one —
the pinned torch/datasets/transformers differ and fail silently.

## Findings worth knowing before reading the code

Full detail in `CLAUDE.md`; these are the ones that changed the design.

- **India Code is denormalised.** 34.75% of documents but **92.8% of
  characters** are duplicates: the source stores one record per sub-clause
  while each record carries the whole section text, so Income-tax Act s.10
  appears 2,241 times at 25,806 words. 2,381 of 2,382 duplicate clusters have
  perfectly consecutive ids.
- **The High Court set is 16.2% duplicate by document, 34.5% by character.**
  In both cases the duplicated documents are the long ones — never size dedup
  impact from document counts.
- **The v1 quality filter had a denominator bug.** It computed the alphabetic
  ratio over all characters including whitespace, so heavily indented sources
  failed on formatting: 99% of CourtListener's alpha-drops and 87% of CFR's
  pass once whitespace is excluded.
- **The corpus has almost no post-BNS material.** 406 documents of 597,427 are
  dated 2024 or later (0.07%), and the BNS came into force in July 2024. The
  model can learn BNS statutory text but not how any court has applied it.
- **Stage 5.3 shipped with ids that pointed at the wrong documents.** They were
  synthesised from source section numbers while corpus ids are row indices;
  0 of 140 resolved correctly, so none of the 500 statute eval documents were
  actually excluded from training. `carve_eval_v2.py` refuses to write unless
  every held-out id resolves to the document its eval item came from.
- **Stage 5.2's "zero contamination" is unverified.** A Bloom filter bug found
  in stage 5.8 — buffered fancy indexing silently dropping bits — is the kind
  of failure that produces a reassuring zero. Re-run before trusting it.

## What is not here

**The corpus.** Hundreds of gigabytes, and four sources are `research (see
card)` gated datasets. Redistributing them, or shards derived from them, would
breach the terms accepted at the gate. `data/source_revisions.json` pins all 19
dataset repos to exact commits, so the corpus rebuilds from
`download_corpus.py` given your own accepted gates.

**Course materials.** Third-party teaching material is not ours to
redistribute.

**Document text of any kind.** Sample dumps and evaluation sets are gitignored
because they embed source text from gated corpora. Only ids, counts and
statistics are tracked.

Model weights, once trained, are not subject to these constraints.

## Conventions

Three rules, each of which exists because something went wrong:

1. **A stage never writes to its input directory.** Stage 5.1b migrated in
   place and destroyed the ability to re-derive `data/clean` in one command.
2. **A materially changed stage becomes a new file with a version suffix**, so
   the code that produced an existing artifact still exists.
3. **Measurement code is code.** Anything producing a number quoted in a plan
   belongs in `analysis/`. Thirty-five such scripts were nearly lost to a temp
   directory being cleared.
