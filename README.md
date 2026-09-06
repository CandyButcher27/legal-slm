# Legal SLM — Indian legal corpus pipeline

Data pipeline for a ~300M-parameter Indian legal small language model: source
selection, conversion, filtering, deduplication, enrichment, evaluation
carve-out, decontamination, tokenizer selection and packing into training
shards.

This repository holds **code, measurements and plans**. It deliberately does
not hold the corpus — see [What is not here](#what-is-not-here).

## Current state — corpus COMPLETE

The corpus is packed, verified and published:
**[`legalslm/legal-slm-shards`](https://huggingface.co/datasets/legalslm/legal-slm-shards)**
(private) — 12,000,002,846 tokens, 6,127,121 documents, 121 uint16 shards, 24 GB.

| stage | script | status |
|---|---|---|
| 5.0 download | `download_corpus.py` | done — 73 GB, 19 dataset repos |
| 5.1/b/c convert | `build_corpus.py`, `build_corpus_v2.py` | done — 11.05M documents |
| 5.2 eval blocklist | `build_blocklist.py` | done, **result unverified** (see below) |
| 5.3 carve eval sets | `carve_eval.py` | superseded — its ids were wrong |
| 5.5 quality filter | `filter_corpus.py` | superseded |
| 5.5b quality filter v2 | `filter_corpus_v2.py` | done — 11.05M -> 9.70M documents |
| 5.6a exact dedup | `dedup_corpus.py` | done — 9.70M -> 9.09M |
| 5.6b near-duplicate | — | not written, deferred |
| 5.7 court + case key | `enrich_court.py` | done — adds `uid`, `court_level`, `case_key` |
| 5.3b re-carve eval | `carve_eval_v2.py` | done — `data/eval2`, 43,983 held-out ids |
| 5.8 decontamination | `decontaminate.py` | done — 9.09M -> 8.68M |
| 5.9b BNS augmentation | `augment_bns_v2.py` | done — 801,714 documents annotated |
| 5.10b tokenizer | `train_tokenizer.py` | done — `bpe_32768_v2.json`, 38 reserved tags |
| 5.11b pack to shards | `pack_corpus.py` | done — 121 shards, 12.00B tokens |
| upload | `upload_shards.py` | done — private Hub dataset, verified byte-for-byte |
| training | `train.py` | written, rehearsed end-to-end; not yet run at full scale |
| evaluation | `evaluate.py` | written, exercised on a rehearsal checkpoint only |

**[`PIPELINE.md`](PIPELINE.md) is the sequence to follow** — exact invocations,
which script version is final, and where reproducibility is imperfect.
**[`ROUND2.md`](ROUND2.md) is what happens next** — the corpus gap that matters,
the legal-LLM benchmark queue, and the three training changes Round 1 earned.
**[`STORAGE.md`](STORAGE.md) is the disk layout** — what is safe to delete,
what is irreplaceable, and the delete order when space runs short.
**[`TRAINING.md`](TRAINING.md) is the data-training contract** — what the corpus
promises the trainer, what the trainer assumes, and which assumptions cannot be
checked automatically.

## Quick start

**Running the benchmark kit? Stop here and use these three cells instead.**
Most people cloning this repo are doing that, not rebuilding the corpus. The
kit needs three packages and nothing from `requirements.txt`:

```python
!git clone https://github.com/CandyButcher27/legal-slm.git
%cd legal-slm
!pip -q install transformers accelerate bitsandbytes
```

`colab_eval.py` imports exactly `torch`, `transformers` and `bitsandbytes`;
everything else it uses is the standard library. Full instructions are in
[`docs/Colab_Benchmark_Kit.pdf`](docs/Colab_Benchmark_Kit.pdf).

DO NOT `pip install -r requirements.txt` on Colab or any Linux box. That file
is a `pip freeze` of the Windows build machine: it is UTF-16 encoded so pip on
Linux cannot parse it at all, it pins `torch==2.13.0` (a Windows CUDA 13.0
build) over the one the runtime already has, and it contains no
`bitsandbytes`, so every `--load-4bit` model would fail anyway. The line below
is Windows-only for the same reason — note the `.venv/Scripts/pip` path.

### Rebuilding the pipeline, on this Windows machine

```bash
git clone https://github.com/CandyButcher27/legal-slm.git && cd legal-slm
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt

# the corpus is not in git. Pull it from the Hub (needs access to the org):
hf auth login
hf download legalslm/legal-slm-shards --repo-type dataset --local-dir shards

python train.py --shards shards --tokenizer shards/bpe_32768_v2.json     --out ckpt --max-minutes 60 --tiny        # --tiny fits a laptop GPU
```

Read `PIPELINE.md` first, then `CLAUDE.md` for the findings behind the design
decisions. Most of the non-obvious choices in the code exist because something
measurably went wrong; `CLAUDE.md` records what.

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
