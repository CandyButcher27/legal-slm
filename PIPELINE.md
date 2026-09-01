# Legal SLM corpus pipeline — steps, code, and run record

What was run, with which code, in what order, and what it produced. This file
plus `runs/` is the reproducibility record for the corpus.

Corpora are not in git — they are hundreds of gigabytes and regenerable.
Git holds the code, the reports, the logs, and this file. `hf_cache/` is the
root of the tree: given it, every later stage rebuilds.

Environment: Python 3.12.10, venv at `D:\SLM++\.venv`. Always invoke as
`D:\SLM++\.venv\Scripts\python.exe`. The system Python lacks the pinned
torch/datasets/transformers and behaves differently without saying so.

---

## 1. Stage map

| stage | script | invocation | writes | run record |
|---|---|---|---|---|
| 5.0 download | `download_corpus.py` | `python download_corpus.py` | `hf_cache/` (73 GB) | `5.0__reconstructed.json` |
| 5.1 convert Tier A | `build_corpus.py` | `python build_corpus.py` | `data/clean/` (v0, 9 fields) | `5.1__reconstructed.json` |
| 5.1b migrate to schema v1 | `build_corpus_v2.py` | `--migrate` | `data/clean/` **overwritten in place** | `5.1b__reconstructed.json` |
| 5.1c convert Tier B/C | `build_corpus_v2.py` | `--tierbc --cap-tokens 3000000000` | `data/clean/` | `5.1c__reconstructed.json` |
| 5.2 eval blocklist | `build_blocklist.py` | `python build_blocklist.py` | `blocklist_sigs.npy`, `blocklist_nums.json` | `5.2__reconstructed.json` |
| 5.3 carve eval sets | `carve_eval.py` | `--outcome 2000 --statute 500 --ppl-tokens 20000000` | `data/eval/`, `data/heldout_ids.json` | `5.3__reconstructed.json` — **ids are wrong, superseded** |
| 5.5 quality filter v1 | `filter_corpus.py` | `python filter_corpus.py` | `data/filtered/`, `data/filter_report.json` | `5.5__reconstructed.json` |
| 5.5b quality filter v2 | `filter_corpus_v2.py` | `python run_stage.py 5.5b filter_corpus_v2.py` | `data/filtered2/`, `data/rejected/` | *not yet run* |
| 5.6a exact dedup | `dedup_corpus.py` | `python run_stage.py 5.6a dedup_corpus.py` | `data/dedup/`, `dedup_clusters/conflicts.parquet` | *not yet run* |
| 5.6b near-duplicate | *not written* | — | — | — |
| 5.3b re-carve eval | `carve_eval_v2.py` | `python run_stage.py 5.3b carve_eval_v2.py -- --src data/dedup` | `data/eval2/`, `heldout_ids_v2.json` | *not yet run* |
| 5.7 court + case key | `enrich_court.py` | `python run_stage.py 5.7 enrich_court.py -- --src data/dedup` | `data/enriched/` | *not yet run* |
| 5.8 decontamination | `decontaminate.py` | `python run_stage.py 5.8 decontaminate.py -- --src data/enriched --eval data/eval2` | `data/decontaminated/` | *not yet run* |
| 5.10 tokenizer | `train_tokenizer.py` | `python run_stage.py 5.10 train_tokenizer.py -- --src data/decontaminated` | `data/tokenizer/` | *not yet run* |
| 5.11 pack | `pack_corpus.py` | `python run_stage.py 5.11 pack_corpus.py -- --tokenizer data/tokenizer/bpe_32768.json` | `data/shards/` | *not yet run* |

Support code, not pipeline stages:

| script | purpose |
|---|---|
| `run_stage.py` | runs a stage and writes its run record; **the entry point for everything from 5.5b on** |
| `verify_datasets.py` | Hub availability and sizing checks; no outputs |
| `sample_docs.py` | pulls sample documents for inspection |
| `chain_tierbc.py` | waits for the 5.1b process to exit, then launches 5.1c |
| `analysis/audit_filters.py` | the eight measurements behind 5.5b and the 5.6 plan |
| `analysis/backfill_runs.py` | one-time reconstruction of records for 5.0–5.5 |
| `analysis/scratch/` | 35 one-off scripts behind the findings in `CLAUDE.md` |

---

## 2. What each step established

Ordered as the pipeline runs, not as it was discovered.

**5.0 — download.** 18 sources into `hf_cache`, 73 GB. Gated repos needed two
separate steps: `hf auth login` moves 401 to 403, and clicking "Agree and
access repository" on each dataset page moves 403 to 200. Login alone is not
enough. `free-law/Caselaw_Access_Project` and its byte-identical TeraflopAI
mirror are `gated='manual'` and stayed 403. Throughput was misdiagnosed three
times — bandwidth, then Xet — before the real cause turned out to be Modern
Standby sleeping the machine at 5 minutes, fixed with
`powercfg /change standby-timeout-ac 0`.

**5.1 / 5.1b / 5.1c — conversion.** 11.05M documents into 23 parquet files on
the 17-field schema v1. Cleaning is line-level here: boilerplate line removal,
NFKC, whitespace collapse, de-hyphenation across line breaks, and the `NOSPACE`
repair for NyayaAnumana and InLegalLlama, which lose the space after a full
stop about 35 times per 10 documents. Documents over 400k characters are split
at paragraph boundaries rather than dropped.

**5.2 — blocklist.** MinHash plus a numeric fingerprint over 1,572 evaluation
documents, then a contamination scan of 6.15M corpus documents. Result: zero
text contamination.

**5.3 — eval carve-out.** Three sets held out before packing, because
documents cannot be pulled back out of uint16 shards. 41,663 document ids in
`heldout_ids.json`; the packer must skip every one. `heldout_ids.prev.json` is
an earlier run's output, kept because the union matters if anything was ever
trained against the earlier split.

**5.5 — quality filter v1.** 11.05M documents to 8.94M, 18.06B to 16.84B
tokens. Superseded by 5.5b but retained so the comparison stays checkable.

**5.5b — quality filter v2.** Five corrections, each measured before being
applied; the evidence lives in the `filter_corpus_v2.py` docstring and can be
re-derived with `analysis/audit_filters.py`. The largest was that v1 computed
the alphabetic ratio over all characters including whitespace, so heavily
indented sources failed on formatting: 99% of CourtListener's alpha drops and
87% of CFR's pass once whitespace is excluded, and those were the longest
documents in the corpus.

**5.6a — exact dedup.** Hashes the whole document collapsed to one line, so
reformatting cannot defeat a match but any content difference can. Metadata is
merged across each cluster rather than the losers being discarded, which makes
source ordering nearly moot; licence is the exception and is inverted, so the
most restrictive licence in a cluster wins and a permissive copy cannot launder
a research-only restriction. Ordering is by canonical authority — statutes
first — after an earlier draft ranked by metadata richness and wrongly put
statutes below judgments.

On a four-file test subset this found that **India Code is denormalised**:
46,849 documents and 583.0M characters collapse to 30,570 and 41.7M, so 34.75%
of documents but **92.8% of characters** are duplicate. 2,381 of 2,382 clusters
have perfectly consecutive member ids — the source stores one record per
sub-clause while each record carries the entire section text, so Income-tax Act
s.10 appears 2,241 times at 25,806 words. Duplicate pairs were read and
confirmed byte-identical before the result was accepted.

---

## 3. Run records

`runs/` holds one JSON per stage run. `runs/logs/` holds the stdout each stage
produced.

**Captured** records are written by `run_stage.py` and contain the git commit
and dirty flag, the exact argv, package versions, measured duration, exit code,
and a before/after listing of every output directory with parquet row counts.

**Reconstructed** records — every record present today — carry
`"reconstructed": true`. They were rebuilt by `analysis/backfill_runs.py` from
log files, because stages 5.0 to 5.5 ran before git or `run_stage.py` existed.
Their limits are explicit in each file: the timing is the log's modification
time rather than a measured duration, and the commit is the first commit that
tracked the script rather than what was checked out at the time. They are good
evidence, not proof.

One inconsistency worth knowing: the reconstructed timestamps are completion
times and do not always order the way the stage numbers do — the 5.2 blocklist
log is stamped earlier than the 5.1 conversion log. The stage numbering is
logical order; the timestamps are when each log was last written.

---

## 4. Where reproducibility is imperfect

Recorded rather than quietly fixed, because knowing where the record is weak
matters more than claiming it is complete.

**`data/clean` cannot be rebuilt in one command.** Stage 5.1b ran `--migrate`,
rewriting each parquet in place through a `.tmp` file and `os.replace`. The v0
output no longer exists anywhere. Rebuilding means `build_corpus.py`, then
`build_corpus_v2.py --migrate`, then `--tierbc`, in that order. This is the
mistake rule 1 below exists to prevent.

**Downloads are not pinned in code.** `download_corpus.py` calls
`snapshot_download` without `revision=`, so it follows each repo's `main`
branch and a later run could fetch different data. The resolved commit SHAs
were recovered from the cache and are pinned in `data/source_revisions.json`
for all 19 dataset repos, but the downloader does not consume that file yet.

**fastText is patched in site-packages.** `fasttext-wheel` calls
`np.array(probs, copy=False)`, which raises under NumPy 2; four occurrences
were changed to `np.asarray(...)` in the installed package. This is outside git
and outside `requirements.txt`, so a fresh venv fails at the language check in
stage 5.5 until the same patch is applied.

**Git was initialised at stage 5.5b.** The scripts for 5.0–5.5 are committed in
the state they were in at that moment. They were not edited after their runs,
so they do reflect what executed — but that is asserted from working practice,
not proven by history that did not yet exist.

---

## 5. Rules for every stage from here

1. **Never write to an input directory.** Each stage reads one directory and
   writes a new one. In-place migration is what made 5.1 unreproducible.
2. **A materially changed stage becomes a new file with a version suffix**, as
   `filter_corpus_v2.py` did, so the code that produced an existing artifact
   still exists.
3. **Run through `run_stage.py`, never directly.** The script alone does not
   capture the invocation, and the thresholds in the argv decide the output.
4. **Commit before a long run.** `run_stage.py` refuses a dirty tree unless
   given `--allow-dirty`, because a commit hash only identifies the code if the
   tree matches it.
5. **Every filter writes its rejects** with the reason, so a drop decision can
   be audited later without re-running the stage.
6. **Measurement code is code.** Anything that produced a number quoted in a
   plan or a decision belongs in `analysis/`, not in a shell heredoc. Thirty-five
   such scripts were nearly lost to a temp directory being cleared.

### Running a stage

```bash
git add -A && git commit -m "..."          # rule 4
python run_stage.py 5.6 dedup_corpus.py -- --threshold 0.80
```

The record lands in `runs/5.6__<timestamp>.json`. To see what a past run did,
read its record; to see what it printed, read `runs/logs/`.
