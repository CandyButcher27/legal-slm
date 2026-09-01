# Legal SLM corpus pipeline — reproducibility record

Every stage, the script that runs it, the exact invocation, and what it wrote.
Stages are numbered to match the Data & Execution Plan.

Corpora are **not** in git — they are hundreds of gigabytes and regenerable.
What git holds is the code, the reports, and this file. `hf_cache/` is the
root of the whole tree: given it, every later stage can be rebuilt.

Environment: Python 3.12.10, venv at `D:\SLM++\.venv`. Always invoke as
`D:\SLM++\.venv\Scripts\python.exe`, not the system Python — the system Python
lacks the pinned torch/datasets/transformers and will silently behave
differently.

---

## Stage map

| stage | script | invocation | writes |
|---|---|---|---|
| 5.0 download | `download_corpus.py` | `python download_corpus.py` | `hf_cache/` (73 GB) |
| 5.1 convert, Tier A | `build_corpus.py` | `python build_corpus.py` | `data/clean/*.parquet` (v0 schema, 9 fields) |
| 5.1b migrate to schema v1 | `build_corpus_v2.py` | `python build_corpus_v2.py --migrate` | `data/clean/*.parquet` **overwritten in place** |
| 5.1c convert, Tier B/C | `build_corpus_v2.py` | `python build_corpus_v2.py --tierbc --cap-tokens 3000000000` | `data/clean/*.parquet` |
| 5.2 eval blocklist | `build_blocklist.py` | `python build_blocklist.py` | `blocklist_sigs.npy`, `blocklist_nums.json` |
| 5.3 carve eval sets | `carve_eval.py` | `python carve_eval.py --outcome 2000 --statute 500 --ppl-tokens 20000000` | `data/eval/`, `data/heldout_ids.json` |
| 5.5 quality filter (v1) | `filter_corpus.py` | `python filter_corpus.py` | `data/filtered/`, `data/filter_report.json` |
| 5.5b quality filter (v2) | `filter_corpus_v2.py` | `python filter_corpus_v2.py` | `data/filtered2/`, `data/rejected/`, `data/filter_report_v2.json` |
| 5.6 dedup | *not written* | — | `data/dedup/` |
| 5.7 case clustering | *not written* | — | — |
| 5.8 tokenizer | *not written* | — | — |
| 5.9 pack | *not written* | — | `data/shards/` |

Helpers, not pipeline stages: `verify_datasets.py` (availability checks, no
outputs), `sample_docs.py` (inspection), `chain_tierbc.py` (waits for the
migrate process, then runs 5.1c).

---

## Provenance caveats

These are the places where the record is imperfect. They are recorded rather
than quietly fixed, because knowing where reproducibility is weak matters more
than claiming it is total.

**`data/clean` cannot be rebuilt in one command.** Stage 5.1b was run with
`--migrate`, which rewrote each parquet in place through a `.tmp` file and
`os.replace`. The v0 output no longer exists anywhere. Rebuilding `data/clean`
from scratch means running `build_corpus.py`, then `build_corpus_v2.py
--migrate`, then `--tierbc`, in that order. This is exactly the pattern to
avoid from here on: **every later stage writes to a new directory**.

**fastText is patched in site-packages.** `fasttext-wheel` calls
`np.array(probs, copy=False)`, which raises under NumPy 2. Four occurrences were
changed to `np.asarray(...)` in the installed package. This lives outside git
and outside `requirements.txt`; a fresh venv will fail at the language check in
stage 5.5 until the same patch is applied.

**Git was initialised at stage 5.5b**, after stages 5.0–5.5 had already run.
The scripts for those stages are committed in the state they were in at that
moment. `build_corpus.py`, `build_corpus_v2.py` and `filter_corpus.py` were not
edited after their runs, so they do reflect what executed — but this is
asserted from working practice, not proven by a commit history that did not yet
exist.

**`carve_eval.py` was run more than once.** `data/heldout_ids.prev.json` is the
earlier run's output, kept because the packer must exclude the union if any
model was ever trained against the earlier split.

**Stage 5.5 (v1) is superseded but retained.** `filter_corpus.py` and
`data/filtered/` are kept so that the v1 → v2 comparison stays checkable. See
the `filter_corpus_v2.py` docstring for the five corrections and the
measurements behind each.

---

## Rules for stages from here on

1. **Never write to an input directory.** Each stage reads one directory and
   writes a new one. In-place migration is what made 5.1 unreproducible.
2. **A materially changed stage becomes a new file with a version suffix**,
   as `filter_corpus_v2.py` did, so the code that produced an existing
   artifact still exists.
3. **Record the invocation, not just the script.** Arguments and thresholds
   decide the output; `run_stage.py` captures them automatically.
4. **Commit before a long run**, so the commit hash in the run record points
   at code that actually exists in history.
5. **Every filter writes its rejects** with the reason, so that any drop
   decision can be audited later without re-running the stage.
