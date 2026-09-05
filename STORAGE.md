# Local storage layout

Where things live on the build machine, what is safe to delete, and what is
genuinely irreplaceable. Reorganised after Round 1, on 2026-09-04.

```
D:\SLM++\
├─ hf_cache/                 73 G   raw HF downloads — THE ROOT
├─ data/
│  ├─ base/                         version-independent, shared by every round
│  │  ├─ clean/              25 G   converted corpus, schema v1
│  │  ├─ eval2/             288 M   held-out evaluation sets
│  │  ├─ tokenizer/         5.6 M   bpe_16384, bpe_32768, bpe_32768_v1
│  │  └─ tokenizer_v2/      2.3 M   bpe_32768_v2  ← the shipped one
│  ├─ r1/                           Round 1 lineage, SHIPPED 2026-09-04
│  │  ├─ reports/                   eval outputs — tracked in git
│  │  ├─ eval_gen/                  generation prompts + per-model outputs
│  │  ├─ logs/                      console output from eval runs
│  │  ├─ decontaminated/     21 G   input to r2
│  │  ├─ augmented/          21 G   what r1/shards was packed from
│  │  ├─ shards/             23 G   12.198B tokens — also on the Hub
│  │  └─ sample_release/    766 M   4 v1 shards + v1 tokenizer, for coworkers
│  ├─ r2/                           Round 2 lineage — empty until the work starts
│  ├─ scratch/                      REGENERABLE. Delete these first, always.
│  │  ├─ enriched/           22 G
│  │  ├─ rejected/          1.6 G
│  │  └─ rehearsal/                 throwaway validation artifacts
│  └─ *.json                        reports and id lists — tracked in git
└─ .git/                     20 M
```

## The rule the layout encodes

**`scratch/` is disposable. `base/` and the current round are not. Anything
already on the Hub is a copy rather than an original.**

Every directory except three is a cache of a computation whose code is
committed. Deleting one costs compute; it does not cost information.

## The three things that are actually irreplaceable

**`hf_cache/`** — several Tier A sources are gated behind manual approval that
took days to obtain. Re-downloading is not simply a matter of time.

**`data/base/eval2/`** — carved with a fixed seed from a specific corpus state.
A re-carve produces *different* held-out documents, which would silently
invalidate every comparison already made: the training BPB trace, the
predecay-vs-final delta, and the external benchmark. It is 288 MB and it is the
most valuable directory on the machine per byte.

**`data/base/tokenizer_v2/bpe_32768_v2.json`** — without this exact file the
shards are noise. `bpe_32768_v1.json` is 32,768 wide too and loads without
error, producing fluent nonsense. Both are kept, named so they cannot be
confused.

## Delete order, when space is needed

1. `scratch/*` — regenerable in sequence from `base/clean`
2. `r1/shards` — verified byte-for-byte on the Hub, re-downloadable
3. `r1/augmented` — once `r2/augmented` exists and verifies
4. `base/clean` — only if desperate; rebuilding costs the whole Tier B/C
   conversion from `hf_cache`

`filtered2` (23 G) and `dedup` (22 G) were deleted on 2026-09-04 under rule 1.
They rebuild from `base/clean` with `filter_corpus_v2.py` then `dedup_corpus.py`.

## Budget for a round

A full round writes roughly 45 G: a new `augmented` (~21 G) and new shards
(~24 G). Keep 50 G free before starting, or the pack fails at hour two.

## Two hazards worth knowing

**Script defaults are historical.** Every `SRC`/`OUT` constant in the stage
scripts still names the pre-reorganisation path (`data/decontaminated`,
`data/enriched`, and so on). They were left alone deliberately: those constants
match the paths recorded in `runs/*.json`, so changing them would make the run
records read as though they described something else. **Every invocation in
`PIPELINE.md` passes paths explicitly, and yours must too.** Running a stage
bare will write to a directory that no longer exists.

**`.gitignore` is deny-all under `data/`, with narrow exceptions.** The previous
version listed stage directories by name and went stale the instant they were
reorganised — at which point `git add -A` would have tried to ingest 90 GB. It
now excludes `data/*` and re-admits only the tokenizers and the JSON reports,
plus path-independent rules for `*.pt`, `*.bin` and `*.parquet`. That last set
exists because 1,380 MB of checkpoints and shards were once committed by a
careless `git add -A`, and GitHub rejects anything over 100 MB.

## Keeping .git small

`filter-branch` leaves a backup ref at `refs/original/refs/heads/main` which
pins every object it was supposed to strip. After the Round 1 history rewrite,
`.git` sat at 3.7 GB with a 1.35 GiB pack while the remote held 13 MiB. The fix:

```bash
git update-ref -d refs/original/refs/heads/main
git reflog expire --expire=now --expire-unreachable=now --all
git gc --prune=now --aggressive
```

That took it to 20 MB with all 93 commits intact. Run it after any history
rewrite, and check `git count-objects -vH` rather than trusting `gc` alone.

## data/eval was deleted on 2026-09-05

The FIRST held-out set, carved by `carve_eval.py` before deduplication. 369 MB,
removed after measuring it against `data/base/eval2` rather than trusting the
note that superseded it:

| | data/eval (v1) | data/base/eval2 (v2) |
|---|---|---|
| carved | before dedup | after dedup, by `carve_eval_v2.py` |
| `statute_id` ids | **absent — all null, 1 distinct value across 500 items** | real corpus uids |
| `ppl_statutes` | 5,374 docs / 88.1M chars / **37.6% duplicate** | 1,894 / 2.2M / 0% |
| `ppl_indian_legal` | 10,298 docs / **24.3% duplicate** | 15,080 / 0% |
| held-out list | `heldout_ids.json` — **zero overlap with v2** | `heldout_ids_v2.json` |

The statutes slice is the clearest reason. v1 carries the India Code
denormalisation intact: the Income-tax Act "Definitions" section appears **579
times**, "Incomes not included in total income" 149 times. Scoring bits per byte
on it would largely measure compression of a few massively repeated documents
rather than statutory language — 41x the characters for 1.8x the unique content.
And v1's `statute_id` items carry no id at all, so held-out exclusion against
them is not merely wrong but impossible.

Nothing read it. Every published Round 1 number used eval2, recorded in
`eval_report.json`, `benchmark.json` and `eval_detail.json`, and
`pack_corpus.py` excludes on `heldout_ids_v2.json` — verified: **43,983 of
43,983 eval2 documents appear in that list, 100% across all six files.** The
`data/eval` strings in `runs/*.json` are `run_stage.py`'s hard-coded `WATCH`
list of directories to snapshot, not an input to any stage.

`carve_eval.py` remains in git if the v1 carve ever has to be re-derived.

TRAP WORTH KNOWING: eval2 items carry TWO id fields — `uid`
(`indiacode__central_acts#00000000`) and `id` (`indiacode:central_acts:0`).
`heldout_ids_v2.json` uses the `uid` form, and `statute_id.json` stores that
form under the key `id`. Matching on the wrong field returns 0% and looks
exactly like contamination. This is the same two-id-schemes confusion that
produced the original stage 5.3 defect.

## Report files, and which may leave the machine

`data/r1/reports/` holds the evaluation outputs. They differ in what they may
carry:

| file | contains | shareable |
|---|---|---|
| `results.json`, `RESULTS.md` | aggregate scores only | yes |
| `benchmark.json` | aggregate BPB only | yes |
| `eval_report.json` | aggregate scores only | yes |
| `bns_probe.json` | scores plus IPC/BNS section numbers | yes |
| `eval_detail.json` | **evaluation TEXT plus per-item model answers** | **no** |

`eval_detail.json` is the exception and the reason it carries a `WARNING` field
as its first key. Its `outcome` task quotes NyayaAnumana judgments, which is
gated-source text — the same reason `data/base/eval2` and
`legalslm/legal-slm-eval` are private. Generate it with `--tasks statute` alone
if the output needs to be shared: India Code is public.
