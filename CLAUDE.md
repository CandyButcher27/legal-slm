# SLM++

Small-language-model coursework and experiments. Two active threads: a
two-phase "GPT-2 from scratch" assignment, and dataset sizing work for a
future pretraining corpus choice.

## Layout

```
D:\SLM++
├─ gpt2\gpt2\           the assignment (self-contained, has its own README)
│  ├─ src\mini_gpt2\    phase1.py + phase2.py are the ONLY editable files
│  ├─ tests\            5 test files, 32 tests, fully visible
│  └─ handouts\         phase_1.pdf, phase_2.pdf
├─ Lectures\
├─ verify_datasets.py   HF corpus token-availability checker
└─ requirements.txt
```

## Environment

- Python 3.12.10, venv at `D:\SLM++\.venv`
- torch 2.13.0+cu130, datasets 5.0.1, huggingface_hub 1.27.0, transformers 5.15.0
- Windows 11. The console is cp1252: printing Devanagari/Gujarati raises
  `UnicodeEncodeError` unless you call
  `sys.stdout.reconfigure(encoding="utf-8", errors="replace")` first.
- The HF cache cannot use symlinks on this machine (warns, still works).

## gpt2 assignment

Both phases are complete and all 32 tests pass, including the two `slow`
overfit checks.

```bash
cd D:\SLM++\gpt2\gpt2
python -m pytest -q                       # full suite
python scripts/train_demo.py --phase 1 --steps 100
```

Originals of the unimplemented scaffolds are preserved as
`src\mini_gpt2\phase1_old.py` and `phase2_old.py` for diffing against the
filled-in versions. Do not delete them without asking.

### Contract details the tests enforce

- Attribute names in phase1 and phase2 must match exactly — the parity tests
  call `load_state_dict(..., strict=True)` across the two phases.
- Phase 2's causal mask must be `register_buffer(..., persistent=False)` so it
  stays out of the `state_dict` and parity loading still works.
- The token embedding must be the only vocabulary-sized parameter; logits are
  tied weights, never a separate `lm_head`.
- Phase 1 attention must gate SDPA dropout on `self.training`, or eval-mode
  parity with Phase 2 fails.
- Overlong-context errors must be `ValueError` containing the word "context";
  tests match on it with `(?i)context`.
- Phase 2 has an AST check banning ~17 high-level calls (`F.linear`,
  `F.softmax`, `nn.Linear`, `F.scaled_dot_product_attention`, ...). Allowed:
  `masked_fill`, `nn.init.*`, `torch.rand_like`, `gather`, `tril`, `arange`.

## Dataset verification

`verify_datasets.py` estimates token availability without downloading corpora.
Findings that cost real debugging time:

- A `.py` in the repo does NOT mean the dataset is dead. What matters is
  whether data files sit next to it:
  - script-ONLY repos are dead on `datasets` >= 3.0 (`RuntimeError: Dataset
    scripts are no longer supported`): `ncbi/pubmed`, `pmc/open_access`.
    Use `MedRAG/pubmed` (1,166 plain JSONL shards, 70 GB) instead.
  - script + data files still load fine on datasets 5.0.1, because the loader
    resolves `data/` and `dataset_info.json` and never runs the script:
    `TomTBT/pmc_open_access_section` and `_xml` both stream normally via
    `load_dataset(rid, "commercial", split="train", streaming=True)`.
- `dataset_info.json` inside a repo gives EXACT `num_examples` and `num_bytes`
  per subset with no download and no datasets-server guessing. Always check for
  it before falling back to estimates.
- `AutoTokenizer.from_pretrained("gpt2")` FAILS on transformers 5.15.0
  ("Couldn't instantiate the backend tokenizer ... need sentencepiece or
  tiktoken"). Use `"openai-community/gpt2"`, which loads clean (vocab 50257).
- Never size a corpus from repo file bytes — that is compressed size. Use
  `num_bytes_memory` from datasets-server.
- `bytes/4` as a token proxy only holds for English. Measured bytes/token
  under GPT-2 BPE: English 4.27, Devanagari 1.69.
- datasets-server returns `partial: true` for large corpora. `num_rows` is
  only what it converted. `estimated_num_rows` is better but is sometimes just
  a copy of the partial count (it is, for MedRAG/pubmed). Cross-check against
  raw file bytes / avg record bytes — `tier3_rowcount_from_files()` does this.
- Sangraha is NOT gated. `verified`/`unverified` configs use bare language
  codes (`hin`, `mar`, `guj`); only `synthetic` uses `hin_Deva`-style splits.

## Option C: Indian legal — availability verified 2026-08

Bottom line (SUPERSEDED — see the 2026-08-27 recheck sections below, which
raise this to ~6.70B once InLegalLlama-CPT and the unlisted org repos are
counted, and correct the BNS claim): ~3.9B tokens of usable text (3.4B HF text
+ ~0.5B from SC PDFs). Traps found while measuring:

- `labofsahil/Indian-Supreme-Court-Judgments` (also mirrored as `salman14/...`
  and `balamurugan205799/...`) advertises 130 GB, but that is 70.9 GB of `.tar`
  plus 59.6 GB of `.zip` containing **PDFs**. Its parquet holds metadata only
  (title, judge, citation, `raw_html` of a language dropdown) — 42,846 rows,
  ZERO judgment text. The tar and zip trees are the SAME content in two formats
  (zip/tar byte ratio 0.90), so do not add them.
  Measured 2026-08: the PDFs DO carry a digital text layer at every year
  sampled (1950, 1985, 2010, 2024 — 1,800-2,700 chars/page, pypdf extracts
  cleanly), so no OCR is needed. But the volume is small: only **42,837 English
  PDFs** across 1950-2025, averaging 9,458 tokens/judgment =>
  **~0.4-0.5B tokens**, not the ~32B a bytes/4 proxy would claim. The 22.4 GB
  of English PDF bytes are mostly page images, at 0.0227 tokens per PDF byte.
  The regional tree (48.3 GB) is Hindi/Punjabi/etc. translations of the same
  judgments — relevant to Option A, not to English legal.
- `Immanuel30303/Indian-High-Court-Judgments-all` — 5,500,540 rows, 19.85 GB
  uncompressed. Schema is `['instruction','output']`: instruction-tuning data,
  not a raw pretraining corpus. Measured 556 tok/row on `output` alone =>
  ~3.1B tokens; ~4.8B if you also concatenate the `instruction` side.
- `sukantan/nyaya-acts` — 53,788 sections (measured 899 tok/row => 48.4M tok) of Indian central acts (India Code
  scrape) with real structure (`act_short_title`, `section_number`,
  `section_content`). General statutes, NOT BNS-specific.
- `jayadityagandham9/ILDC_35k_COMPLETE` 38,904 rows / ~180M tok;
  `ninadn/indian-legal` 7,130 rows / ~50M tok;
  `sujantkumarkv/indian_legal_corpus` 1,288 rows / ~5M tok.
- `Exploration-Lab/IL-TUR` and `opennyaiorg/InJudgements_dataset` exist but
  datasets-server returns 401 — size them by another route.
- `law-ai/InLegalBERT` is a **model** repo. `dataset_info()` raises
  `RepositoryNotFoundError` (401) on it; use `model_info()`. Its 27 GB training
  corpus is NOT published as an HF dataset — do not plan around it.
- BNS by NAME is absent: hub searches for "Bharatiya Nyaya Sanhita", "Nyaya
  Sanhita", "Bharatiya Sakshya" and "Nagarik Suraksha" all return NO datasets.
  Do NOT conclude from that search alone that BNS text is unavailable — see the
  correction below.

### CORRECTION: BNS statute text IS on the Hub (checked 2026-08-27)

An earlier pass in this project counted repo file sizes, found ~2M tokens, and
concluded "no BNS bare act exists". Both halves were wrong, and the error came
from sizing repos without opening their columns.

- `*/IPC_and_BNS_transformation` (four byte-identical mirrors, md5
  `9d3f5c9de5526bb1`; use `nandhakumarg/`) is 563 rows of `prompts` + `response`.
  The `response` column is a PYTHON REPR, not JSON — parse it with
  `ast.literal_eval`, not `json.loads`. Every row carries six fields with NO
  nulls: `IPC Section`, `IPC Heading`, `IPC Descriptions`, `BNS Section`,
  `BNS Heading`, `BNS description`.
- `BNS description` holds real statute text. It covers 343 of the 358 BNS
  sections (96%, 86.8K tokens), paired with 92.5K tokens of IPC section text.
  So this file doubles as the BNS bare act and as the RAG index source.
- 563 IPC sections map onto 459 BNS sections: the reform consolidated many to
  one (BNS 127 absorbs 9 IPC sections, BNS 181 absorbs 7). 28 rows are marked
  "Repealed in BNS" — valuable negative training signal.
- The REAL gap is structural, not missing text: the file is keyed by IPC
  section, so offences BNS created fresh have no row. The 15 absent sections
  include s.111 organised crime, s.112 petty organised crime and s.113
  terrorism. Whether those matter in practice is unknown — we have no data on
  what the model will be asked — so the reason to add them is that they are
  offences BNS created fresh and the mapping file structurally cannot contain
  them, not that they are expected to come up. Hand-add them.

Token accounting, de-duplicated (the earlier ~2M was a naive sum):

- `iamhimanshu95/bns-statutory-triage-sft` — `final_dense` (2,219 rows) and
  `skipped` (261) PARTITION `raw` (2,480) exactly; they are processing stages,
  not three datasets. Naive sum 1.81M -> 1.14M de-duplicated by scenario.
- plus `BNS_IPC_Enriched.csv` 78.6K (468 rows) and IPC_and_BNS_transformation
  287.5K (563 rows) = **1.51M tokens total**, not 2M.
- `load_dataset` on `iamhimanshu95/...` raises `DatasetGenerationError` (mixed
  schemas across the files). Load each file individually.

LESSON: repo file listings and datasets-server row counts do not reveal what is
inside a column. When a dataset matters, open a record before declaring what it
does or does not contain.

## Verified by real shard download (2026-08)

Downloaded one parquet/arrow shard per split and tokenised it, rather than
trusting streamed heads. Supersedes the earlier estimates.

| split | rows | tok/row | bytes/tok | dup% | tokens |
|---|---|---|---|---|---|
| sangraha verified/hin | 16.09M | 2,983 | 1.69 | 1.7% | 48.0B |
| sangraha verified/mar |  5.29M | 3,504 | 1.69 | 0.0% | 18.5B |
| sangraha verified/guj |  3.71M | 5,417 | 1.01 | 0.0% | 20.1B |
| sangraha verified/eng | 17.48M |   654 | 4.15 | 0.06% | 11.4B |
| PMC section (3 subsets) | 5.21M | 6,358 | 4.46 | 0.0% | 33.1B |

- Sangraha hi+mr+gu = **86.6B**, not the 72B first estimated. The error was
  reusing Hindi tok/row for mar/guj; Gujarati is nearly 2x longer per row.
- `estimated_num_rows` runs ~8% LOW vs real shard counts (ratio 1.08-1.09
  across all three languages). It errs low; `num_rows` errs catastrophically low.
- Sangraha `eng` exists (50 shards of ~600 MB, 349,526 rows each = 17.48M rows)
  but rows are SHORT: 654 tok/row vs 2,983 for hin, so English = 11.4B only.
  Row counts look balanced against hin; token counts are ~4x apart.
  Its `estimated_num_rows` (15.02M) runs 16% low, worse than the Indic 8%.
- Gujarati bytes/token 1.01 means GPT-2 BPE fragments it to near byte level.
  That 20.1B is a tokenizer artifact and will shrink a lot under a custom BPE.
- Data is clean. Within-shard duplicates, exact vs whitespace/case-normalised:
  hin 1.67%/1.67%, mar 0%/0%, guj 0%/0%, eng 0.03%/0.06%. Normalisation adds
  nothing for the Indic scripts (no case distinction, whitespace already
  normalised upstream) and only doubles a negligible rate for English.
  Empty rows ~0% everywhere. PMC drops ~10% of articles as under 200 chars.
  CAVEAT: within-shard only (~1-2% of each corpus). Cross-shard redundancy is
  untested and would need a MinHash pass; treat these as lower bounds.
- Pick shards by index, not by smallest size: the last shard of a repo is
  often partial (PMC 00198 had 9,674 rows vs ~17k typical).

## Legal_SLM_Plan.pdf catalogue — checked 2026-08-27

Source: the Legal_SLM_Plan.pdf in the user's Downloads (17 pp, 88 links).
Plan targets a 300M legal model, ~6-8B tokens, data freeze 30 Aug 2026.

Overlap with what we had already checked is small (3 of 9). The plan and our
own measurements agree that open Indian legal text is ~1.5-2.5B (plan) vs
~3.9B (measured) — both well under the 6B a 300M model needs, which is why the
plan pivots to "legal English with an upsampled Indian slice".

Gating status (blocks work until `hf auth login`):
- `gated='auto'` (instant on login): NyayaAnumana, IL-TUR, InJudgements,
  LegalSeg, aalap, InLegalNER. All returned 401 unauthenticated.
- `gated='manual'` (human approval, can take days): BOTH
  `free-law/Caselaw_Access_Project` AND `TeraflopAI/Caselaw_Access_Project`.
  The plan implies the TeraflopAI mirror avoids the gate; it does NOT — the two
  are byte-identical at 38.07 GB. Request access early or substitute
  pile-of-law courtlisteneropinions.
- Not gated: pile-of-law, open-australian-legal-corpus, all Tier C.

Script-based, so dead on datasets 5.0.1 (`RuntimeError: Dataset scripts are no
longer supported`):
- `pile-of-law/pile-of-law` — BUT the `.xz` files load directly via
  data_files="hf://datasets/pile-of-law/pile-of-law/data/train.<subset>.jsonl.xz".
  Note the subset names have NO underscore: `courtlisteneropinions.0`, not
  `courtlistener_opinions`. 44.1 GB total .xz; the plan's recommended subsets
  are 23.0 GB of that.
- `coastalcph/multi_eurlex` — worse: its only data file is
  `data/multi_eurlex.tar.gz`, so with the script dead there is no supported
  load path. Treat as unavailable.

Measured tok/row (GPT-2 BPE, streamed samples):
- open-australian-legal-corpus 9,336 tok/row, 3.86 B/tok (split is `corpus`,
  NOT `train`)
- pile-of-law/uscode 1,111,280 tok/row (rows are whole USC titles)
- pile-of-law/eurlex 2,317 tok/row, 5.03 B/tok
- L-NLProc/VidhikDastaavej 14,619 tok/row over 11,825 rows = ~173M
- TathyaNyaya NyayaFacts 2,345 tok/row over 25,431 rows = ~60M

## Tier A measured after gated access granted (2026-08-27)

Gating is TWO steps: `hf auth login` authenticates (401 -> 403), then you must
click "Agree and access repository" on each dataset page (403 -> 200). Login
alone is NOT enough. CAP (`free-law` and `TeraflopAI`, byte-identical mirrors)
is `gated='manual'` and stayed 403 pending human review.

NyayaAnumana-Classification-Data: 7 zips / 52.20 GB uncompressed, 0.217
tokens/byte (4.6 B/tok). The zips are NOT independent corpora — `binary_*` and
`ternary_*` are the same cases relabelled, and train/dev/test are splits of one
collection. Worse, the CSVs INSIDE a zip are nested supersets:
  CJPE_ext_SCI_multi_wo_RoD.csv                      565 MB  (SCI only)
  CJPE_ext_SCI_HCs_multi.csv                       6,070 MB  (SCI + HCs)
  CJPE_ext_SCI_HCs_Tribunals_daily_orders_multi.csv 8,387 MB (everything)
So the corpus is the LARGEST CSV alone = ~1.82B tokens. Counting all zips gives
11.33B and counting one zip gives 4.95B; both are wrong. ~1.8B confirms the
plan's own "1.5-2.5B est." — the first plan figure that verified rather than
needing correction. Download only `binary_multi_train.zip` and extract only the
`..._daily_orders_multi.csv` member.

IL-TUR (8 configs, all splits non-partial): cjpe/multi_train 32,305 rows /
978 MB ~= 213M tokens (cjpe/single_train measured 6,862 tok/row); lsi/train
42,750 rows / 338 MB; bail/train_all 123,742 rows / 1,034 MB (overlaps
train_specific); summ/train 7,030 rows / 225 MB. Train splits total ~2.7 GB
~= 590M tokens BEFORE removing internal overlap.

InJudgements: 11,970 rows / 596 MB, 12,460 tok/row => ~130-150M tokens.

OVERLAP WARNING: NyayaAnumana, ILDC/CJPE and IL-TUR's cjpe splits are all built
from Indian Kanoon scrapes of the same courts. They overlap rather than add.
Realistic unique Indian slice is ~2B tokens, NOT the sum of catalogue rows.

## Cross-dataset MinHash on Indian legal corpora (2026-08-27)

125,013 docs sketched across NyayaAnumana-SCI, IL-TUR cjpe, ILDC-35k,
InJudgements. 64 perms, 16x4 LSH bands, verified at >=0.8 Jaccard, Union-Find
so the figure counts removable DOCUMENTS not pairs. 38.23% removable overall.

  IL-TUR/multi_train   32,086 / 32,086  (100.0%) overlap with another source
  IL-TUR/single_train   5,082 /  5,082  (100.0%)
  IL-TUR/test           1,517 /  1,517  (100.0%)
  ILDC-35k             38,685 / 38,685  (100.0%)
  InJudgements              0 / 11,970  (  0.0%)
  NyayaAnumana-SCI          0 / 35,673  (  0.0%)

- IL-TUR `cjpe` and ILDC-35k are THE SAME CORPUS, 100%. The plan lists them as
  separate Tier A rows; drop ILDC, it adds zero unique tokens.
- IL-TUR's CJPE `test` split lies wholly INSIDE ILDC's train split. Holding out
  test per-dataset is not enough — exclude it from every source or the
  benchmark is contaminated.
- NyayaAnumana and InJudgements are genuinely disjoint. Verified three ways
  after the strided-sketch confound was suspected (Nyaya mean 15,737 chars vs
  ILDC 24,307, so different strides could cause false negatives): full-shingle
  Jaccard median 0.003 / max 0.323, containment median 0.011 / max 0.511, and
  the LSH run over all docs. ID sets are incomparable by construction
  (`SupremeCourt_2005_285` vs `2020_1`) so that check proved nothing.

CORRECTION: an earlier claim in this session that the Indian slice was
"~2-3B unique, not ~6B" was WRONG. Redundancy is confined to the IL-TUR/ILDC
pair. Unique Tier A is ~6.4B tokens, close to the catalogue sum.

METHOD NOTE: strided MinHash sketches (fixed shingle cap across variable-length
docs) produce FALSE NEGATIVES when comparing differently-preprocessed corpora,
because different lengths give different strides and sample different
positions. False positives are not possible, so a 100% match stands regardless;
only near-zero results need the full-shingle re-check.

## High Court set overlap — the last large gap, closed (2026-08-27)

`Immanuel30303/Indian-High-Court-Judgments-all` (3.10B tokens, the single
largest Indian entry) was MinHashed against 90,000 reference documents:
60,000 from `InLegalLlama-CPT` (which contains 100k HC documents) and 30,000
from NyayaAnumana's all-courts CSV.

  near-identical (Jaccard >= 0.8)      0 / 15,000  (0.00%)
  fragment (containment >= 0.7)        0 / 15,000  (0.00%)

Two measures were needed because HC rows average 556 tokens while the
reference judgments average ~2,500 — a genuine excerpt would score low Jaccard
but high containment. Both came back zero.

The zero has real statistical power: reference coverage of InLegalLlama was
43%, so a 50% overlap would have produced ~3,200 hits. Substantial duplication
is ruled out, not merely unobserved. The likely reason is the schema — the HC
set is `instruction`/`output` shaped, i.e. short generated Q&A about judgments
rather than judgment text, so it is textually distinct despite covering the
same courts.

FINAL Indian legal totals: ~6.72B all-in, ~3.62B counting raw pretraining text
only (i.e. excluding the 3.10B SFT-shaped HC set). Use ~3.62B when the question
is "how much raw legal text do we have"; ~6.72B only if instruction-shaped data
counts as pretraining input.

Rough totals: Sangraha verified hi+mr+gu ~72B tokens (~121B with unverified);
MedRAG/pubmed abstracts ~7.6B; PMC full text (`pmc_open_access_section`, all
three licence subsets, 5.21M articles / 139.9 GB) ~32B, of which the
`commercial` subset alone is ~23B. Indic figures are upper bounds under
GPT-2's BPE. PMC measured 4.41 bytes/token, 7,768 tok/article (sections plus
`body`, verified non-overlapping on a 100-row sample of `commercial`).

## Deduplication — stage 5.6a design and findings (2026-09-02)

`dedup_corpus.py` implements exact dedup. Two passes over the data with a sort
between: hashes only in pass 1 (metadata for 8.9M rows would cost ~1 GB on a
machine with 3 GB free), metadata fetched in pass 2 for clustered rows only,
survivors written in pass 3.

- The hash covers the WHOLE document collapsed to one line. `re.sub(r"\s+"," ")`
  matches newlines, so a 62-line statute becomes one string with the same word
  count — verified on the Customs Tariff Act 1975 record: 14,841 chars / 62
  newlines / 2,613 words in, 14,840 / 0 / 2,613 out. Reformatting therefore
  cannot defeat a match; any content difference can, which is 5.6b's job.
- The digest is stored as two `uint64` columns, not bytes. Bytes force an
  object-dtype array and a Python comparison per row; two integer columns keep
  the sort and run-detection vectorised at 9M rows.
- Both level-3 (whitespace + case) and level-4 (also curly quotes, en/em
  dashes) hashes are computed every run and the delta is reported, so the
  choice is settled by measurement. On the four-file test subset level 4 merged
  ZERO additional clusters.

### Metadata is merged, not discarded

Within a cluster the texts are identical, so `court` can be taken from one copy
and `outcome` from another losslessly. This removes almost all the stakes from
the source ordering, which now decides only which `id`/`source` label the
survivor carries plus tie-breaks on conflicting fields, all logged to
`data/dedup_conflicts.parquet`.

LICENCE IS INVERTED: the most restrictive licence in a cluster wins. Four
licences are in play and `research (see card)` sits on four files; taking
"first non-null by rank" there would silently launder a restriction.

### Ordering is by canonical authority, not metadata richness

An earlier draft ranked sources by which had `court`/`url` populated, which put
statutes BELOW judgments. That was wrong twice: it would let a judgment's
reproduction of a section outrank the section itself, and it contradicts the 3x
sampling weight the plan gives statutes. Since merging removed the
metadata-loss concern, the only criterion left is which copy is the source of
record.

    statutes (indiacode, ipc_bns_map) -> injudgements -> nyayaanumana ->
    inlegalllama -> iltur -> tathyanyaya/vidhik -> highcourt ->
    global statutes -> global judgments -> fineweb_edu

### India Code is denormalised — the largest finding so far

Measured on the four-file test subset:

    indiacode  before  46,849 docs  583.0M chars  ~132.5M tokens
               after   30,570 docs   41.7M chars  ~  9.5M tokens
               34.75% of documents removed -> 92.8% of CHARACTERS removed

2,381 of 2,382 clusters (100.0%) have perfectly consecutive member ids. The
source stores one record per sub-clause but each record carries the ENTIRE
section text, so a section with 2,241 sub-clauses appears 2,241 times in full.

    Income-tax Act s.10 "Incomes not included in total income"  25,806 w x 2,241
    Income-tax Act s.2  "Definitions"                           13,359 w x   579
    Merchant Shipping Act "Penalties"                            8,279 w x   316

Untreated, one section would appear 2,241 times in training. The earlier
~48M-token estimate for India Code was wrong in both directions: the converted
corpus is 132.5M tokens and the unique content is 9.5M. Duplicate pairs were
read and confirmed byte-identical before the result was accepted.

The same shape as the High Court set (16.2% of documents, 34.5% of characters):
in both, the duplicated documents are the long ones. Do not size dedup impact
from document counts.

## Evaluation integrity — BROKEN, found 2026-09-02

Only `carve_eval.py` references `heldout_ids.json`. Neither `filter_corpus_v2.py`
nor `dedup_corpus.py` reads it. The original design excluded held-out documents
only at pack time, which is sound alone but not once dedup exists.

### The statute_id exclusion points at the wrong documents

`carve_eval.py:193` does `held.add(f"indiacode:central_acts:{num}")` where `num`
is the SECTION NUMBER from `sukantan/nyaya-acts`, while corpus ids are ROW
INDICES assigned by `build_corpus.py`. The two numbering schemes overlap
numerically, so the ids look valid and are not.

    statute_id eval items                  500
    distinct ids they produce              193   sections collide across Acts
    those ids that exist in the corpus     140
    those matching the correct document      0   every one is wrong

    held id  indiacode:central_acts:1
      eval item  "This Act may be called the National Council for Teacher
                  Education Act, 1993"
      corpus doc "The Customs Tariff Act, 1975 - Duties specified in the
                  Schedules to be levied"

So all 500 statute eval documents remain in the training stream, and 140
unrelated documents are wrongly excluded. 53 held ids match nothing at all.

LESSON: never synthesise a held-out id from source-repo fields. Carve eval from
the converted corpus so the id comes from the document.

### Two further gaps

- Dedup can defeat id-based exclusion: if a held-out document has an exact
  duplicate under another id and the survivor is the non-held-out copy, the
  eval text re-enters training under an id the packer will not skip. Measured
  0 of 198 clusters on the four-file test subset — not a guarantee at scale.
  Fix: any cluster containing held-out content drops EVERY member.
- Eval sets were carved from `data/clean`, before filtering, so the perplexity
  sets can contain documents 5.5b rejects. Not contamination, but perplexity is
  then measured on a different distribution than training.

### Also unexplained

The 5.2 blocklist scan reported ZERO text contamination. If the statute eval
text is in the corpus — and it is, both come from India Code — that scan should
have flagged it. Re-run and establish why before trusting the figure.

### Fix: carve the eval sets AFTER dedup (2026-09-02)

`carve_eval_v2.py` replaces `carve_eval.py`. Two changes:

- Ids come from the document, never synthesised. The statute task is carved
  from the converted corpus, where line 0 of `text` is the Act title, line 1
  the section heading, and the rest the body — verified on 100% of 22,000
  sampled records — so no join back to `sukantan/nyaya-acts` is needed.
- It runs AFTER deduplication, reading `data/dedup`. Carving before dedup let
  a held-out document have a surviving duplicate under another id, which the
  packer's id-based exclusion would never catch. Carving afterwards removes
  that failure mode by construction, and means a held-out-aware deduper is NOT
  needed.

It refuses to write unless every held-out id resolves to the document the eval
item was built from — not merely that the id exists. The old ids score 0/140 on
that check, so the guard would have caught the original bug on the first run.

Revised stage order: 5.5b -> 5.6a -> 5.6b -> 5.7 -> 5.3b re-carve -> 5.8
decontamination -> 5.9 -> tokenizer -> pack.

## Government_Legal_Datasets.pdf — availability assessed 2026-09-02

Six government sources proposed as non-overlapping additions. All seven
endpoints respond 200, but NONE is usable in bulk. Probed, not assumed:

| source | bulk access | blocker |
|---|---|---|
| judgments.ecourts.gov.in | no | 31 CAPTCHA references on the full-text search |
| ecourts.gov.in | no | 14 login, 7 captcha, 1 OTP |
| egazette.gov.in | no | registration required |
| aikosh.indiaai.gov.in | unclear | 20 register / 7 login; catalogue + API behind it |
| data.gov.in | API works | 183,124 mostly-statistical resources |
| sansad.in | no | HF mirrors are empty |

TRAP: the data.gov.in list API accepts `q=` and IGNORES it. `q=judgment` and
`q=zzzznonsense` both return total=183124. Any per-keyword count from that
endpoint is meaningless; finding text-bearing legal datasets needs a different
endpoint or manual browsing.

The Sansad mirrors are not corpora: `bebhuvan1/sansad-corpus` is 1.4 MB, a
single `pilot-0001` folder from one session of the 18th Lok Sabha, and
`RohitSingh001/sansad-saathi-data` is 0 MB (README only). Hub searches for
"gazette india", "ecourts" and "indian legal notification" return NOTHING, so
there is no mirror to shortcut the scraping.

Assessment: the document's priority ordering is sound and its top pick is
well-aimed — Gazette notifications from 2024-2026 are exactly the current
material missing from our post-BNS gap (406 documents of 597,427 dated 2024+).
Its caution that e-Courts is metadata rather than full text is confirmed. Its
screening checklist duplicates what `verify_datasets.py` already does.

Feasibility for the 3 Sep training run: ZERO. CAPTCHA-protected government
services will not be worked around, and registration-gated sources need an
account and terms review. For a v2 corpus the order is AIKosh (register,
enumerate via API), e-Gazette (check for date-ranged bulk export), data.gov.in
(browse for text-bearing sets), Sansad (scrape bills directly), then e-Courts
full text via an official eCommittee data-access request.

## Stage 5.8 decontamination, and a bug class to watch (2026-09-02)

`decontaminate.py` builds a Bloom filter of every 13-gram in the eval sets and
probes each corpus document at 32 evenly spaced positions, flagging at >=3 hits.

THE SELF-TEST CAUGHT A SILENT FAILURE. Probing a document that had just been
indexed returned 2/32 hits instead of all of them. Cause: `bits[idx] |= mask`
is BUFFERED fancy indexing — with duplicate indices numpy reads before writing,
so bits set by an earlier duplicate are overwritten and lost. Fixed with
`np.bitwise_or.at`, which is unbuffered. After the fix: same document 19/19,
unrelated 0, partial overlap 8/19 (exactly right for a 20-word shared prefix),
false positives 0/20,000 against a 0.5% target.

A Bloom filter that under-reports passes any "it runs" check and reports
near-zero contamination. This is the most likely explanation for the stage 5.2
blocklist scan reporting ZERO text contamination across 6.15M documents. Re-run
`build_blocklist.py` with the same scrutiny before trusting that figure.

Thresholds are chosen from the printed hit distribution, not assumed. >=1 hit
would discard a large share of the corpus because legal boilerplate genuinely
recurs — "in the high court of judicature at bombay ordinary original civil
jurisdiction" is a legitimate 13-gram in thousands of unrelated judgments.

Design costs, stated rather than hidden: 32 probes per document targets
wholesale overlap and can miss a single shared passage (that is 5.6b's job);
Bloom false positives only ever discard an extra training document, never admit
a contaminated one.

DECONTAMINATION IS THE BACKSTOP FOR ID-MISMATCH BUGS. On the test subset it
flagged 20.3%, which is an artefact that proves the design: the old `data/eval`
was carved BEFORE dedup, so eval documents' duplicates survive under different
ids, and decontamination caught them BY TEXT where id-based exclusion could not.
With eval2 carved post-dedup the rate should fall to roughly the eval documents
themselves plus genuine near-overlaps.

## `bns_equivalent` is UNRELIABLE — do not pair it positionally (2026-09-02)

`build_corpus_v2.sections_of` builds the two list columns with independent
sorts:

    qual = sorted("IPC:" + s for s in q)
    bns  = sorted({... for s in q if s in IPC2BNS})

String sort puts `IPC:193` before `IPC:21`, while `BNS:2(28)` sorts before
`BNS:229` because "(" precedes "2". The lists also differ in LENGTH whenever a
cited section has no mapping, since `bns` is filtered by `if s in IPC2BNS`.

So element i of `sections_qualified` has NEVER corresponded to element i of
`bns_equivalent`. Pairing them positionally produced crossed annotations —
"Section 193 IPC (Punishment for false evidence) is Section 2(28)" when 193
maps to 229 — i.e. confidently stated false law, which for a legal model is the
worst available failure mode. Both columns look populated and plausible, so
nothing downstream would flag it.

`augment_bns.py` therefore ignores the column and looks the mapping up BY KEY
from `nandhakumarg/IPC_and_BNS_transformation` (563 mappings). Verified against
ten known-correct pairs: 302->103, 420->318(4), 376->64, 120B->61(2), 307->109,
193->229, 21->2(28), 34->3(5), 406->316(2), 498A->85.

Treat `bns_equivalent` as a per-document SET of BNS sections mentioned, never
as a parallel array. Anything needing the mapping should use the source table.

LESSON: two list columns of the same length are not thereby aligned. This was
found by building the augmentation, not by any pipeline stage.

## Structural tag vocabulary must be closed — defect found 2026-09-03

`sample_packing.py` dumps 100 corpus documents beside the exact token ids stage
5.11 emits for them, by importing `pack_corpus`'s own `prefix_tokens`,
`weight_of`, `is_anneal` and `repeats` rather than reimplementing them. Diffing
that dump against the tokenizer's reserved ids found a defect nothing else
would have surfaced.

`prefix_tokens` formats `<|jur:X|><|doc:X|><|court:X|><|era:X|><|decade:X|>`
from whatever strings the row carries, with NO check that the result was
reserved. `enrich_court` can write `law_era="both"` and `jurisdiction="wo"`,
neither of which was in `train_tokenizer.SPECIAL`, so BPE split each into seven
ordinary text tokens:

    <|era:both|>  ->  '<' '|' 'era' ':' 'both' '|' '>'   ids 63,127,12404,61,11924,127,65

Blast radius is 693 of 8,676,610 documents (0.008%): 549 `era:both` in
`ipc_bns_map__mapping.parquet` and 144 `jur:wo` in
`pile_of_law__constitutions.parquet`. Prefix token count over the sample was
{5: 90, 11: 10}. The cost in tokens is negligible and the fragmentation is
deterministic, so the 12B pack running on 2026-09-03 was NOT restarted for it —
but a control token that silently degrades into prose is invisible in the
shards and cannot be emitted cleanly at inference.

Fixes: `train_tokenizer.SPECIAL` now reserves `<|era:both|>` and `<|jur:wo|>`
(38 tokens, not 36), and `pack_corpus.validate_tags()` scans the four tag
columns at startup and EXITS 2 if any tag the corpus would produce is not a
single reserved id. `--allow-split-tags` accepts the fragmented form
deliberately. The scan costs about a minute against a multi-hour pack.

NOTE: the current `bpe_32768.json` predates the fix, so `validate_tags` will
refuse a re-pack against it until the tokenizer is rebuilt. That is intended —
it forces the decision rather than repeating the defect.

LESSON: a closed tag vocabulary needs a guard at the point of emission, not
just a well-written list. This was found by dumping inputs beside outputs and
comparing, which is worth doing for any stage that destroys its input.

### Other observations from the packing sample

- 64.1% of documents get `<|decade:unk|>` — `hfforlegal` and most pile-of-law
  subsets carry no `year` at all. Decade conditioning is only meaningful on the
  Indian judgment slice and India Code. The tag is not harmful but do not
  expect it to do much.
- Round-trip is exact on 100/100 documents: `decode(prefix_ids + text_ids +
  [eot])` reproduces `prefix_string + text + "<|endoftext|>"` character for
  character. The tokenizer is lossless on this corpus.
- Prefix overhead is 6 tokens per document (5 tags + eot), since each tag is a
  single reserved id.
- The corpus text contains ZERO U+FFFD replacement characters. A `�` appearing
  in a decode is the Windows cp1252 console, not the data — always
  `sys.stdout.reconfigure(encoding="utf-8", errors="replace")` before judging.

## Stage 5.11b — the 12B pack, and four bugs the staged approach caught (2026-09-03)

FINAL RESULT: `data/shards_v2`, 12,000,002,846 tokens in 121 uint16 shards
(23 GB), packed from `data/augmented2` with `data/tokenizer_v2/bpe_32768_v2.json`
in 177 minutes. 6,127,121 documents. `rehearse.py --shards` passes all five
checks against it.

    slice                    tokens    share
    global_legal      5,432,280,183    45.3%
    indian_legal      3,667,142,367    30.6%
    general           2,211,550,268    18.4%
    ANNEAL              600,002,435     5.0%
    statutes             72,434,484     0.6%
    posttrain            16,593,109     0.1%

    repeat histogram {1: 6037276, 2: 63627, 3: 798, 8: 2480, 12: 22391, 30: 549}

The 549 documents at 30x are the ENTIRE `ipc_bns_map` file and the 2,480 at 8x
the entire `bns_scenarios` file; 22,391 at 12x is India Code, 68% of the 33,015
documents left after held-out exclusion.

A first attempt at this pack died after 126 minutes. A second produced 33 shards
that had to be discarded. What worked was a 400M-token SMOKE PACK first: it runs
BOTH phases in about seven minutes, so the phase-2 anneal replay — which in a
12B run does not execute until hour six — is exercised before the long run
starts. `rehearse.py --shards DIR` then validates the result without repacking.
Four defects were found this way, none of which would have surfaced before hour
seven of a blind run.

### 1. The anneal pool was 5.87 GB of Python list[int]

`anneal_ids.append(ids)` held every anneal-eligible document for the whole of
phase 1: 76,313 documents, ~163M tokens, about 36 bytes per token on a 15.8 GB
machine. The pack died with `memory allocation of 3407872 bytes failed` (exit
0xC0000409). `array("H")` stores each id in 2 bytes — 0.33 GB. Measured RSS
across the successful run sawtoothed between 6.2 and 7.9 GB and never trended
up. SAME BUG CLASS AS THE DEDUPLICATOR'S HASH ACCUMULATOR; when a structure
holds millions of token ids, it must not be a Python list.

### 2. The BNS bare act was weighted 1x

`weight_of` keyed the statute weight on `doc_type == "statute" and slice ==
"statutes"`, which reaches India Code and nothing else.

    indiacode__central_acts   statutes   statute      10.0M tok   3.0x
    ipc_bns_map__mapping      posttrain  commentary    0.2M tok   1.0x
    bns_scenarios__raw        posttrain  instruction   1.4M tok   1.0x

`ipc_bns_map` IS the BNS bare act — 343 of 358 sections, the only BNS statute
text in the corpus — so it was packed ONCE in 12B tokens, 0.0017% of training,
while 1.22B tokens of US, Australian and EU statute sat at the same weight. The
corpus was 122x richer in foreign statute than in Indian statute. `SOURCE_WEIGHT`
now takes precedence over the doc_type/slice rules: ipc_bns_map 30x,
bns_scenarios 8x, indiacode 12x. Statute family went 0.25% -> 0.74% of the run.

WEIGHTS ARE REALISED ONLY AS REPETITION AT PACK TIME. There is no weight field
in the shards and no sampler at train time — `repeats()` returns an integer k
and the document's ids are written k times. So a weighting mistake cannot be
compensated for later; it can only be re-packed.

### 3. `interleave` sized its quota by FILE BYTES, not rows

The quota decides how many DOCUMENTS a source contributes per round of 2,000,
so sizing it by bytes misallocates whenever document lengths differ — and here
they differ by three orders of magnitude:

    file                        rows   q_bytes   q_rows
    pile_of_law__state_code    5,555        48        1
    pile_of_law__cfr           1,531        11        1
    indiacode__central_acts   35,409         1        8
    highcourt__hc          3,866,927       342      891

Few-huge-rows sources were drained at up to 48x their fair document rate until
EXHAUSTED, then stopped contributing at all — `state_code` supplied 19M of the
first 60M tokens and then vanished. Many-short-rows sources were starved. This
also badly skewed the mix: `global_legal` was 74.6% of a smoke pack, falling to
38.1% once fixed, with `indian_legal` rising from 15.8% to 41.6%.

### 4. The tokenizer ran single-threaded

`TOKENIZERS_PARALLELISM` was unset, so the Rust tokenizer stayed on one core,
and `encode()` was called once per document. Measured on 4,000 High Court
documents (46.7 MB):

    per-document encode()             0.138M tok/s
    encode_batch, parallelism unset   0.402M tok/s
    encode_batch, parallelism on      0.548M tok/s     4.0x

In the real pack the gain was larger, because batching also removes per-document
Python overhead: 11.6 min/shard -> 1.5 min/shard, so 12B went from 23 hours to 3.
Output is identical, verified token for token. `pack_corpus.encoded()` wraps
`interleave` so both phases get batching; held-out documents are filtered
upstream of the encoder so they are never tokenised at all.

### Eval carving takes a contiguous PREFIX, which starves small sources

`carve_eval_v2` reads sequentially, so for three sources the held-out set is
exactly rows 0..N-1:

    fineweb_edu       17,178 ids   rows 0-17,177     contiguous prefix
    highcourt__hc     15,080 ids   rows 0-15,079     contiguous prefix
    hfforlegal__us     7,331 ids   rows 0-7,330      contiguous prefix
    indiacode          2,394 ids   1,925 contiguous from 0, 469 scattered

`interleave` also reads sequentially, so the first documents a packer sees from
any source are exactly the ones the eval carve reserved. Harmless for large
files, which clear the prefix in a few rounds. For India Code — quota 1 per
round before fix 3 — a 12B pack would have drawn ~3,300 documents against a
1,925-row held-out prefix and reached about 4% of the file. Combined with fix 3
(quota 8/round) the prefix clears at round ~241 of ~4,300 and 68% of the file is
packed. If eval is ever re-carved, sample across the file rather than from the
front.

### Known corpus limit: lost non-Latin passages

Some Indian judgments quote Hindi passages that were destroyed by an upstream
encoding conversion and survive as literal `?` characters (U+003F, not U+FFFD).
Sampled at 600 documents each: highcourt 0.038% of characters, nyayaanumana
0.004%, injudgements 0.006%, and ZERO documents above 2% density. Rare and
confined to quoted passages, not whole documents — not worth filtering.

### Tokenizer v1 and v2 are NOT interchangeable

v2 reserves `<|era:both|>` and `<|jur:wo|>`, making 38 specials at ids 0-37
instead of 36 at 0-35. `vocab_size` stays 32,768, so every LEARNED token shifts
by 2 — `'!'` moved from id 36 to 38. Feeding v1 shards to the v2 tokenizer
produces silently wrong text with no error. `data/tokenizer/bpe_32768_v1.json`
is pinned for the v1 sample shards; v2 lives at
`data/tokenizer_v2/bpe_32768_v2.json` and is copied into `data/shards_v2/`.

## Round 1 training run — complete 2026-09-04

`legalslm/legal-slm-336m` (private). Trained on `legalslm/legal-slm-shards`,
12.198B tokens over 17h43m on one H200.

    332.4M params (298.9M non-embedding)
    RMSNorm + RoPE + SwiGLU(h=3200) + GQA(16q/4kv), tied embeddings
    62,043 steps, 36.7 tokens/param, final loss 1.9966
    205,000 tok/s, MFU 44.5%, 62.2 GB of 143 GB

Checkpoints on the Hub: `final.pt`, `predecay.pt`, `latest.pt` (3.99 GB each,
weights + optimizer + RNG + corpus position), `model_bf16.pt` (0.66 GB, weights
only), plus `train.log` and `eval_report.json`.

### THROUGHPUT: torch.compile was worth 69%, batch size worth nothing

Measured on the H200 before committing the block. At d_model=1024 the GEMMs are
small enough that the run is bandwidth- and launch-bound, not compute-bound:

    MICRO=48              121,477 tok/s   MFU 26.4%   91.8 GB
    MICRO=64              121,348 tok/s   MFU 26.3%   120.4 GB
    MICRO=48 --compile    205,000 tok/s   MFU 44.5%   62.2 GB

Raising the micro-batch gained 1% and cost 29 GB. Fusing the normalisation and
elementwise work gained 69% AND saved 30 GB. A short --compile test reports a
much smaller gain (141k tok/s) because compilation time is inside the average;
steady state is what matters.

### THE ANNEAL IMPROVED EVERY SLICE, INCLUDING THE GENERAL ONE

    BPB              predecay    final     delta
    general            1.0449   1.0332   -0.0116
    global_legal       1.3613   1.3249   -0.0364
    indian_legal       0.7434   0.6444   -0.0990
    statutes           0.5885   0.5029   -0.0856

No catastrophic forgetting. The design assumed `general` would degrade slightly
as the price of specialism; it improved. Domain slices improved 2-8x more.

The per-slice trace during the decay shows the transition rather than just the
endpoints, and it is the evidence that the curriculum reached the model:

    general 1.176 -> 1.226 -> 1.274   anneal data arrives, everything worsens
            1.106 -> 1.072 -> 1.047   decaying LR consolidates, past the start

A loader sampling shards uniformly would show smooth improvement with no
transient and no divergence between slices. That spike is the receipt.

### BUT A DOWNSTREAM TASK REGRESSED WHILE BPB IMPROVED

    statute identification (4-way, random 25%)
      sum   66.6% -> 73.2%     mean  61.0% -> 54.0%    byte  57.0% -> 53.2%

    outcome prediction (binary, majority 50%)
      predecay  76.0%  (accept 75.7 / reject 76.3, predicts accept 49.7%)
      final     68.1%  (accept 54.5 / reject 81.7, predicts accept 36.4%)

`predecay.pt` is 8 points BETTER at outcome prediction and almost perfectly
calibrated (49.7% accept on a 50/50 set). The final model became reject-biased
and its per-class recalls split apart. The MCQ tells the same story: the
unnormalised `sum` score improved while both length-normalised measures fell,
which is a shift in output-length prior rather than better discrimination.

LESSON: BPB improved on all four slices while a downstream task lost 8 points.
Compression and usefulness are different measurements. Keep both checkpoints:
`final.pt` for statute knowledge and language modelling, `predecay.pt` for
classification. For Round 2, dilute the anneal (`--anneal-ratio 0.3`) rather
than shortening it.

### Operational findings from the run

- `torch.compile` wraps the model in an OptimizedModule whose state_dict keys
  are prefixed `_orig_mod.`. Saving that verbatim produced checkpoints that
  `evaluate.py` could not load. `save()` now unwraps; loaders strip the prefix
  if present. The rehearsal never used `--compile`, so nothing caught it.
- A tmux server predating the login hands new sessions ITS environment, not the
  caller's. `HF_TOKEN` set in the shell never reached the training process,
  which then authenticated as nobody, could not see the private repo, fell
  through to creating one, and died on 403. The write probe in the same shell
  succeeded throughout. bootstrap now persists the token to
  `~/.cache/huggingface/token` instead of relying on the environment.
- `create_repo(exist_ok=True)` still requires create rights on the namespace, so
  a token correctly scoped to write one existing repo fails. Call `model_info`
  first and create only if genuinely absent.
- The GPU allocation is a systemd cgroup `DeviceAllow`, not file permissions:
  `/dev/nvidia*` was `crw-rw-rw-` while access was denied. Diagnosing that from
  `/proc/self/cgroup` is what made the escalation actionable.

### Benchmark against off-the-shelf models (2026-09-04)

`benchmark_external.py`, BPB at context 1024, 4M characters per slice, identical
documents and byte accounting for every model. Comparable only because the
metric is bits per byte: perplexity is per token and our custom 32K BPE would
have flattered us against any other tokenizer.

    model                    params    general  global_legal  indian_legal  statutes
    Qwen2.5-0.5B               494M     0.8346        1.2951        0.9319    0.6719
    pythia-410m                405M     0.8917        1.2655        0.9903    0.7877
    SmolLM2-360M               362M     0.8002        1.3669        0.9851    0.7696
    gpt2-medium                355M     0.9264        1.5731        1.0195    0.7574
    OURS                       332M     1.0332        1.3249        0.6444    0.5029
    gpt2                       124M     1.0123        1.8129        1.1133    0.8569

- indian_legal: 30.9% better than the best competitor (Qwen2.5-0.5B, 49% larger,
  18T tokens). Second-best is 44% worse than us.
- statutes: 25.2% better than the best competitor.
- Against gpt2-medium, the size-matched comparison at 355M vs our 332M: 36.8%
  better on indian_legal, 33.6% on statutes. Same parameters, different corpus.
- WE ARE THE WORST MODEL IN THE TABLE ON GENERAL TEXT, beaten even by gpt2 at
  124M. FineWeb-Edu was 18.4% of the corpus and it shows. Report this alongside
  the wins: a domain model that beat everything on everything would indicate a
  contaminated eval, not a better model.
- global_legal is a narrow loss to pythia-410m (1.3249 vs 1.2655). The Pile
  contains FreeLaw, an enormous US case-law corpus, and pythia is 22% larger.
  That slice is US/EU/AU law and was never the target.

CONTAMINATION IS ASYMMETRIC AND IT FAVOURS THEM. Our corpus was decontaminated
against these exact eval sets — 415,481 documents removed by 13-gram Bloom
filtering, and pack_corpus asserts no held-out document reached a shard. None of
the five comparison models has any such guarantee, and pile-of-law and Indian
Kanoon scrapes are plausible in several of their pretraining sets. Our margins
are therefore a LOWER bound and theirs may include memorisation. State this
whenever the table is quoted.

METHOD NOTE: every model is scored at context 1024, ours included. BPB falls as
context grows, so scoring SmolLM2 at its native 8192 against ours at 1024 would
have measured window size rather than modelling. Handicapping the
longer-context models to our window is the conservative direction.

## The build machine's GPU driver bugchecks under load (2026-09-06)

There IS a GPU: an NVIDIA GeForce MX450, 2.1 GB, cc7.5 (Turing, so fp16 but
NOT bf16 -- `benchmark_external.py` hard-codes bfloat16 and cannot use it).
`torch.cuda.is_available()` returns True, so any script defaulting to
`"cuda:0" if torch.cuda.is_available()` will silently take it.

DO NOT RUN SUSTAINED CUDA WORK ON IT. The machine hard-reset twice on
2026-09-05, at 10:56 and 23:37, both while a GPU eval was running:

    Event 41, BugcheckCode 281 = 0x119  VIDEO_SCHEDULER_INTERNAL_ERROR
    Event 41, BugcheckCode  59 = 0x3B   SYSTEM_SERVICE_EXCEPTION
    no BSOD recorded, no thermal event, PowerButton=0

It is NOT out-of-memory: Windows kills a process on OOM, it does not reset the
machine. It is a TDR-class driver fault. Pass `--device cpu` to long runs.

The cost is small and was measured, not assumed: 2.38 s vs 5.18 s per
1024-token forward on gpt2-medium, so the GPU is only 2.2x faster. Losing 2.2x
is far cheaper than losing a night's work.

KILLING THE RUN IS NOT ENOUGH. `taskkill /F /IM python.exe` matches the venv
shim AND the base interpreter it re-execs, but a surviving `bash` driving a
chain script simply starts the NEXT step -- which is how a GPU run reappeared
90 seconds after being killed. Kill the bash too, then verify with
`nvidia-smi --query-compute-apps` that nothing holds GPU memory.

## The Colab kit's install line — corrected 2026-09-06

`requirements.txt` is a `pip freeze` of THIS Windows machine and must never be
offered to anyone running the kit on Colab or Linux. It fails three ways, and
the first one stops the install before it starts:

- UTF-16 with CRLF, because PowerShell wrote it. pip on Linux cannot parse it.
  (`requirements-gpu.txt` already documented this for the H200 box; the same
  trap applies to Colab.)
- pins `torch==2.13.0`, the local CUDA 13.0 Windows build, which would replace
  the working GPU torch in the Colab image.
- contains no `bitsandbytes`, so every `--load-4bit` run — that is every 7B and
  13B model in the team assignment — would fail anyway.

The correct install is the handout's own three cells:
`!pip -q install transformers accelerate bitsandbytes`, now also available as
`requirements-colab.txt`.

`colab_eval.py` used to discover the missing package INSIDE
`from_pretrained`, because `BitsAndBytesConfig` imports cleanly from
transformers whether or not bitsandbytes is present. The error therefore
arrived after a 7-13 GB download and did not name the package. It now imports
bitsandbytes eagerly when `--load-4bit`/`--load-8bit` is passed and exits with
the pip line before the tokenizer is fetched.

LESSON: when a project ships a handout with exact commands, quote it rather
than reconstructing a plausible-looking install line. The handout was right;
the paraphrase was not.

## The High Court set is NOT usable SFT data as converted (2026-09-06)

Planning instruction tuning, the corpus was described as already containing
5.5M supervised examples, on the strength of the earlier note that
`Immanuel30303/Indian-High-Court-Judgments-all` has an
`['instruction','output']` schema. Opening the converted files shows the
pairing did not survive conversion:

- `data/base/clean/highcourt__hc.parquet` — 5,461,190 rows, ONE `text` column,
  no `instruction` field at any later stage either.
- `build_corpus_v2` classifies the source as `("IN", "judgment", "ipc")`, i.e.
  doc_type `judgment`, not `instruction`. Only `bns_scenarios` is typed
  `instruction`.
- Sampled rows read as judgment text — cause titles, "For Approval and
  Signature", counsel appearances — not as question/answer pairs.

So there is no ready-made SFT corpus on disk. The upstream dataset still has
both columns and can be re-pulled, but that is a download and a re-conversion,
not a reformat of what we hold. Verify the upstream schema by opening a record
before planning around it -- the same lesson the BNS correction recorded.

`bns_scenarios` (2,480 rows, 9.99M tokens as packed) is the only genuinely
instruction-shaped source in the corpus.

## Stage A0 — the graph now holds the repealed codes too (2026-09-09)

`build_legal_kg.py` had `CODES = {bns, bnss, bsa}` and globbed
`data/r2/clean/*__sections.parquet`, where only those three files existed, so
the chain's "grow the graph" stage reproduced the same 1,059 entities every
time. `build_old_codes.py` adds IPC, CrPC and the Evidence Act from
`data/base/clean/indiacode__central_acts.parquet`.

    entities   1,059 -> 2,293      ipc 534, crpc 527, evid 173
    relations  2,646 -> 3,811      punished_by 288 -> 643
                                   cross_references 776 -> 1,586
    pre-existing entities altered  0
    dangling replaced_by subjects  523 -> 24

This adds no valuable new TEXT — Round 1 already trained all three at 12x
weight. It adds grounding: `replaced_by` pointed at `ipc:302` and 522 other
subjects that were not entities, and `derive_mappings.py` had no CrPC or
Evidence text to align against nor any IPC text to validate the alignment on.

### The section number is only in the URL

It is NOT recoverable from the record. Only 55 of 609 IPC bodies begin with
their own number, and the `sections` column holds sections the text CITES, not
the section it IS — record 2085 carries `['2','4']` because s.4 mentions s.2.
Inferring from ordinal position would be wrong wherever a lettered section was
inserted or an old one repealed. The `url` column is the India Code permalink
and carries `sectionno=` explicitly, present on 100% of rows for all three Acts.

### The collapse is unambiguous, and was checked before it was trusted

India Code stores one record per sub-clause, each repeating the ENTIRE section
text: IPC s.499 appears 16 times in full, CrPC s.167 78 times.

    Act                     rows   distinct sectionno   distinct texts   texts
                                                                    spanning >1
    Indian Penal Code        609            534             534            0
    Code of Criminal Proc.   821            527             527            0
    Indian Evidence Act      211            173             173            0

Zero texts span more than one section number, so section identity and text
identity agree exactly and no record is merged across a boundary. 534 and 527
match `build_code_corpus.py`'s own header table; Evidence comes out at 173
against its stated 172.

### The line-2 contract, which would have corrupted every old-code entity

`build_legal_kg.build()` reads line 0 as Act title, line 1 as heading, **line 2
as the chapter**, and lines 3+ as the body. The 2023 parquets carry a real
chapter on line 2; India Code records have body text there. Emitted as-is,
every old-code entity would have recorded its first body line as a chapter AND
lost that line from the body, so the punishment regex and the cross-reference
scan would both have read truncated text. `build_old_codes.py` inserts a blank
line 2, so the chapter comes out empty and no `in_chapter` edge is written —
confirmed by `in_chapter` staying at exactly 1,059 after the expansion.

### 24 IPC sections are absent FROM THE SOURCE, not dropped

    8, 10, 11, 12, 25, 26, 31, 41, 48, 52, 63, 82, 96, 159, 171I, 319, 362,
    379A, 379B, 417, 444, 446, 479, 500

Verified against the raw parquet: none of the 24 has a record in India Code's
IPC at all — 499 and 501 are present, 500 is not. Several are definition
sections (s.8 gender, s.10 man/woman, s.11 person) and s.500 is the defamation
punishment, so the gap is not confined to obscure provisions. 499 of the 523
verified IPC->BNS pairs still have both ends grounded, which is enough to
validate `derive_mappings.py` against.

LESSON, the same one the BNS correction recorded: a residual after a join is
worth opening. These looked like an extraction bug and were a source gap.

## Stages A2/A3 — CrPC->BNSS and Evidence->BSA derived (2026-09-09)

`data/r2/ipc_bns.json` had 523 verified IPC->BNS pairs and nothing equivalent
for the other two codes, so the graph knew IPC 302 became BNS 103 and had no
idea CrPC 41 became BNSS 35. `derive_mappings.py` aligns section bodies by
TF-IDF cosine; `merge_mappings.py` folds the result into the graph.

    relations  3,811 -> 4,451
    replaced_by  verified_map_563       523
                 tfidf_body_margin0.3   640     crpc->bnss 482, evid->bsa 158

### The method was scored on a solved problem before touching an unsolved one

Validation is IPC->BNS, where the answer is already known: 499 of the 523
verified pairs have both ends present as entities. Three scorings were tried
rather than assumed, because it is genuinely unobvious which should win —
headings were often preserved verbatim across the reform, but many were
reworded, while bodies carry more signal AND more shared boilerplate.

    body      precision@1  440/499 = 88.2%     <- winner
    heading                403/493 = 81.7%
    combined               438/499 = 87.8%

Evaluated on BASE sections: the verified table records sub-clause targets
(420 -> `bns:318(4)`) but the graph holds base sections, so scoring against the
full string would report granularity as failure.

### The operating point is the knee of the measured curve, not a guess

Predictions are discarded when the top match's lead over the runner-up is below
a margin. Precision rises with the margin and then stops:

    margin | IPC->BNS validation | CrPC->BNSS | Evid->BSA
      0.00 |  499   88.2%        | 527  100%  | 173  100%
      0.10 |  429   93.7%        | 516   98%  | 168   97%
      0.20 |  367   96.7%        | 503   95%  | 161   93%
      0.30 |  314   97.8%        | 482   91%  | 158   91%   <- chosen
      0.40 |  262   97.7%        | 447   85%  | 151   87%
      0.60 |  149   96.6%        | 288   55%  | 112   65%

Above 0.30 coverage falls and precision does not improve. The gate requires
97.8% >= 95% before anything is emitted.

### 21/21 on well-known reform pairs, but note the confound

Spot-checked against widely reported mappings — CrPC 41->35, 154->173, 161->180,
164->183, 173->193, 190->210, 200->223, 313->351, 320->359, 438->482, 125->144,
144->163, 167->187, 482->528; Evidence 3->2, 8->6, 25->23, 32->26, 45->39,
65B->63, 114->119. All 21 correct, all with margins comfortably above the
threshold. These are not a verified table and they are an EASY subset — famous
precisely because they are clean one-to-one mappings — so treat this as
corroboration, not as a precision estimate.

The 88.2% baseline is probably pessimistic for these two codes in any case:
BNSS and BSA largely renumber their predecessors, whereas BNS consolidated 563
IPC sections into 459. Coverage at every margin is far higher for crpc/evid
than the retained fraction for ipc, which is consistent with that.

### Derived and verified edges are tagged apart, never blended

Both are `replaced_by` so downstream needs no special case, but `method`
separates them and carries `score`/`margin`. A generator that states a mapping
assertively in training text can restrict to verified edges; one that only
needs relatedness can use both. An existing verified edge is never overwritten.

`merge_mappings.py` also REWRITES THE GRAPH'S OWN HEADER. `build_legal_kg`
writes `extracted_vs_inferred: "all facts are EXTRACTED; none inferred"`, which
was true of every edge it produced and stops being true the moment a derived
mapping is merged. Left alone, a consumer would read that line and treat a
97.8%-precision inference as ground truth. It is now rewritten in place to name
the inferred predicate, its method tag, and its validated precision.

LESSON: a stage that adds a new KIND of fact must check the dataset's own
self-description, not just its contents. The header was written by an earlier
stage that had no way to know this one would exist.

## Stage A3b — the derived mappings, corroborated independently (2026-09-09)

A fair challenge to the A2 approach: why infer a mapping that has surely been
published? Searched properly, and the answer is more interesting than either
"yes" or "no".

Published CrPC->BNSS tables exist in quantity (Allahabad Law Agency, Vakeel360,
Jurigram, eCourtsIndia, LawSikho, Veritect). None found is an OFFICIAL
government concordance — they are publisher analyses. Two of the sites return
**403 to automated fetch**. The Acts themselves carry no concordance: BNSS
s.531 is repeal-and-savings only, BSA has nothing. Eight Hugging Face searches
turn up no mapping dataset; `dev2703/bnss-2023-dataset` is 531 BNSS sections
with topic annotations and no CrPC column, and `jbp123/bns` is IPC<->BNS, which
we already had.

What DOES exist and is machine-readable:

    https://indiacode.ecourtsindia.com/data/mapping.csv
    2,016 rows, CC BY 4.0, no API key, open CORS
    from_act,from_num,from_heading,to_act,to_num,to_heading,relation,score
    ipc->bns 553, crpc->bnss 500, iea->bsa 185, income-tax 778 (noise)

IT IS NOT GROUND TRUTH. It carries a `score` column and its own documentation
says the rows are text-similarity measurements. So it is a second independent
DERIVATION, not a concordance — which is worth more than it sounds.

### Two independent methods agreeing beats either one's precision estimate

    their ipc->bns on our 523 hand-verified pairs   467/487 = 95.9%
    ours  same task, unfiltered                               88.2%
    ours  at the margin 0.30 operating point                   97.8%

    crpc->bnss   overlap 450   agree 449 = 99.8%
    evid->bsa    overlap 158   agree 158 = 100.0%

607 of 608 overlapping mappings agree. A shared error would have to be a shared
SYSTEMATIC error rather than a coincidence, so this is far stronger evidence
than 97.8% self-reported. `cross_check_mappings.py` writes a `corroborated`
flag onto each mapping and `merge_mappings.py` carries it onto the graph edge,
so a generator can state the doubly-confirmed ones assertively and hedge the
rest.

Ours is kept where the two disagree: it scores higher on the only task with
real ground truth. External-only rows (32 for crpc) are single-source by
definition and are NOT merged without `--adopt-external`.

### The review queue is one row

    crpc s.54   ours BNSS 53   theirs BNSS 52
                their score 0.4698 (low), our margin 0.5408 (high)

One mapping for a human to settle, against 640 that would otherwise have been
taken on trust.

METHOD NOTE, and the reason this stage exists: a second opinion is cheap and
tells you something a better single estimate cannot. Prefer looking for a
published source before building an estimator — but check what the "published"
source actually is, because this one turned out to be an estimator too.

TRAP when comparing two mapping tables: our keys are `bnss:35` and theirs are
`35`. A first comparison run reported 0.0% agreement on all 608 pairs because
the prefix was not stripped on one side. A 0% agreement between two methods
that each validate near 90% is not a finding, it is a bug.

## The dry run, and two bugs only it would have found (2026-09-09)

`run_kg_chain.sh` gained `DRY=1`: every output goes to `data/r2/dry/`, the
builds run AT FULL SIZE and only the evaluations are capped. Building against a
truncated graph would exercise different code paths than the real run — empty
validation sets, missing chapters — so it would rehearse a program we are not
going to run. Builds take minutes; evals take hours, and they are what needs
capping.

Acceptance, all four met on the final rehearsal:

    every stage ran to completion       A0 A1 A2 A3b A3 / B1 B2 B3 B6 B4 / C1 C3 C4
    one output per stage under dry/     26 files
    the guard reported, did not crash   0/78, 0/90, 0/71
    ZERO mtime changes                  19 files under data/r2/clean, kg, shared_eval

### The bug that would have been silent

`generate_a4_v2` built its reverse mapping index with a hardcoded prefix:

    base = "bns:" + tgt.split(":")[-1].split("(")[0].split()[0]

Correct while IPC->BNS was the only mapping in the graph. After A3 merges 482
`crpc->bnss` and 158 `evid->bsa` edges, a target of `bnss:35` is filed under
`bns:35` — so BNS s.35 would have been taught, assertively and in the present
tense, that it replaced CrPC s.41. A real section bound to the wrong Act's
ancestor. Nothing downstream would have flagged it; the items look perfectly
well-formed. Same failure class as the `bns_equivalent` positional-pairing bug.

### A4 GENERATES FOR IN-FORCE CODES ONLY

The crash that led there was `KeyError: 'crpc'` — `generate_a4.ACT` knows only
bns/bnss/bsa. The fix is NOT to add the old codes. Every template in A4 states
its fact in the present tense ("Section N of the X deals with ..."), so running
them over repealed provisions would teach repealed law as current law, which is
the exact confusion the 2023 reform created and this corpus exists to fix. The
old codes still appear throughout A4, on the correct side of the sentence: as
the ancestor in mapping items.

A4 v4 is 17,164 items over the 1,059 in-force sections, up from v3's 13,993.
The growth is the BNSS and BSA ancestors that did not exist before A2/A3.

### Stage C is longer than one night

Measured in the rehearsal: 80 seconds per scenario on CPU.

    C1  71 scenarios x 5 seeds     ~8 hours
    C3  90 extraction items        ~2 hours
    C4  verification               minutes

The chain is ordered by value so a cutoff degrades rather than fails, but five
seeds of C1 will not co-exist with the rest in a single overnight window.

The rehearsal itself runs ONE seed, not five: C1 exists to measure seed
variance, which a rehearsal cannot do and does not need to, and five runs of
the same code path cost 12 minutes to learn nothing.

LESSON: the dry run's value was not that it proved the chain works. It is that
two of its stages were wrong in ways that produce plausible output — a crash is
cheap, and the mis-filed mapping would have shipped.

## Level-2 base numbers, and the format deficit they expose (2026-09-12)

`build_l2_items.py` + `instruction_eval.py` scored `model_bf16.pt` on the
framework's Level-2 shape. The composite is `0.45*G + 0.30*I + 0.25*E`.

    mmlu (180 items, law subjects excluded)   23.3%   chance 25%   z = -0.52
    reading (30 RACE items)                   40.0%   chance 25%   z = +1.90
    instruction (36 items, 6 constraint types) 11.1%

    contains_all          4/6   66.7%     <- retrieval; the model can do this
    exact_sentences       0/6    0.0%
    exact_points          0/6    0.0%
    max_words             0/6    0.0%
    valid_json            0/6    0.0%
    is_upper / is_lower   0/2    0.0%
    only_number           0/2    0.0%
    ends_with             0/1    0.0%

FIVE OF SIX CONSTRAINT CATEGORIES ARE AT EXACTLY ZERO, and `is_upper`/`is_lower`
need no knowledge at all -- copy the input in another case. So this is not a
capability limit, it is the absence of any training signal that an instruction
constrains the SHAPE of an answer. G is not winnable by a 332M legal model in a
short slot; I is 30% of the composite and nearly free.

### The answer marker never matched the evaluation

`sft.py` masked the prompt at `ANSWER_MARK = "\nA:"`; the Level-2 prompts end
`"\nAnswer:"`. A model taught one marker meets an unseen cue at eval time and
has no reason to read it as "your turn", and the competition's prompts will be
neither. `sft.py` now accepts a TUPLE of markers and cuts at the EARLIEST one
present -- earliest by position, not first in the list, because a prompt whose
instruction mentions "Output:" would otherwise be cut there, masking the answer
and training on nothing. `QA_PREFIXES = ("fmt_",)` extends the masking rule to
the new family by prefix; no pre-existing kind starts with `fmt_`, so behaviour
on existing data is byte-identical.

### `build_format_sft.py` -- items verified by the scorer that will grade them

2,787 items over seven categories, 2,109 legal (from the knowledge graph, so no
item asserts a fact the graph does not hold) and 678 general, across four answer
markers and three to four phrasings per constraint.

EVERY ITEM CARRIES A GOLD ANSWER THAT IS RUN THROUGH THE ACTUAL CHECKER from
`instruction_eval.py` before it is emitted; anything failing its own check is
dropped. This matters because `c_exact_sentences` protects abbreviations and
decimals before splitting -- "Rs. 500 was paid." is ONE sentence -- so a
hand-counted gold would disagree with the scorer on exactly the legal prose this
corpus is full of. The checkers were confirmed to have teeth by feeding them
deliberately wrong golds; zero rejections then means the golds are correct by
construction, not that the check is inert.

Two defects found by dumping items beside their masked token spans, neither of
which any checker objects to:

- The graph's `act` field already begins with "The", so `"of the %s"` produced
  "of the The Bharatiya Nagarik Suraksha Sanhita, 2023" -- a few thousand times.
- The word-limit builder filled greedily and would SKIP the topic-defining first
  sentence when it did not fit, emitting "It falls within CHAPTER XXV." as a
  complete answer. Shape-valid, incoherent. The first sentence is now mandatory
  and the item is dropped if it alone exceeds the limit (696 -> 401 items).

### The guard fired on the first run, and was kept

Two generated JSON prompts were VERBATIM held-out evaluation prompts -- the
generator and the eval were written from the same framework and reached for the
same phrasing. Collisions are dropped and printed; above 1% of the set the build
refuses outright, because that would mean the file is mirroring the test rather
than teaching the skill. Hold out PHRASING, not subject matter: the eval's
topics may recur, its exact prompts may not.

## A4 v4 SFT is a NET NEGATIVE — measured 2026-09-12

`sft_a4v4.pt` (full fine-tune, lr 3e-5, 3 epochs, 17,164 A4 v4 items, stopped at
step ~6000/6309 when Colab disconnected) scored against the pre-registered
base-model numbers:

                            base      sft_a4v4
    extraction  correct    26.7%       14.4%     -12.3 points
    extraction  all checks  0.0%        0.0%     unchanged
    scenario    correct sec 25.4%       25.4%    18/71 both
    scenario    punishment     -        33.8%    no pre-registered baseline

Roughly 2 sigma on the extraction drop (n=90, unpaired estimate). NOT an
undertraining artefact: the checkpoint is 95% through with the LR at its floor.
NOT a mis-loaded checkpoint either -- extraction moved, so the SFT weights were
certainly in place; the scenario flatness is real.

Every format check stayed at zero (`max_words` 0/60, `only_number` 0/30), so
17k items of answer-shaped training taught nothing transferable about obeying a
format. A4's templates are uniform, which is what makes them safe (no item
asserts a fact the graph does not hold) and also what makes them useless as
format instruction: there is only one shape in the whole set.

THE ONE POSITIVE: 121 sections emitted, ZERO invented. The model retrieves the
wrong real provision rather than fabricating one -- the better failure mode for
a legal model, and worth stating whenever the 25.4% is quoted.

CONSEQUENCE: A4 v4 does not earn weight in the Round 2 pretraining mix. This is
the SAME divergence Round 1 recorded -- BPB improved on all four slices while
outcome prediction lost 8 points. Two independent instances now, in opposite
directions, of the training objective and the downstream task disagreeing.
Score any post-training on the downstream tasks, never on held-out loss alone.

## The eval was sound; interrogating it found a training bug (2026-09-12)

A fair challenge to the 0/90 and 11.1% results: did the harness actually run?
Checked rather than defended, and the answer is in two halves.

### The harness is correct

`instruction_eval.gen()` breaks on `<|endoftext|>`, so `truncated` reflects the
model, not a failure to stop generating. Re-scoring every base-model row with
the truncation guard FORCED OFF changes nothing -- every zero stays zero:

    word_limit   max_words        0/6 -> 0/6      asked 5-12 words, got 56-77
    sentence_count exact_sentences 0/6 -> 0/6
    point_count  exact_points     0/6 -> 0/6
    json         valid_json       0/6 -> 0/6     (no truncation guard anyway)
    transform    is_upper/is_lower 0/1 each      (no truncation guard anyway)

The model overshot the word limits by 5-11x. Truncation was never the story.

### But 36 of 36 generations were truncated, and THAT is the finding

The model never once emitted `<|endoftext|>` within 90 tokens. It has never
been taught to stop -- and stopping is a prerequisite for every length and
count constraint.

`sft.py` CONTAINED NO REFERENCE TO THE TOKEN AT ALL. Items were tokenised as
`TAGS + text` with no terminator, so the loss never trained the behaviour.
`pack_corpus` does append eot, but only between DOCUMENTS, so pretraining
taught "a long document ended", never "the answer is complete".

Consequence, and the reason this matters more than the A4 result: feeding
`format_v1.jsonl` through the unfixed `sft.py` would ALSO have taught nothing
about stopping, and every length-constrained check would have stayed at zero
however much format data we added. The generator would have looked broken.

Fixed: `build()` appends `<|endoftext|>` to every item and leaves it UNMASKED,
so it is trained on; `--no-eot` opts out. Verified on five items: last id is
the eot id with mask 1. Same bug class as the answer-marker mismatch -- a
string convention that silently never happens.

OPEN QUESTION FOR THE ORGANISERS: what stopping criterion does the official
Level-2 harness use? If it cuts at a newline or takes the first sentence, our
own 11.1% is pessimistic against it. Ours scores the whole generation.

## format_v1 repeated A4's mistake, and the paired test found it (2026-09-12)

`sft_fmt_v1.pt` (full FT, 3 epochs, lr 3e-5, 2,531 items) against the
pre-registered base:

    truncated            100%  ->   0%     the end-of-text fix, complete
    L2 instruction      11.1%  -> 30.6%    z = +2.03
    extraction POSITIVE  0/90  -> 63/90    max_words 65%, only_number 80%

    extraction correct  27.8%  -> 11.1%    McNemar EXACT two-sided p = 0.0007
    scenario section    25.4%  -> 19.7%
    scenario punishment 33.8%  ->  7.0%
    sections invented       0  ->     2

The format deficit is fixable. The recipe as run is not shippable.

### The cause, found by reading the 17 items the base got right and v1 lost

Their mean output fell from 66.1 words to 7.6. One example is the whole story:

    Q  most severe punishment Section 152 allows? Three words or fewer.
    base  "...the punishment of death."                            RIGHT
    v1    'Section 152 ... is headed "Assault or criminal force
           in attempt to wrongfully confine a person".'            WRONG

That is the TRAINING TEMPLATE emitted verbatim for an unrelated question.
`build_format_sft.py` generated 2,109 legal items from ONE sentence schema --
`Section N of the ACT is headed "X"` -- spread across five constraint
categories, so the model learned "when asked anything legal, emit that
sentence". Exactly the uniform-template failure this project recorded against
A4 v4 a few hours earlier, reproduced in a different guise by the file whose
own docstring criticises it.

v2 adds five paraphrase forms for the heading sentence and three each for
chapter and commencement, hash-selected per section.

IT DOES NOT FIX THE PROBLEM, and the first measurement claiming it did was
wrong. That measurement counted distinct four-word openings without stripping
list markers, and v1's openings all begin "Section {N} of the" -- so the SECTION
NUMBER made them look diverse while the template was identical. It was measuring
section-number variety.

Measured on what the answers actually assert -- which graph fields appear, in
what order:

                     distinct openings   largest   FACT schemas   largest
    format_v1              312          35 ( 2%)        7           26%
    format_v2              271         297 (14%)        7           26%

Identical on the schema measure. The failure was semantic, not lexical: asked
for section 152's punishment, the model answered with its heading. v2 still
teaches "legal question -> state the heading" in a quarter of its items, in
different words.

The real fix is to vary the FACT rather than the phrasing -- the graph holds 643
`punished_by` relations, so word_limit and only_number items can answer with
punishments and extraction items with cross-references. That is a change to the
generator, not a paraphrase table, and it is not yet made.

LESSON: a diversity metric can measure the wrong axis and report success. Check
what the proxy is actually counting before trusting it -- here, surface strings
varied because an identifier was embedded in them, while the structure they
expressed did not vary at all.

### PER-ITEM REPORTS ARE WHAT MADE THIS FINDABLE

The unpaired two-proportion z gave -2.89. The exact McNemar on the same 90
items gives p = 0.0007 (17 lost, 2 gained), because pairing discards the 64
items both models fail and the 7 both get right. Aggregates alone could not
have produced that, and could never have shown WHICH items moved or what the
model actually emitted. `push_reports.py` now sends reports to the Hub for this
reason.

### A scorer bug found on the way, which changed nothing

`correctness()` tested `expect_phrase` and ignored `alt_phrase`, which the
items carry ("ten year" beside "10 year"). A model answering "ten years" was
scored wrong for a correct answer -- and that penalises terse, prose-number
models specifically, i.e. exactly what format tuning produces, so the bug
biased the comparison it was being used to make. Fixed. It moves base 24->25
and v1 9->10 of 90, and leaves McNemar at p = 0.0007. Worth having found;
not the explanation.

## Session 9 metrics, mapped onto this project (2026-09-12)

Session 9 names four: perplexity, exact match, BLEU/ROUGE and pass@k, all under
one thesis -- a neural model emits open-ended text and a SYMBOLIC component
imposes structure to make it checkable.

### Perplexity: we report the tokenizer-independent form, deliberately

    final train loss 1.9379  ->  perplexity  6.94
    final val   loss 2.2049  ->  perplexity  9.07
    initial val loss 4.2873  ->  perplexity 72.75

These are one exponentiation from numbers already in `train.log`, and the
intake form should carry them because they are what a reader expects. But the
CROSS-MODEL comparison stays in bits per byte, because perplexity is per TOKEN
and our custom 32,768-vocab BPE would flatter us against any other tokenizer --
the slides' own "watch out for: sensitive to tokenization" caveat. BPB is that
caveat answered rather than acknowledged.

### pass@k transfers to section identification, and was already measurable

HumanEval samples k times and asks whether any attempt passes a symbolic check;
ours is section-number equality rather than unit tests, but the neural/symbolic
split the estimator assumes is identical. Five stored seeds at temperature 0.8
gave it for free, using the unbiased Codex estimator rather than the naive
union (which is biased upward for k < n; both agree at k = n, printed as a
check):

    pass@1  13.5%      <- the deployment number
    pass@2  22.4%
    pass@3  28.3%
    pass@4  32.4%
    pass@5  35.2%      <- is the answer in the distribution at all

    never solved by any sample   46/71  (64.8%)
    solved by EVERY sample        0/71  ( 0.0%)
    solved sometimes             25/71  (35.2%)

THE ZERO IS THE FINDING. There is not one scenario the model gets right
reliably; every correct answer is a draw from a distribution that also contains
wrong ones. "13.5% accuracy" implies a subset it knows and a subset it does
not, and that is not the shape of this model at all. The 8.4-point spread
across seeds is fully explained by the 35.2% "sometimes" band.

### Our harness already implements the lecture's thesis

`instruction_eval.CHECKS` is sixteen deterministic symbolic filters over neural
output, and the compliance/correctness split is the SAAG staging the slides
describe: stage one asks whether the output obeys the instruction, stage two
whether the law is right, and they are never summed. Slide 21's complaint --
"existing benchmarks collapse these distinctions into a single binary score" --
is the thing this harness prints a paragraph refusing to do. That is worth
stating in the presentation as a design choice, since it was arrived at
independently and the slides supply the vocabulary for it.

### What we are NOT doing, and why

lm-evaluation-harness runs against `transformers` models; ours is a custom
nn.Module, which is the same reason sft.py hand-rolls LoRA instead of using
peft. Wrapping it is a day of work for numbers we already produce. The honest
statement for the intake form is that our MCQ scoring is our own, with the
normalisation named -- sum/mean/byte all measured and reported, since the
reduction moved reading by 10 points.

## A_lora's collapse: an attractor, not memorisation (2026-09-12)

`A_lora_v1` (rank 16, alpha 32, lr 1e-4, 3 epochs, format_v1) emits
"IN THE HIGH COURT OF JUDICATURE AT MADRAS DATED: 29.08.2006 CORAM: ...
P.D.DINAKARAN" on 60 of 71 scenarios under GREEDY decoding, and scores
0.0% on punishment with 192 invented section numbers out of 329 emitted.

A first reading of this called it verbatim memorisation of a specific judgment
and proposed presenting it as such. THAT WAS WRONG, and a bounded scan of the
corpus says why:

    "IN THE HIGH COURT OF JUDICATURE AT MADRAS"
      highcourt__hc      1,881 / 39,190 sampled rows   4.8%
      injudgements         342 / 11,970                2.9%
      + "DINAKARAN"         12 / 11,970

Nearly one in twenty High Court documents opens with that phrase. The model is
reverting to the most frequent document-opening pattern in 12B tokens, not
reciting a rare document. The judge and date are simply its likeliest
continuation. The correct term is mode collapse onto a high-frequency
attractor, and the memorisation claim would not have survived an evaluator
checking it.

### The ablation is clean and the data is implicated

A and B differ in NOTHING but the training file -- same rank, alpha, lr,
epochs, seed:

    variant        extraction   McNemar p   invented   collapse   punishment
    base             25/90          -         0/121      1/71        6.2%
    fmt_v1 (full)     9/90       0.0004       2/121      0/71        7.0%
    A_lora (v1)      16/90       0.064      192/329     60/71        0.0%
    B_lora (v2)      19/90       0.21        26/104      1/71        0.0%

Neither format_v1, format_v2 nor a4_v4 contains the string, so it did not come
from the SFT data. B's extraction is statistically indistinguishable from the
base (p = 0.21) and its collapse rate equals the base's.

THIS ALSO REVERSES AN EARLIER RETRACTION. format_v2 was dismissed as "a
paraphrase, not a remedy" because fact-schema diversity was unchanged at 26%.
The ablation shows surface diversity alone prevents the collapse. The mechanism
was wrong in both directions: first credited on a bad proxy, then dismissed
because a better proxy did not move.

### Still a hypothesis

That format_v1 taught "legal prompt -> Section N ...", leaving no trained
continuation for a fact-pattern prompt so the model falls through to the
corpus's likeliest legal continuation, and that alpha/rank = 2 at lr 1e-4 --
an effective step about 20x the full-FT rate -- sharpened the distribution
enough for greedy decoding to land there every time. The data half is
supported by the A/B ablation. The sharpening half is untested; variant D
(rank 8, alpha 8, lr 3e-5) is the experiment.

### What does not depend on any of that

A_lora scored +16.7 points on L2 instruction compliance -- the best headline
number of that day -- while emitting judgment boilerplate for every criminal
scenario. Selection on the aggregate metric would have shipped it. That is
Session 9's "one number collapses very different failure modes", measured on
this project's own model, and it stands without the memorisation claim.

## Slot-2 CPU rehearsal — passed, and found two things (2026-09-13)

Run on the laptop against `predecay.pt` with the optimizer state stripped
(3.99 GB -> 1.33 GB; the resume guards it with `if "optimizer" in ck`), one
shard, two minutes, CPU only.

    resumed ...: step 55,999, 11.01B tokens seen
    tok    shard head verified: <|doc:commentary|> <|court:na|> ...
    [resume] data_progress 90.2% -> 0.0% (--reset-data-position)
    resume state: data at 0.0% of the corpus, RNG streams restored
    clock  decay starts at +00:01:38 | end at +00:02:00     (0.82 x 120s, correct)
    PRE-DECAY checkpoint -> rehearsal_predecay.pt (3.99 GB)

`predecay.pt` carries `data_progress = 0.9018`. Without the flag a six-hour
resume therefore walks 0.9018 -> 1.00 and spends the WHOLE slot on the last
9.8% of the corpus -- the anneal region -- when Round 1's 1h45 of anneal
already cost 8 points on outcome prediction.

### train.py has no --device flag

It auto-detects, so on this laptop it takes the MX450 -- the GPU that has
hard-reset this machine twice under load. Force CPU with
`CUDA_VISIBLE_DEVICES=""` on the command. (That restriction on not touching
the variable applies to the shared H200 box, not here.) Note the banner still
prints "gpu cuda:0 = NVIDIA GeForce MX450" while reporting "0 device(s)
visible"; 22 tok/s and 6.9 GB RSS confirm it really ran on CPU.

### THE OVERLAY IS EFFECTIVELY A NO-OP

Loss on the overlay shard is 0.4922, against Round 1's final 1.9966 on the
general corpus. The model already predicts that content almost perfectly --
statutes it saw at 12x and format items repeated 30x are close to memorised --
so the gradient is small. The overlay is not merely 0.09% of the run by volume;
it carries little signal per token on top of that.

State this rather than let the overlay stand as a reason for the slot. The
slot's value is the CORRECTED DECAY: --reset-data-position plus --decay-frac
0.18, fixing a measured regression. The overlay is a rounding error.

### The eval-dir warning appeared exactly as predicted

    bpb    no per-slice sets found — forgetting cannot be tracked

Confirming that a missing --eval-dir silently drops per-slice bits-per-byte,
which is the trace that made Round 1's anneal transition visible at all.
`bootstrap_slot2.sh` now checks for it.

## CORRECTION: the base DOES invent sections (2026-09-13)

A selection gate of "invented sections = 0" was set and used all session to
reject post-training variants. The figure it rested on -- "base: 0 invented in
121 emitted" -- was `sft_a4v4`'s line, mislabelled as the base's. The base had
never been run at temperature 0 on the scenario set at all; every comparison
used a pre-registered NUMBER (25.4%) with no per-item file behind it.

Measured overnight on CPU, `model_bf16.pt`, t=0, 71 scenarios:

    variant       correct  lost/gain     p  |  invented   rate
    BASE t=0       25.4%       -        -   |    5/173    2.9%
    fmt_v1 full    19.7%     5/1     0.219  |    2/121    1.7%
    A_lora r16     16.9%     8/2     0.109  |  192/329   58.4%
    B_lora v2      19.7%     9/5     0.424  |   26/104   25.0%
    C_full v2      25.4%     2/2     1.0    |    2/143    1.4%
    D_lora r8      23.9%     5/4     1.0    |    0/111    0.0%

C and D invent LESS than the base, not more. And paired on the same 71 items,
NO variant's scenario accuracy differs significantly from base -- p runs 0.109
to 1.0 -- so the "scenario degradation" reported for fmt_v1, A and B was noise.
What is real for A_lora is the 58% invention rate and the 60/71 collapse.

The gate should read "invention rate not materially above the base's 2.9%".

### This makes B_lora_v2 the strongest candidate

    extraction  19/90  p=0.21   no significant loss
    scenario    19.7%  p=0.42   no significant loss
    L2 instruct 30.6%           best of any variant
    invention   25.0%           vs base 2.9% -- the one real cost

C is its mirror: invention below base, extraction significantly down
(p=0.043), a third of the format gain.

LESSON, and the second time this session a metric was trusted without its
baseline being measured: a comparison needs the baseline run under the SAME
conditions, not a number carried across from another model's report. The
per-item file is what makes the pairing possible, and pairing is what showed
the scenario differences were noise.

### Structural tags cost 2.2 points on out-of-domain questions

`mcq_norms` prepends <|jur:in|><|doc:commentary|><|era:bns|> before every item,
including high-school biology. Dropping them:

    mmlu mean   with tags 21.1%   without tags 23.3%

23.3% is exactly what the earlier harness reported, so that discrepancy is
explained. Still at chance (z = -0.52), so G stays unwinnable -- but do not
prepend the legal control tags for out-of-domain prompts.

## Two errors in the "never-packed documents" claim (2026-09-13)

A proposal to build a broader held-out perplexity set from the documents the
pack never reached. Both halves were wrong.

ARITHMETIC. The eligible count subtracted the contaminated set (415,481) and
the held-out set (43,983) independently, but 41,589 documents are in BOTH.

    9,092,091 - |contaminated UNION held|  =  8,674,216   (not 8,632,627)
    packed                                 =  6,127,121
    never packed                           =  2,547,095   (not 2,505,506)

MEMBERSHIP. "Provably unseen" does not follow from the count. The shard
manifest records `documents: 6127121` -- a COUNT, not a list -- so nothing says
WHICH documents were packed. `data/augmented2`, `data/dedup` and `data/clean`
are empty, so the pack's input no longer exists, and the parquets in
`data/base/clean` predate deduplication, so the eligible set cannot be rebuilt
from them. The count is inferable; the membership is not. The proposal is
withdrawn.

WHAT DID VERIFY. The held-out documents are fully accounted for and there is no
contamination: 41,589 of 43,983 (94.6%) were removed by 13-gram decontamination
by TEXT, and the 2,394 remaining -- all India Code, short sections a 32-probe
13-gram scan would not reliably flag -- were handled by id at pack time
(`heldout_excluded: 2233`, the other 161 never reached). So the layered design
worked: decontamination is the backstop for id-based exclusion and here it did
almost all of the work.

CONSEQUENCE. The split's narrowness -- held-out BPB covering 5 of 23 sources,
a contiguous prefix for three of them -- is a DISCLOSURE item before the 19th,
not a fixable one. It is another reason to judge the slot-2 checkpoints on
downstream tasks rather than per-slice BPB.

## A held-out set from the documents the packer never read (2026-09-13)

The corpus held-out set covers 5 of 23 sources and is a contiguous PREFIX for
three of them. The pack consumed 6,127,121 of the 8,676,610 eligible documents
and stopped at its 12B-token target, leaving 2,549,489 unread -- material the
model provably never saw, spanning every packed source.

`packed_membership.py` recovers WHICH documents those are. The shards carry no
ids, but `pack_corpus` writes every document as
`[5 tag tokens][text][<|endoftext|>]`, so boundaries are recoverable in token
space: hash the first 64 text tokens of each packed document, hash the same for
each candidate, and absence means "not packed".

    7,040,479 document instances in the shards
    6,004,713 distinct fingerprints          (2% share a 64-token head)
    6,127,121 documents the manifest reports packed

THE SELF-TEST IS WHAT MAKES A MISS MEANINGFUL. The repeat histogram's 549 at 30x
and 2,480 at 8x are the entire `ipc_bns_map` and `bns_scenarios` files, so every
row had to hit: 549/549 and 2,480/2,480, 100% each. Head-collisions err in the
SAFE direction -- an unseen document sharing a head with a packed one is called
packed and excluded, whereas the dangerous error would need a miss.

### The head-of-file scan was measuring the wrong thing

A first survey read the first 200,000 rows of each file and reported ~0% unseen
for the four largest sources, concluding they were exhausted. That is exactly
the region `interleave` reads FIRST. Probing late row groups instead:

    highcourt 50.0%   fineweb_edu 49.6%   nyayaanumana 48.8%   hfforlegal 48.0%

The near-exact 50% is two of four sampled groups being wholly packed and two
wholly unseen, putting the boundary between 70% and 85% of each file --
consistent with 71% of eligible documents consumed. So the big sources DO have
large unseen tails, and `general` can be improved after all.

### `build_unseen_eval.py`, and the coverage bug inside the fix

    slice           docs      chars     ~tokens  sources
    general        4,962   22,825,507     5.3M      1
    global_legal  10,000  128,719,938    29.9M      3
    indian_legal  10,000   81,815,070    19.0M      4
    statutes       4,142    5,902,986     1.4M      1
                          239,263,501    ~56M

56M tokens, 28x the 1,998,848-token in-training validation set.

The first version filled each slice from whichever file it read first, giving
ONE source per slice -- the coverage problem this set exists to fix, reproduced
inside the fix. It now gathers per (slice, source) and round-robins across
sources to fill.

`general` and `statutes` are single-source BY CORPUS CONSTRUCTION: only
fineweb_edu carries slice=general and only indiacode carries slice=statutes.
No sampling strategy changes that, and the write-up must say "every source that
contributes to the slice" rather than implying multi-source coverage everywhere.
`statutes` at 4,142 is also near its ceiling -- India Code's unique post-dedup
content is ~9.5M tokens over 30,570 documents, of which the pack took 68%.

Excluded deliberately: `*_QUARANTINE` and `*_MASKED` slices. `iltur__cjpe` was
quarantined as 100% duplicate with ILDC, `vidhikdastaavej` is masked. Both are
unseen and neither is representative.

### What it licenses saying, and what it does not

IT DOES: test perplexity across every source that contributes to a slice,
sampled across each file's tail rather than as a prefix, on documents verified
unseen, used for no training, scheduling or selection decision.

IT DOES NOT: claim an unbiased sample of the corpus. These are the tail of each
source's read order -- what the quota did not reach. And it must not inform the
slot-2 checkpoint choice, or it stops being a test set and becomes a validation
set; selection stays on extraction and scenario, both pre-registered.

### The unseen set, verified independently (2026-09-13)

The 100% self-test proved the fingerprint method reproduces itself, not that it
is right, so the set was checked a second way: search the shards for a 24-token
window from the MIDDLE of each document -- a region the fingerprint never
examines.

    controls    6/6 FOUND      documents known to be packed; the search works
    candidates  2/8 FOUND      two "unseen" documents had matching text

That looked like 25% false negatives. Growing the window on those same two
documents settles it:

    doc             w24  w48  w96  w192
    global_legal     Y    -    -    -
    statutes         Y    -    -    -

Both die at 48 tokens. A 24-token stretch matched somewhere in 12B tokens; 48
from the same document did not. So a DIFFERENT document shares that stretch --
recurring boilerplate, not the document being packed. The search produced false
positives; the fingerprint did not produce false negatives.

This is the phenomenon `decontaminate.py` is built around: its 13-gram
threshold is >=3 hits precisely because "in the high court of judicature at
bombay ordinary original civil jurisdiction" is a legitimate 13-gram in
thousands of unrelated judgments. Two of eight legal documents containing one
recurring 24-token stretch is unremarkable.

VERDICT: the set is usable. Also a caution about window length -- a single
short-window match is not evidence of contamination in legal text, and treating
it as such would have discarded a valid holdout.

Further checks, all clean: every document re-verified absent from the packed
fingerprints; ZERO overlap with heldout_ids_v2 (so it is independent of the
sets that built the existing evals) and zero with contaminated_ids; no exact
duplicates within any slice.

## THE EXTRACTION METRIC WAS MEASURING PROMPT ECHO (2026-09-13)

Slot 2's five checkpoints looked like a clean monotone story: extraction
50 -> 36 -> 22 across the decay, every adjacent pair significant, `step077324`
beating the base at p = 4.13e-05. It was an artefact.

    items whose OWN PROMPT contains their expected phrase:  52 of 90

  max_term   'Give the number and the unit only, for example "3 years".'
             and some items expect "3 year".
  fine_role  'is a fine an ALTERNATIVE to imprisonment, ADDITIONAL to it, or
             the ONLY punishment?' -- all three possible answers are in the
             question, so ANY echo satisfies ANY expected phrase.

`correctness()` tested `expect_phrase in out` on the raw output.
`c_says_not_stated` had stripped the echo since it was written, for exactly
this reason; `correctness` never did.

                as scored   echo stripped   echoed
    BASE          25/90        20/90        19/90
    step077324    50/90        27/90        39/90   72% of its correct
    step078667    36/90        24/90        31/90        answers were echoes
    step080009    22/90        15/90        32/90

    step077324 vs BASE        p = 4.13e-05  ->  0.23
    step077324 vs step078667  p = 0.020     ->  0.736
    step078667 vs step080009  p = 0.0066    ->  0.093

NOTHING IS SIGNIFICANTLY DIFFERENT FROM ANYTHING once the echo is removed. The
"monotone decline in extraction across the decay" was a monotone decline in
prompt-echoing.

### What this revises elsewhere

    variant   as scored  stripped  paired vs BASE (stripped)
    fmt_v1      10/90      10/90   p = 0.021  SIGNIFICANT -- STANDS
    A_lora      16/90      14/90   p = 0.263
    B_lora      19/90      17/90   p = 0.648
    C_full      14/90      12/90   p = 0.134  -- WAS p = 0.043 "significant"
    D_lora      18/90      17/90   p = 0.648

`fmt_v1`'s damage is real. `C_full`'s recorded "significant knowledge loss" is
not -- that was echo rate. And the A4 v4 result (27.8% -> 14.4%, p = 0.0004),
used to drop A4 from the Round 2 mix, CANNOT BE RECHECKED: `extr_sft.json` was
lost to a Colab recycle. Treat it as unproven.

### Fixes

`correctness()` now strips the echo before testing. The base re-scores 25 -> 20
and `select_checkpoint.BASE_EXTR_CORRECT` is re-baselined to 20.

THE ITEMS ARE STILL LEAKY and stripping is a patch, not a cure. A model that
paraphrases rather than copies can still recover the answer from a prompt that
lists every option. `fine_role` needs rewriting so the question does not
enumerate its own answers.

LESSON: the scorer and the item set are one system. A metric can be both
deterministic and reproducible -- these numbers reproduced exactly across two
runs -- and still measure something other than the capability named on it. What
exposed it was reading the ECHOED column beside the CORRECT column, not any
amount of re-running.

## CORRECTION, LARGER THAN THE FIRST: the answer-head fix (2026-09-13)

Stripping the echo was not enough. The extraction items are FORCED-CHOICE, so
the options are necessarily in the prompt:

    comparison (30)  "which carries the longer sentence: Section 316 ... or
                      Section 122 ...?"  expect "316"
    fine_role  (20)  "ALTERNATIVE ... ADDITIONAL ... or the ONLY?"
    max_term    (2)  'for example "3 years"' where the answer IS 3 years

`expect_phrase in out` therefore scores any reply that mentions the question at
all. Rewriting the items cannot fix this -- a choice question must state its
choices. The SCORER had to read what the model ANSWERED. Every prompt says
"answer with the section number only" / "one word" / "the number and the unit
only", so correctness now tests the first 60 characters of the first line of
the echo-stripped reply.

Verified both directions: a pure prompt-echo scores 0/90 (was 52/90); a correct
one-line answer scores 90/90.

    model         correct   p vs BASE
    BASE            7/90        -        <- the real figure, not 25/90
    fmt_v1          8/90      1
    A_lora         14/90      0.167
    B_lora         15/90      0.096
    C_full          9/90      0.754
    D_lora         17/90      0.031
    r2_final        5/90      0.727
    step077324      9/90      0.727      <- the "50/90" release candidate
    step078667     12/90      0.302
    step080009      3/90      0.344

### What this retracts

- fmt_v1 DID NOT damage extraction (8 vs 7, p = 1). The recorded 27.8% -> 11.1%
  at p = 0.021, and the "format training costs legal knowledge" narrative built
  on it, are artefacts.
- C_full's loss: 9 vs 7, p = 0.754.
- The A4 v4 regression that removed A4 from the Round 2 mix was almost
  certainly the same artefact, and its report is gone so it cannot be rechecked.
- Slot 2's "the decay significantly degrades extraction" -- r2_final at 5/90 vs
  base 7/90 is p = 0.727.

D_lora, dismissed as "learned nothing" because its L2 score equalled the base,
is the only variant above base at nominal p = 0.031. That does NOT survive
correction for ten comparisons (Bonferroni 0.0056), so it is not claimed either.

### The state of the evidence

THE EXTRACTION EVAL CANNOT DISTINGUISH THESE MODELS. Base 7.8%, everything
between 3 and 17 of 90, nothing significant after correction. Scenario is sound
-- its prompts are fact patterns that never contain the expected section -- and
there the spread is 15-21 of 71 against a base of 18, which separates nothing
either.

So: no post-training variant and no slot-2 checkpoint is measurably better or
worse than the base on either downstream task.

LESSON, and it is the expensive one. A metric that is deterministic,
reproducible, paired, and significance-tested can still measure the wrong
thing, and every one of those properties makes the wrong number MORE
convincing. Reproducibility is not validity. What exposed it was reading the
ECHOED column beside the CORRECT column and asking what a model would score by
answering nothing -- a null-model check that costs one line and should run
before any metric is trusted:

    correctness(item["prompt"], item)     # replying with the question itself
