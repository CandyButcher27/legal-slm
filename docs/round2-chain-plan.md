# Round 2 KG chain — execution sequence

Written 2026-09-09, revised the same day after tracing what each script
actually reads and writes rather than trusting the chain's `DEPS` declarations.
Supersedes the stage list in `run_kg_chain.sh`'s own header, which described a
graph expansion that nothing implemented.

## Findings that drive the order

1. **A1 was a no-op.** `build_legal_kg.py` has `CODES = {bns, bnss, bsa}` and
   globs `data/r2/clean/*__sections.parquet`, where only those three files
   exist. Re-running it reproduces the same 1,059 entities exactly.
2. **A2 could not run.** `derive_mappings.py` aligns CrPC->BNSS by section-text
   similarity and validates against the 523 known IPC->BNS pairs. Neither the
   old-code text nor the IPC text is in the graph.
3. **A2's output was consumed by nobody.** `derived_mappings.json` is written
   and nothing reads it — not `build_legal_kg` (already run), not
   `generate_a4_v2`, not `build_scenarios`. The derivation would run, validate,
   succeed, and be discarded. This is what A3 fixes.
4. **The guard checked stale evals.** B4 runs `guard_eval_overlap.py` against
   `shared_eval/`, but the kit is not refrozen until B6, after B4.
5. **A0 would break B4's staleness test.** A0 writes new parquets into
   `data/r2/clean/`, which `generate_a4_v2 --clean` reads, but B4 never
   declared `data/r2/clean` as a dependency.
6. **Two silent fallbacks in `export_shared_eval.py`.** A missing scenarios
   file falls back to the builtin 22; missing instructions are omitted. Both
   write a valid-looking `MANIFEST.json`. A step can "succeed" having shipped
   the wrong kit.
7. **`verify_against_kg.py` never ran.** The chain builds the verifier's ground
   truth and then verifies nothing with it.

## The graph

    A0 build_old_codes ──► r2/clean/{ipc,crpc,evid}__sections.parquet
                              │
    A1 build_legal_kg ◄───────┴── r2/ipc_bns.json
           │  kg/kg_base.json
           ▼
    A2 derive_mappings ──► r2/derived_mappings.json
           │                        │
    A3b cross_check_mappings ◄──────┘  + indiacode.ecourtsindia mapping.csv
           │  r2/derived_mappings_checked.json  (adds `corroborated`)
           ▼
    A3 merge_mappings
           │  kg/kg_merged.json  ──copy──►  r2/kg.json   (stable name)
           │
       ┌───┴──────┬──────────────┬─────────────────┐
       B1 extract  B2 scenarios   B3 instructions
       └───┬──────┴──────────────┴─────────────────┘
           ▼
       B6 refreeze kit ──► shared_eval/* + MANIFEST.json
           │               ASSERT counts: 71 / 78 / N
           ▼
       B4 generate A4 + guard ──► r2/a4_v4.jsonl
           │
       B5 pack ──► r2/shards_extra_v4/
           │
       C1 scenarios x5 seeds ─┐
       C2 predecay on kit     ├──► C4 verify_against_kg
       C3 base on extraction ─┘

Two stages are new relative to the first draft: **A3** closes the dangling node
at finding 3, and **C4** closes finding 7.

## Where every output lands

Round 2 work writes under `data/r2/`. It reads `data/r1/` and `data/base/`
only, and only for artifacts those rounds genuinely own.

    A0   data/r2/clean/{ipc,crpc,evid}__sections.parquet
    A1   data/r2/kg/kg_base.json
    A2   data/r2/derived_mappings.json
    A3b  data/r2/derived_mappings_checked.json
         data/r2/mapping_ecourtsindia.csv   (fetched, cached, CC BY 4.0)
    A3   data/r2/kg/kg_merged.json   +  copy to data/r2/kg.json
    B1   data/r2/eval/extraction.json
    B2   data/r2/scenarios_v2.json
    B3   data/r2/eval/instructions.json
    B6   shared_eval/*  +  shared_eval/MANIFEST.json
    B4   data/r2/a4_v4.jsonl  +  data/r2/guard_report_v4.json
    B5   data/r2/shards_extra_v4/
    C1   data/r2/reports/scen_base_t08_s{1..5}.json
    C2   data/r2/reports/kit/predecay_k0.json
    C3   data/r2/reports/extraction_base.json
    C4   data/r2/reports/verify_{scen,extraction}.json
    log  data/r2/logs/kg_chain.log
    dry  data/r2/dry/**

**A3 does not overwrite A1.** Merging into `kg.json` in place would destroy the
pre-merge graph, and with it the ability to re-derive the merge. Each stage
keeps its own file under `data/r2/kg/`; the merged graph is then copied to the
stable name `data/r2/kg.json` that six scripts already default to, so no
downstream defaults change.

`shared_eval/` is a distribution directory, not a source of record. Everything
in it is exported from `data/r2/` by B6. B1 and B3 therefore write to
`data/r2/eval/`, not straight into the kit as they do today.

Reads that stay outside r2, each correct because the artifact belongs to that
round: `data/r1/ckpt/{model_bf16,predecay}.pt`, `data/r1/eval_gen/case_index.json`
(read hardcoded by `scenario_eval.py`), `data/base/tokenizer_v2/bpe_32768_v2.json`,
`data/base/eval2/` (the BPB slice), `data/base/clean/indiacode__central_acts.parquet`
(A0's source).

Code lives at the repo root alongside the existing stage scripts and is
committed. A stage whose logic changes materially gets a new file with a
version suffix rather than an in-place edit.

## Phase 0 — prep

    0.1  back up data/r2/kg.json -> data/r2/backup/kg_pre_expansion.json
    0.2  rename data/r2/ckpt/x.pt -> data/r2/ckpt/sft_a4v3_full.pt
    0.3  mkdir data/r2/{logs,reports,reports/kit,eval,dry,kg}
    0.4  commit, so the pre-expansion tree is recoverable

## Phase 1 — expand the graph          [NEW SCRIPT: build_old_codes.py]

    1.1  build_old_codes.py   India Code -> r2/clean/{ipc,crpc,evid}__sections.parquet

India Code is denormalised: one record per sub-clause, each repeating the whole
section text (92.8% of characters are duplicates, measured at stage 5.6a). Raw
row counts are 609 IPC / 821 CrPC / 211 Evidence; the real section counts are
lower and must be established by collapsing on section identity, not assumed.
Output contract matches `build_code_corpus.py` — line 0 Act title, line 1
heading, rest body — so nothing downstream changes.

Acceptance: known sections survive intact, checked by whitespace-normalised
string search (IPC 302, 420, 376; CrPC 41, 154, 438; Evidence 3, 65B).

    1.2  build_legal_kg.py    add ipc/crpc/evid to CODES with repealed dates,
                              and --out to data/r2/kg/kg_base.json
    1.3  run A1               expect ~2,400 entities

Regression gate on 1.3: bns 358 / bnss 531 / bsa 170 must be UNCHANGED.
Expansion that perturbs the existing entities invalidates every eval ground
truth already carved from them.

## Phase 2 — derived mappings   [NEW: derive_mappings.py, merge_mappings.py]

    2.1  derive_mappings.py       validate first, emit second
    2.2  cross_check_mappings.py  corroborate against an independent table
    2.3  merge_mappings.py        fold the derived edges into the graph

A2 scores alignment against the 523 known IPC->BNS pairs and prints precision
and coverage, then emits CrPC->BNSS and Evidence->BSA only if precision holds.

**A2 fails soft, not hard.** A non-zero exit would halt an unattended chain at
2am and lose Stages B and C. On poor precision it writes an empty result and
prints a loud warning; A3 merges zero edges and the chain continues. A missing
mapping costs an annotation. A wrong one teaches false law at training weight
and is not recoverable after a pack, so the gate stays — it just does not take
the night down with it.

## Phase 3 — script fixes

    3.1  scenario_eval.py            add --limit
    3.2  guard_eval_overlap.py       extraction.json as HARD FAIL;
                                     --report already r2, but must be
                                     parameterised so a dry run cannot
                                     overwrite the real guard report
    3.3  export_shared_eval.py       export extraction.json and hash it into
                                     MANIFEST; read source items from
                                     data/r2/eval/ instead of the hardcoded
                                     shared_eval/instructions.json; make BOTH
                                     silent fallbacks fatal
    3.4  build_instructions.py       default --out to data/r2/eval/
         build_extraction_items.py   same, plus --limit

3.2 and 3.3 close the same gap from two sides: the extraction items are
currently written straight into the frozen kit directory, so they are neither
guarded against A4 nor hashed into the manifest a returned run is checked
against.

## Phase 4 — restructure the chain

    4.1  insert A0 and A3
    4.2  reorder: B1 B2 B3 -> B6 refreeze -> B4 A4+guard -> B5 pack
    4.3  add C4 verify_against_kg over the C1 and C3 generations
    4.4  repath logs and Stage C reports under data/r2/
    4.5  correct DEPS: B4 gains data/r2/clean, B5 gains the tokenizer,
         C1 gains data/r1/eval_gen/case_index.json, C1-C3 gain the checkpoints
    4.6  assert counts after B6, not just exit codes
    4.7  DRY=1: cap every generator and eval, write to data/r2/dry/,
         redirect the guard report, skip the 4 GB predecay fetch and B5

## Phase 5 — dry run

    DRY=1 bash run_kg_chain.sh

Acceptance, all four:
  - every stage runs to completion
  - one output per stage under data/r2/dry/
  - the guard reports rather than crashes
  - ZERO mtime changes under data/r2/clean, data/r2/kg.json and shared_eval/,
    verified against a snapshot taken before the run

## Phase 6 — full run

CPU only. This machine hard-reset twice under sustained CUDA load on the MX450
(bugchecks 0x119 and 0x3B), and the GPU measured only 2.2x faster here.

Expected: graph ~2,400 entities; A4 v4 roughly 2.3x v3; guard 0/78 instructions,
0/71 scenarios, 0/N extraction.

## Phase 7 — Colab

    7.1  SFT on data/r2/a4_v4.jsonl
    7.2  instruction_eval, scenario_eval and the extraction items, against the
         Stage C base numbers this chain produced
    7.3  only then decide whether a kit v3 goes to the team
