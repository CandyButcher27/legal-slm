#!/usr/bin/env bash
# run_kg_chain.sh — grow the knowledge graph, rebuild what depends on it,
#                   then measure what we cannot currently measure.
#
#   DRY=1 bash run_kg_chain.sh      rehearse end to end into data/r2/dry
#   bash run_kg_chain.sh            the real run
#   tail -f data/r2/logs/kg_chain.log
#
# WHY A CHAIN AND NOT A SCRIPT PER STEP. Everything here depends on the graph:
# generate_a4_v2 turns its triples into every training item, build_scenarios
# and build_instructions take their ground truth from it, and verify_against_kg
# checks model output against it. Rebuild the graph and leave any one of those
# stale and the mismatch is silent -- a scenario scored against a punishment
# the graph no longer holds still prints a percentage.
#
# THE BUILD STEPS ARE A HARD GATE. A4 that fails the contamination guard must
# never be trained on, and a measurement taken against a half-rebuilt graph is
# worse than no measurement, because it looks like a result.
#
# ORDER CORRECTIONS THIS VERSION CARRIES, each found by tracing what the
# scripts actually read rather than trusting the DEPS lines:
#
#   A0 is new. Without it A1 was a NO-OP: build_legal_kg globs
#      data/r2/clean/*__sections.parquet, only bns/bnss/bsa existed, and a
#      rebuild reproduced the same 1,059 entities every time.
#   A3 is new. derive_mappings wrote derived_mappings.json and NOTHING READ IT
#      -- the chain's only dangling node.
#   B6 MOVED AHEAD OF B4. The guard inside generate_a4_v2 reads shared_eval/,
#      which was not refrozen until B6, so A4 was checked against yesterday's
#      evals.
#   B4 gained data/r2/clean as a dependency. A0 writes there, so without it a
#      changed parquet left B4 skipping as "current".
#   C4 is new. The chain built the verifier's ground truth and never verified
#      anything with it.
#
# CPU ONLY, for the reason run_overnight.sh documents at length: this machine
# hard-reset twice under sustained CUDA load on the MX450, bugchecks 0x119 and
# 0x3B, and the GPU measured only 2.2x faster here.
#
# NO REPACK. Reweighting cannot fix correct-section: we hold 8,616,012 unique
# statute tokens, so 3% of a 12B run would need 42x repetition, and Round 1
# already ran India Code at 12x -- a defensible 4x would give the model LESS
# statute exposure than it has now.

set -u
cd /d/SLM++ || exit 1
PY=./.venv/Scripts/python.exe

# ---------------------------------------------------------------- DRY MODE
# The rehearsal runs the BUILDS AT FULL SIZE and caps only the evaluations.
# Building against a truncated graph would exercise different code paths than
# the real run -- empty validation sets, missing chapters -- so it would
# rehearse a program we are not going to run. The builds take minutes; the
# evals take hours, and they are what needs capping.
if [ "${DRY:-0}" = 1 ]; then
  R=data/r2/dry
  SHARED=$R/shared_eval
  LIM_SCEN="--limit 3"; LIM_INSTR="--limit 3"; LIM_KIT="--limit 20"
  # ONE seed, not five. C1 exists to measure seed variance, which a
  # rehearsal cannot do and does not need to; running it five times
  # exercises the same code path and, measured on the first dry run at
  # ~80s per scenario, costs 12 minutes to learn nothing new.
  SEEDS="1"
  TAG=" [DRY]"
  mkdir -p "$R"/{clean,kg,eval,reports/kit,shared_eval}
else
  R=data/r2
  # THE SHIPPED KIT IS NOT A CHAIN OUTPUT WHILE A ROUND IS IN FLIGHT.
  # B6 re-exports whatever SHARED names, and B2 re-runs whenever the graph is
  # newer than the scenarios -- so a chain run started during a benchmarking
  # round would rewrite shared_eval/ underneath six people who had just been
  # told to pull kit_version e6ed08ff3bb7 and run it. Stage it instead:
  #
  #     KIT_OUT=shared_eval_next bash run_kg_chain.sh
  #
  # then adopt the staged kit deliberately, with a version bump, once the round
  # is in. Defaults to shared_eval so a run outside a round behaves as before.
  SHARED=${KIT_OUT:-shared_eval}
  LIM_SCEN=""; LIM_INSTR=""; LIM_KIT=""
  SEEDS="1 2 3 4 5"
  TAG=""
fi
LOG=data/r2/logs/kg_chain$([ "${DRY:-0}" = 1 ] && echo "_dry").log
mkdir -p data/r2/logs "$R"/{clean,kg,eval,reports/kit,backup}

say () { echo "[$(date '+%H:%M')] $*" | tee -a "$LOG"; }

# Each step is skipped only if its output is NEWER than every input. A plain
# file-exists skip is what let an earlier eval chain reuse v2 results against
# v3 items; staleness has to be part of the test.
newer () {
  [ -f "$1" ] || return 1
  local out=$1; shift
  for i in "$@"; do [ -e "$i" ] && [ "$i" -nt "$out" ] && return 1; done
  return 0
}

step () {  # step <label> <out> <cmd...>   -- DEPS must be set first
  local label=$1 out=$2; shift 2
  if newer "$out" "${DEPS[@]}"; then
    say "[skip] $label — $out is current"
    return 0
  fi
  say "[run ] $label"
  if "$@" >>"$LOG" 2>&1; then
    say "[done] $label"
  else
    say "[FAIL] $label — chain stops here, downstream would use stale inputs"
    exit 1
  fi
}

say "===== KG chain started$TAG ====="
say "      outputs under $R, kit under $SHARED"

# Keep the graph that produced today's numbers. Every eval ground truth came
# from it, so if a rebuild goes wrong there has to be something to compare to.
[ "${DRY:-0}" = 1 ] || cp -f data/r2/kg.json \
  "data/r2/backup/kg_$(date '+%m%d_%H%M').json" 2>/dev/null

# ---------------------------------------------------------------- STAGE A
say ""
say "--- Stage A: grow the graph ---"

DEPS=(build_old_codes.py data/base/clean/indiacode__central_acts.parquet)
step "A0 IPC/CrPC/Evidence from India Code" "$R/clean/ipc__sections.parquet" \
     $PY build_old_codes.py --out "$R/clean"

# The 2023 codes are built once by build_code_corpus.py and are not rebuilt
# here; copy them in so A1's glob sees all six.
for c in bns bnss bsa; do
  [ -f "$R/clean/${c}__sections.parquet" ] || \
    cp -f "data/r2/clean/${c}__sections.parquet" "$R/clean/" 2>/dev/null
done

DEPS=(build_legal_kg.py "$R/clean" data/r2/ipc_bns.json)
step "A1 rebuild the graph" "$R/kg/kg_base.json" \
     $PY build_legal_kg.py --clean "$R/clean" --ipc-map data/r2/ipc_bns.json \
        --out "$R/kg/kg_base.json"

# A2 is the one step here that is an experiment rather than a build: the method
# is scored against the 523 KNOWN IPC->BNS pairs first and only emits if
# precision holds. It FAILS SOFT -- empty mappings, exit 0 -- because a hard
# exit at 2am would lose Stages B and C to a merely disappointing result.
DEPS=(derive_mappings.py "$R/kg/kg_base.json")
step "A2 derive CrPC->BNSS, Evid->BSA" "$R/derived_mappings.json" \
     $PY derive_mappings.py --kg "$R/kg/kg_base.json" \
        --out "$R/derived_mappings.json"

# A3b corroborates against an independently built table. Its fetch also fails
# soft: cached CSV, or pass through uncorroborated.
DEPS=(cross_check_mappings.py "$R/derived_mappings.json")
step "A3b cross-check against indiacode.ecourtsindia" \
     "$R/derived_mappings_checked.json" \
     $PY cross_check_mappings.py --derived "$R/derived_mappings.json" \
        --kg "$R/kg/kg_base.json" --csv data/r2/mapping_ecourtsindia.csv \
        --out "$R/derived_mappings_checked.json"

DEPS=(merge_mappings.py "$R/kg/kg_base.json" "$R/derived_mappings_checked.json")
step "A3 merge mappings into the graph" "$R/kg/kg_merged.json" \
     $PY merge_mappings.py --kg "$R/kg/kg_base.json" \
        --derived "$R/derived_mappings_checked.json" \
        --out "$R/kg/kg_merged.json" --stable "$R/kg.json"

# ---------------------------------------------------------------- STAGE B
say ""
say "--- Stage B: rebuild what depends on it ---"

DEPS=(build_extraction_items.py "$R/kg.json")
step "B1 extraction eval items" "$R/eval/extraction.json" \
     $PY build_extraction_items.py --kg "$R/kg.json" \
        --out "$R/eval/extraction.json"

DEPS=(build_scenarios.py "$R/kg.json" data/r2/ipc_bns.json)
step "B2 scenarios" "$R/scenarios_v2.json" \
     $PY build_scenarios.py --kg "$R/kg.json" --map data/r2/ipc_bns.json \
        --out "$R/scenarios_v2.json"

DEPS=(build_instructions.py "$R/kg.json")
step "B3 instruction items" "$R/eval/instructions.json" \
     $PY build_instructions.py --kg "$R/kg.json" \
        --out "$R/eval/instructions.json"

# B6 BEFORE B4. The guard inside generate_a4_v2 reads the kit directory, so
# refreezing afterwards checked A4 against the previous build's evals.
DEPS=(export_shared_eval.py "$R/scenarios_v2.json" "$R/eval/instructions.json"
      "$R/eval/extraction.json" "$R/kg.json")
step "B6 refreeze the kit" "$SHARED/MANIFEST.json" \
     $PY export_shared_eval.py --out "$SHARED" \
        --scenarios "$R/scenarios_v2.json" --evaldir "$R/eval"

# EXIT CODES ARE NOT ENOUGH HERE. export_shared_eval used to fall back to the
# 22 built-in scenarios and to omit instructions entirely, both silently and
# both exit 0. Those fallbacks are fatal now, but assert the counts anyway --
# the failure this catches is a kit that is well-formed and wrong.
say "[chk ] B6 item counts"
$PY - "$SHARED" <<'PYEOF' >>"$LOG" 2>&1 || { say "[FAIL] B6 count check"; exit 1; }
import io, json, sys
d = sys.argv[1]
m = json.load(io.open(f"{d}/MANIFEST.json", encoding="utf-8"))["files"]
want = {"scenarios.json": 60, "instructions.json": 70,
        "extraction.json": 60, "code_probe.json": 800}
for k, floor in want.items():
    n = m.get(k, {}).get("items", 0)
    print(f"  {k:20s} {n}")
    assert n >= floor, f"{k}: {n} items, expected at least {floor}"
print("  counts OK")
PYEOF
say "[done] B6 item counts"

# B4 depends on $R/clean as well as the graph: generate_a4_v2 reads the section
# bodies from there for its bare_act items.
DEPS=(generate_a4_v2.py generate_a4.py "$R/kg.json" "$R/clean"
      "$SHARED/MANIFEST.json")
step "B4 A4 v4 + contamination guard" "$R/a4_v4.jsonl" \
     $PY generate_a4_v2.py --kg "$R/kg.json" --clean "$R/clean" \
        --out "$R/a4_v4.jsonl" --shared "$SHARED" \
        --guard-report "$R/guard_report_v4.json"

if [ "${DRY:-0}" = 1 ]; then
  say "[skip] B5 pack — DRY"
else
  DEPS=(pack_extra.py "$R/a4_v4.jsonl" data/base/tokenizer_v2/bpe_32768_v2.json)
  step "B5 pack A4 to shards" "$R/shards_extra_v4/extra_manifest.json" \
       $PY pack_extra.py --in "$R/a4_v4.jsonl" \
          --tokenizer data/base/tokenizer_v2/bpe_32768_v2.json \
          --out "$R/shards_extra_v4" --repeats 4
fi

# ---------------------------------------------------------------- STAGE C
say ""
say "--- Stage C: measure (hours, ordered by value) ---"

# C1 is what makes every other scenario number interpretable. At 22 items five
# seeds spanned 13.6% to 31.8%; at 71 the interval should be narrower, and
# nobody has checked.
for s in $SEEDS; do
  DEPS=(scenario_eval.py "$R/scenarios_v2.json" data/r1/ckpt/model_bf16.pt
        data/r1/eval_gen/case_index.json)
  step "C1.$s scenario seed variance (t=0.8, seed $s)" \
       "$R/reports/scen_base_t08_s$s.json" \
       $PY scenario_eval.py --ckpt data/r1/ckpt/model_bf16.pt --device cpu \
          --form completion --temperature 0.8 --seed "$s" $LIM_SCEN \
          --scenarios "$R/scenarios_v2.json" \
          --out "$R/reports/scen_base_t08_s$s.json"
done

# predecay.pt is 4 GB and lives only on the Hub. Fetch it as its own step so a
# download failure is one clear line rather than a confusing eval failure.
if [ "${DRY:-0}" = 1 ]; then
  say "[skip] C2 — DRY (4 GB fetch)"
else
  if [ ! -f data/r1/ckpt/predecay.pt ]; then
    say "[run ] C2.0 fetch predecay.pt (4 GB)"
    if $PY -c "
from huggingface_hub import hf_hub_download
hf_hub_download('legalslm/legal-slm-336m','predecay.pt',local_dir='data/r1/ckpt')
" >>"$LOG" 2>&1; then say "[done] C2.0"; else
      say "[skip] C2.0 failed — C2 will be skipped, not fatal"; fi
  fi
  # predecay.pt has never been scored on the kit, and Round 1 found it EIGHT
  # POINTS better than final.pt at outcome prediction. A real candidate
  # checkpoint that nothing has measured.
  if [ -f data/r1/ckpt/predecay.pt ]; then
    DEPS=(eval_kit_v2.py "$SHARED/code_probe.json" data/r1/ckpt/predecay.pt)
    step "C2 predecay.pt on the kit" "$R/reports/kit/predecay_k0.json" \
         $PY eval_kit_v2.py --items "$SHARED/code_probe.json" \
            --ckpt data/r1/ckpt/predecay.pt --k 0 --device cpu $LIM_KIT \
            --out "$R/reports/kit/predecay_k0.json"
  fi
fi

# C3: a baseline on the new items, so the next SFT run has something to beat.
DEPS=(instruction_eval.py "$R/eval/extraction.json" data/r1/ckpt/model_bf16.pt)
step "C3 base model on the extraction items" \
     "$R/reports/extraction_base.json" \
     $PY instruction_eval.py --items "$R/eval/extraction.json" \
        --ckpt data/r1/ckpt/model_bf16.pt --device cpu $LIM_INSTR \
        --out "$R/reports/extraction_base.json"

# C4 closes the loop: the graph is not just the source of the training data,
# it is the checker. Invented sections, terms outside the statutory envelope,
# a repealed provision cited as current law.
DEPS=(verify_against_kg.py "$R/kg.json" "$R/reports/scen_base_t08_s1.json")
step "C4 verify scenario output against the graph" \
     "$R/reports/verify_scen.json" \
     $PY verify_against_kg.py --kg "$R/kg.json" \
        --text "$R/reports/scen_base_t08_s1.json" --field output --free \
        --report "$R/reports/verify_scen.json"

say ""
say "===== chain finished$TAG ====="
if [ "${DRY:-0}" = 1 ]; then
  say "rehearsal only. Nothing under data/r2/clean, data/r2/kg.json or"
  say "shared_eval/ was touched — check that with the mtime snapshot before"
  say "starting the real run."
else
  say "next, on Colab: SFT on $R/a4_v4.jsonl, then instruction_eval,"
  say "scenario_eval and the extraction items against the Stage C baselines."
fi
