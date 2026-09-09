#!/usr/bin/env bash
# run_kg_chain.sh — grow the knowledge graph, rebuild what depends on it,
#                   then measure what we cannot currently measure.
#
#   bash run_kg_chain.sh                 # start, or resume after a restart
#   tail -f data/r1/logs/kg_chain.log
#
# WHY A CHAIN AND NOT A SCRIPT PER STEP. Everything here depends on the graph:
# generate_a4_v2 turns its triples into all 13,993 training items,
# build_scenarios takes ground truth from it, build_instructions takes expected
# answers, and verify_against_kg checks model output against it. Rebuild the
# graph and leave any one of those stale and the mismatch is silent -- a
# scenario scored against a punishment the graph no longer holds still prints a
# percentage.
#
# THE BUILD STEPS ARE A HARD GATE. Stage A must pass entirely before Stage B
# runs. A4 that fails the contamination guard must never be trained on, and a
# measurement taken against a half-rebuilt graph is worse than no measurement,
# because it looks like a result.
#
# CPU ONLY, for the reason run_overnight.sh documents at length: this machine
# hard-reset twice under sustained CUDA load on the MX450, bugchecks 0x119 and
# 0x3B. The GPU measured only 2.2x faster here. Losing 2.2x beats losing the
# night.
#
# WHAT THIS DELIBERATELY DOES NOT DO
#
# No repack. Reweighting cannot fix correct-section: we hold 8,616,012 unique
# statute tokens, so 3% of a 12B run would need 42x repetition, deep past the
# point the Day 4 material puts the value of a repeat at zero -- and Round 1
# already ran India Code at 12x, so a defensible 4x would give the model LESS
# statute exposure than it has now. Three hours of packing to arrive where we
# started.
#
# No SFT and no GPU-bound evaluation. Those are minutes on a Colab T4 and hours
# here.

set -u
cd /d/SLM++ || exit 1
PY=./.venv/Scripts/python.exe
LOG=data/r1/logs/kg_chain.log
mkdir -p data/r1/logs data/r2/backup

say () { echo "[$(date '+%H:%M')] $*" | tee -a "$LOG"; }

# Each step is skipped only if its output is NEWER than its inputs. A plain
# file-exists skip is what let the eval chain reuse v2 results against v3
# items; staleness has to be part of the test.
newer () {  # newer <out> <in...>  -> 0 when out exists and beats every input
  [ -f "$1" ] || return 1
  local out=$1; shift
  for i in "$@"; do [ "$i" -nt "$out" ] && return 1; done
  return 0
}

step () {  # step <label> <out> <cmd...>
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

say "===== KG chain started ====="
say "      $($PY -c 'import json,io;d=json.load(io.open("data/r2/kg.json"));print(f"graph now: {len(d[chr(39)+chr(101)+chr(110)+chr(116)+chr(105)+chr(116)+chr(105)+chr(101)+chr(115)+chr(39)])} entities")' 2>/dev/null || echo 'graph: unreadable')"

# Keep the graph that produced today's numbers. Every eval ground truth came
# from it, so if a rebuild goes wrong there has to be something to compare to.
cp -f data/r2/kg.json "data/r2/backup/kg_$(date '+%m%d_%H%M').json" 2>/dev/null

# ---------------------------------------------------------------- STAGE A
# Grow the graph. Old-code entities first: India Code holds 609 IPC, 821 CrPC
# and 211 Evidence Act sections, so both sides of every mapping become
# grounded rather than one.
say ""
say "--- Stage A: grow the graph ---"
DEPS=(build_legal_kg.py data/r2/clean/bns__sections.parquet data/r2/ipc_bns.json)
step "A1 rebuild the graph" data/r2/kg.json \
     $PY build_legal_kg.py --out data/r2/kg.json

# A2 derives the two missing code pairs. It is the one step here that is an
# experiment rather than a build: the method is scored against the 523 KNOWN
# IPC->BNS pairs first, and only runs on the unknown pairs if precision holds.
# A missing mapping costs an annotation; a wrong one teaches false law at
# training weight.
DEPS=(derive_mappings.py data/r2/kg.json)
step "A2 derive CrPC->BNSS, Evid->BSA" data/r2/derived_mappings.json \
     $PY derive_mappings.py --out data/r2/derived_mappings.json

# ---------------------------------------------------------------- STAGE B
# Rebuild everything that reads the graph, in dependency order.
say ""
say "--- Stage B: rebuild what depends on it ---"
DEPS=(build_extraction_items.py data/r2/kg.json)
step "B1 extraction eval items" shared_eval/extraction.json \
     $PY build_extraction_items.py --out shared_eval/extraction.json

DEPS=(build_scenarios.py data/r2/kg.json data/r2/ipc_bns.json)
step "B2 scenarios" data/r2/scenarios_v2.json \
     $PY build_scenarios.py --out data/r2/scenarios_v2.json

DEPS=(build_instructions.py data/r2/kg.json)
step "B3 instruction items" shared_eval/instructions.json \
     $PY build_instructions.py --out shared_eval/instructions.json

# A4 last, because the guard checks it against B1-B3. Building it first would
# check against yesterday's evals.
DEPS=(generate_a4_v2.py generate_a4.py data/r2/kg.json
      shared_eval/instructions.json shared_eval/scenarios.json)
step "B4 A4 v4 (runs the contamination guard)" data/r2/a4_v4.jsonl \
     $PY generate_a4_v2.py --out data/r2/a4_v4.jsonl

DEPS=(pack_extra.py data/r2/a4_v4.jsonl)
step "B5 pack A4 to shards" data/r2/shards_extra_v4/extra_manifest.json \
     $PY pack_extra.py --in data/r2/a4_v4.jsonl \
        --tokenizer data/base/tokenizer_v2/bpe_32768_v2.json \
        --out data/r2/shards_extra_v4 --repeats 4

DEPS=(export_shared_eval.py data/r2/scenarios_v2.json data/r2/kg.json
      shared_eval/instructions.json)
step "B6 refreeze the kit" shared_eval/MANIFEST.json \
     $PY export_shared_eval.py --out shared_eval

# ---------------------------------------------------------------- STAGE C
# The measurements we lack. Ordered by value, because this will not all finish.
say ""
say "--- Stage C: measure (hours, ordered by value) ---"

# C1 is the one that makes every other scenario number interpretable. At 22
# items five seeds spanned 13.6% to 31.8%; at 71 the interval should be
# narrower, and nobody has checked.
for s in 1 2 3 4 5; do
  DEPS=(scenario_eval.py data/r2/scenarios_v2.json)
  step "C1.$s scenario seed variance (t=0.8, seed $s)" \
       "data/r1/reports/scen_base_t08_s$s.json" \
       $PY scenario_eval.py --ckpt data/r1/ckpt/model_bf16.pt --device cpu \
          --form completion --temperature 0.8 --seed "$s" \
          --scenarios data/r2/scenarios_v2.json \
          --out "data/r1/reports/scen_base_t08_s$s.json"
done

# predecay.pt is 4 GB and lives only on the Hub. Fetch it here rather than
# inside C2, so a download failure is one clear step rather than a confusing
# eval failure. Read access from this machine is verified.
if [ ! -f data/r1/ckpt/predecay.pt ]; then
  say "[run ] C2.0 fetch predecay.pt (4 GB)"
  if $PY -c "
from huggingface_hub import hf_hub_download
hf_hub_download('legalslm/legal-slm-336m','predecay.pt',local_dir='data/r1/ckpt')
" >>"$LOG" 2>&1; then say "[done] C2.0"; else
    say "[skip] C2.0 failed — C2 will be skipped, not fatal"; fi
fi

# C2: predecay.pt has never been scored on the kit, and Round 1 found it EIGHT
# POINTS better than final.pt at outcome prediction. It is a real candidate
# checkpoint that nothing has measured.
DEPS=(eval_kit_v2.py shared_eval/code_probe.json)
[ -f data/r1/ckpt/predecay.pt ] && step "C2 predecay.pt on the 821-item kit" data/r1/reports/kit/predecay_k0.json \
     $PY eval_kit_v2.py --items shared_eval/code_probe.json \
        --ckpt data/r1/ckpt/predecay.pt --k 0 --device cpu \
        --out data/r1/reports/kit/predecay_k0.json

# C3: a baseline for the new items, so the next SFT run has something to beat.
DEPS=(instruction_eval.py shared_eval/extraction.json)
step "C3 base model on the extraction items" \
     data/r1/reports/extraction_base.json \
     $PY instruction_eval.py --items shared_eval/extraction.json \
        --ckpt data/r1/ckpt/model_bf16.pt --device cpu \
        --out data/r1/reports/extraction_base.json

say ""
say "===== chain finished ====="
say "next, on Colab: SFT on data/r2/a4_v4.jsonl, then instruction_eval and"
say "scenario_eval against the base numbers this chain produced."
