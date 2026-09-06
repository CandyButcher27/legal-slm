#!/usr/bin/env bash
# run_overnight.sh — chained, resumable evaluation runs.
#
#   bash run_overnight.sh            # start, or resume after a restart
#   tail -f data/r1/logs/overnight.log
#
# CPU ONLY, DELIBERATELY. This machine hard-reset twice on 2026-09-05, at 10:56
# and 23:37. Both were GPU driver bugchecks under sustained CUDA load on the
# MX450 -- Event 41 with BugcheckCode 0x119 VIDEO_SCHEDULER_INTERNAL_ERROR and
# 0x3B SYSTEM_SERVICE_EXCEPTION, no BSOD, no thermal event, PowerButton=0. Not
# memory: Windows kills a process on OOM, it does not reset the machine. The
# 23:37 reset landed while a GPU eval was running.
#
# The GPU was measured at only 2.2x CPU here (2.38s vs 5.18s per 1024-token
# forward on gpt2-medium), so forcing CPU trades a small factor for not losing
# the night. Override with DEVICE="" if the driver is ever fixed.
#
# RESUMABLE. Every runner exits immediately if its output file exists, so a
# reset costs one step rather than the whole run. The skip lives in
# eval_kit_v2.py, not here, so it holds however this is invoked.
#
# ITEMS ARE v3. v2 tied our model with gpt2-medium at 47.9% vs 47.8% over 1,523
# items -- not because the model is weak but because 51% of the items were
# answerable by stemmed word overlap, and gpt2-medium is the better general
# language model. Splitting the same items showed the tie was two opposite
# effects cancelling: leaky items gpt2 +5.4, clean items ours +6.5. v3 applies
# the stemmed guard and drops heading:* outright. 751 items, 0 leaky.
#
# ORDERED BY VALUE, because it will not all finish. The gate comes first: kit
# v2 is unproven, and if it cannot separate our model from gpt2-medium then the
# rest of the night is spent on a broken instrument.
#
# k=1 is dropped. On CPU the full k=0/1/5 sweep no longer fits, and the
# few-shot question needs the two ends of the range, not the middle.

set -u
cd /d/SLM++
PY=./.venv/Scripts/python.exe
DEVICE="--device cpu"
# THE SHIPPED KIT, not the development set. Two reasons, both learned
# the hard way. The dev set was rebuilt mid-chain when the multi-step
# task went in, so ours k=0 scored 1,040 items and everything after it
# 1,177 -- the gate compared two models on different questions for the
# third time in this project. And the team runs shared_eval/, so a
# local run against the dev set can never be a baseline for what they
# send back. 821 items is also ~30% less CPU per model.
ITEMS=shared_eval/code_probe.json
OUT=data/r1/reports/kit
mkdir -p "$OUT" data/r1/logs

step () {   # step <label> <outfile> <args...>
  local label=$1 out=$2; shift 2
  # NO FILE-EXISTS SKIP HERE. eval_kit_v2 skips only when the output was built
  # on the SAME item set, comparing a recorded hash. A shell-level "-f" test
  # pre-empted that check entirely and silently reused gate results computed
  # on a different item set -- exactly the failure the hash guard was added to
  # prevent, defeated by the wrapper around it.
  echo "[run ] $label  -> $out  $(date '+%H:%M')"
  # --line-buffered or grep holds every progress line until the step ends,
  # which makes an overnight run opaque exactly when it needs watching
  $PY eval_kit_v2.py --items "$ITEMS" --out "$out" $DEVICE "$@" 2>&1 \
    | grep -v --line-buffered -iE "warning|symlink|Developer Mode|To support|Loading weights"
  if [ -f "$out" ]; then echo "[done] $label  $(date '+%H:%M')"
  else echo "[FAIL] $label -- continuing"; fi
}

OURS="--ckpt data/r1/ckpt/model_bf16.pt"

echo "===== overnight chain started $(date) ====="
echo "      device: CPU (GPU driver bugchecks -- see header)"

# --- 1. THE GATE: can kit v2 separate our model from a control? -------------
step "ours k=0"        "$OUT/ours_k0.json"        $OURS --k 0
step "gpt2-medium k=0" "$OUT/gpt2-medium_k0.json" --hf openai-community/gpt2-medium --k 0

# --- 2. few-shot: the delta against k=0 is the measurement -------------------
step "ours k=3"        "$OUT/ours_k3.json"        $OURS --k 3
step "gpt2-medium k=3" "$OUT/gpt2-medium_k3.json" --hf openai-community/gpt2-medium --k 3

# --- 3. comparison breadth, zero-shot ---------------------------------------
for M in Qwen/Qwen2.5-0.5B HuggingFaceTB/SmolLM2-360M EleutherAI/pythia-410m \
         openai-community/gpt2; do
  N=$(echo "$M" | sed 's|.*/||')
  step "$N k=0" "$OUT/${N}_k0.json" --hf "$M" --k 0
done

echo "===== overnight chain finished $(date) ====="
ls -1 "$OUT"
