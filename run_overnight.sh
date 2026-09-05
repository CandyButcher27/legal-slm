#!/usr/bin/env bash
# run_overnight.sh — chained, resumable evaluation runs.
#
#   bash run_overnight.sh            # start, or resume after a restart
#   tail -f data/r1/logs/overnight.log
#
# RESUMABLE BECAUSE THIS MACHINE RESTARTS. It restarted once mid-run already and
# cost three of six models. Every step writes one file and every runner exits
# immediately if that file exists, so re-running this script after a reboot
# picks up exactly where it stopped. Nothing is idempotent by accident -- the
# skip is checked in eval_kit_v2.py itself, not here.
#
# ORDERED BY VALUE, because it will not all finish. The gate comes first: kit
# v2 is unproven, and if it cannot separate our model from gpt2-medium then the
# rest of the night is wasted on a broken instrument. Few-shot second, since it
# answers two capability questions. The remaining models last -- they are
# comparison breadth, not the thing being decided.
#
# Budget at ~2s/item, 717 items: k=0 about 24 min per model, k=1 about 30, k=5
# about 60 because the prompts carry five exemplars. Two models through all
# three k values is roughly 4 hours; the other four at k=0 adds about 1.6.

set -u
cd /d/SLM++
PY=./.venv/Scripts/python.exe
ITEMS=shared_eval_v2/kit_v2_items.json
OUT=data/r1/reports/kit
LOG=data/r1/logs/overnight.log
mkdir -p "$OUT" data/r1/logs

step () {   # step <label> <outfile> <args...>
  local label=$1 out=$2; shift 2
  if [ -f "$out" ]; then
    echo "[skip] $label  ($out exists)"; return 0
  fi
  echo "[run ] $label  -> $out  $(date '+%H:%M')"
  $PY eval_kit_v2.py --items "$ITEMS" --out "$out" "$@" 2>&1 \
    | grep -viE "warning|symlink|Developer Mode|To support|Loading weights"
  if [ -f "$out" ]; then echo "[done] $label  $(date '+%H:%M')"
  else echo "[FAIL] $label -- continuing"; fi
}

OURS="--ckpt data/r1/ckpt/model_bf16.pt"

echo "===== overnight chain started $(date) ====="

# --- 1. THE GATE: can kit v2 separate our model from a control? -------------
step "ours k=0"        "$OUT/ours_k0.json"        $OURS --k 0
step "gpt2-medium k=0" "$OUT/gpt2-medium_k0.json" --hf openai-community/gpt2-medium --k 0

# --- 2. few-shot / zero-shot delta on both -----------------------------------
step "ours k=1"        "$OUT/ours_k1.json"        $OURS --k 1
step "gpt2-medium k=1" "$OUT/gpt2-medium_k1.json" --hf openai-community/gpt2-medium --k 1
step "ours k=5"        "$OUT/ours_k5.json"        $OURS --k 5
step "gpt2-medium k=5" "$OUT/gpt2-medium_k5.json" --hf openai-community/gpt2-medium --k 5

# --- 3. comparison breadth, zero-shot ---------------------------------------
for M in Qwen/Qwen2.5-0.5B HuggingFaceTB/SmolLM2-360M EleutherAI/pythia-410m \
         openai-community/gpt2; do
  N=$(echo "$M" | sed 's|.*/||')
  step "$N k=0" "$OUT/${N}_k0.json" --hf "$M" --k 0
done

# --- 4. only if the night is long ------------------------------------------
step "Qwen2.5-0.5B k=5" "$OUT/Qwen2.5-0.5B_k5.json" --hf Qwen/Qwen2.5-0.5B --k 5

echo "===== overnight chain finished $(date) ====="
ls -1 "$OUT"
