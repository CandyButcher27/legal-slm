#!/usr/bin/env bash
# bootstrap_gpu.sh — set up /workspace on the H100 box and start the run.
#
#   ssh -p 21510 TEAM@global.prd.ga.run.brev.nvidia.com
#   git clone https://github.com/CandyButcher27/legal-slm.git && cd legal-slm
#   export HF_TOKEN=hf_...            # fine-grained, scoped to the two repos
#   bash bootstrap_gpu.sh
#
# DO NOT SCP THE SHARDS. They are 24 GB and the laptop uplink measured
# 3.9 MB/s — about 1.7 hours of the compute window spent watching a progress
# bar. This box pulls the same 24 GB from the Hub over a datacentre link.
# Uploading to Hugging Face first is what makes that possible.
#
# /workspace IS DELETED WHEN THE WINDOW CLOSES. Nothing written here survives.
# That is why --hf-repo is not optional: checkpoints must leave the box while
# the run is still going, not afterwards.
set -euo pipefail

REPO_DATA=legalslm/legal-slm-shards
REPO_MODEL=legalslm/legal-slm-336m
SHARDS=/workspace/shards
CKPT=/workspace/ckpt
HOURS=${HOURS:-19.5}          # leave 30 min of the 20-hour block as headroom
MICRO=${MICRO:-24}            # per-GPU micro-batch
ACCUM=${ACCUM:-8}             # MICRO * ACCUM * 1024 tokens per optimizer step

# MEMORY, ESTIMATED RATHER THAN GUESSED. 336.7M params, seq 1024, bf16 autocast
# over fp32 master weights:
#   params + grads + Adam moments, all fp32        ~5.4 GB   fixed
#   activations, 24 layers x ~15 tensors x T x d   ~0.75 GB  per sample
#   logits B x T x 32768, bf16 plus the fp32
#     upcast inside cross_entropy                  ~0.29 GB  per sample
# MICRO=24 therefore lands near 30 GB and fits an 80 GB H100 with headroom.
# If it OOMs regardless, MICRO=16 ACCUM=12 keeps tokens-per-step identical.

echo "=== 0. sanity ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0))"
: "${HF_TOKEN:?set HF_TOKEN before running (fine-grained, read on shards, write on model)}"

echo "=== 1. deps (torch is already here; do not reinstall it) ==="
pip install -q -r requirements-gpu.txt
python -c "import tokenizers, huggingface_hub; print('tokenizers', tokenizers.__version__, '| hub', huggingface_hub.__version__)"

echo "=== 2. pull the corpus (~24 GB) ==="
mkdir -p "$SHARDS" "$CKPT"
hf download "$REPO_DATA" --repo-type dataset --local-dir "$SHARDS"
ls "$SHARDS"/*.bin | wc -l
du -sh "$SHARDS"

echo "=== 3. verify what arrived, before spending GPU time on it ==="
python - <<'PY'
import glob, os, numpy as np, json
from tokenizers import Tokenizer
d = "/workspace/shards"
f = sorted(glob.glob(os.path.join(d, "*.bin")))
tok = Tokenizer.from_file(os.path.join(d, "bpe_32768_v2.json"))
tot = 0
for p in f:
    n = os.path.getsize(p) // 2
    tot += n
    assert n % 1024 == 0, f"{p} is not sequence-aligned"
print(f"  {len(f)} shards, {tot:,} tokens, all 1024-aligned")
a = np.fromfile(f[0], dtype=np.uint16, count=6)
head = [tok.id_to_token(int(i)) for i in a]
print("  head:", head)
assert head[0].startswith("<|jur:"), "tokenizer does not match these shards"
m = json.load(open(os.path.join(d, "manifest.json")))
print(f"  manifest: {m['documents']:,} docs, {m['total_tokens']:,} tokens, "
      f"{m['heldout_excluded']:,} held out")
PY

echo "=== 4. launch under tmux so an SSH drop does not kill 20 hours ==="
END=$(python -c "import datetime;print((datetime.datetime.now()+datetime.timedelta(hours=$HOURS)).isoformat(timespec='minutes'))")
echo "  will decay and stop by $END"
echo "  batch: $MICRO x $ACCUM x 1024 = $((MICRO*ACCUM*1024)) tokens/step"
# THE TOKEN GOES THROUGH THE ENVIRONMENT, NOT THE COMMAND LINE. tmux keeps the
# command string, and `ps` shows it to every other user on a shared box.
tmux kill-session -t train 2>/dev/null || true
tmux new-session -d -s train "
  cd $PWD &&
  python -u train.py \
    --shards $SHARDS \
    --tokenizer $SHARDS/bpe_32768_v2.json \
    --eval-dir /workspace/eval2 \
    --out $CKPT \
    --end-by $END \
    --hf-repo $REPO_MODEL \
    --micro-batch $MICRO --grad-accum $ACCUM --seq-len 1024 \
    --ckpt-minutes 20 --val-every 500 \
    2>&1 | tee /workspace/train.log
"
sleep 25
tmux capture-pane -pt train | tail -20
cat <<EOF

  attached?  tmux attach -t train      (detach with ctrl-b then d)
  progress   tail -f /workspace/train.log
  gpu        watch -n5 nvidia-smi

  The two gates abort within minutes if MFU or loss is wrong. Watch for them
  before walking away: a failed gate now is cheap, at hour six it is not.
EOF
