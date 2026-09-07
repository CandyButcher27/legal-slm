#!/usr/bin/env bash
# bootstrap_gpu.sh — set up the H100/H200 box and start the run.
#
#   ssh -p 21510 TEAM@global.prd.ga.run.brev.nvidia.com
#   export HF_TOKEN=hf_...            # fine-grained, scoped to the two repos
#   SHARDS=/data1/.../workspaces/team06/legal-slm-shards bash bootstrap_gpu.sh
#
# SHARDS defaults to /workspace/shards but is an override, because the team's
# real directory on this cluster is not under /workspace. Everything else
# (checkpoints, eval sets, the log) defaults to siblings of it.
#
# DO NOT SCP THE SHARDS. They are 24 GB and the laptop uplink measured
# 3.9 MB/s — about 1.7 hours of the compute window spent watching a progress
# bar. This box pulls the same 24 GB from the Hub over a datacentre link.
# Uploading to Hugging Face first is what makes that possible.
#
# THE WORKSPACE IS DELETED WHEN THE WINDOW CLOSES. Nothing written there survives.
# That is why --hf-repo is not optional: checkpoints must leave the box while
# the run is still going, not afterwards.
set -euo pipefail

REPO_DATA=legalslm/legal-slm-shards
REPO_MODEL=legalslm/legal-slm-336m
REPO_EVAL=legalslm/legal-slm-eval

# PATHS ARE NOT /workspace EVERYWHERE. On this cluster /workspace is a
# convenience entry point and the team's real directory is elsewhere, e.g.
#   /data1/users/usr1-iairo/pramana-bootcamp/nosudo/workspaces/team06
# So SHARDS is an override, and EVAL/CKPT default to siblings of whatever it
# points at rather than to a hardcoded /workspace. Point SHARDS at an existing
# download and the corpus fetch is skipped entirely.
#
#   SHARDS=/data1/.../team06/legal-slm-shards bash bootstrap_gpu.sh
SHARDS=${SHARDS:-/workspace/shards}
TEAMDIR=${TEAMDIR:-$(dirname "$SHARDS")}
CKPT=${CKPT:-$TEAMDIR/ckpt}
EVAL=${EVAL:-$TEAMDIR/eval2}
LOG=${LOG:-$TEAMDIR/train.log}
# Distinct session name so bootstrap's kill-session cannot take out a shell
# you were working in. Override with SESSION=... for a second concurrent run.
SESSION=${SESSION:-slm-train}
# torch.compile measured +16.3% throughput on an H200 at this size (121,477 ->
# 141,320 tok/s, MFU 26.4% -> 30.7%). At d_model=1024 the GEMMs are small and
# the run is bandwidth- and launch-bound, so fusing RMSNorm and the elementwise
# work is worth far more than a bigger batch: MICRO 48 -> 64 gained 1%.
# Costs 2-4 min of compilation at startup. COMPILE=0 to disable.
# ROUND 2 KNOBS.
#
# DOWNLOAD_ONLY=1 fetches the corpus and checkpoints and stops before launching.
# Round 2's new shards are built on the laptop while this download runs, so
# starting a run here first would burn the window on the old mixture and have
# to be killed. Fetch is the long pole; launching is seconds.
#
# RESUME=<path> continues an existing checkpoint instead of starting over.
# Without it train.py begins from random weights, which for Round 2 would throw
# away the 17h43m already spent -- WSD exists precisely so slot 2 can pick up
# predecay.pt, continue the stable phase and decay at the end.
DOWNLOAD_ONLY=${DOWNLOAD_ONLY:-0}
RESUME=${RESUME:-}
# RESET_DATA=1, with RESUME, continues the WEIGHTS while restarting the corpus
# from the beginning. A second epoch needs it: data_progress is a fraction of
# the shard set, so a checkpoint saved late in Round 1 would confine the whole
# of Round 2 to the tail of the data.
RESET_DATA=${RESET_DATA:-0}
# CHECKPOINT CADENCE, sized against the 100 GB private quota. The Hub keeps
# every version, so cadence is a storage decision as much as a safety one:
#   model_bf16 0.66 GB every CKPT_MIN, latest.pt 4 GB every FULL_HOURS
#   15 min + 1.5 h over a 13-hour run = 34 + 32 = 66 GB, with margin
# FULL_HOURS matters more than it looks. latest.pt is the ONLY file carrying
# optimizer state, so it is what a decay phase run elsewhere -- on Colab, after
# this window closes -- must resume from. model_bf16.pt is weights only, and
# resuming from that restarts Adam and eats a loss spike. train.py's stock
# default of 4 hours would put up to four hours of work at risk of exactly that.
# CHECKPOINT NAMES MUST NOT COLLIDE ACROSS RUNS. push() uses the basename as
# the path in the Hub repo, so a second run writing the stock names overwrites
# the first run's predecay.pt, latest.pt, model_bf16.pt and final.pt -- the
# files every published benchmark number refers to. The Hub keeps history, so
# they would be recoverable by revision, but nothing would say they had gone.
# One prefix covers both the local directory and the repo path, so Round 1's
# files stay readable side by side with Round 2's rather than under a revision.
PREFIX=${PREFIX:-r2_}
CKPT_MIN=${CKPT_MIN:-15}
FULL_HOURS=${FULL_HOURS:-1.5}
DECAY_FRAC=${DECAY_FRAC:-}
# DECAY ON DEMAND. HOURS is a guess made before the run and cannot be corrected
# inside it, so a window that closes early leaves an UNDECAYED checkpoint --
# Round 1 measured that at 0.5885 against 0.5029 statutes BPB. Create the file
# and the trainer starts decaying at once:
#     touch $TEAMDIR/DECAY_NOW
# It finishes DECAY_MINUTES later and saves normally.
DECAY_NOW_FILE=${DECAY_NOW_FILE:-$TEAMDIR/DECAY_NOW}
DECAY_MINUTES=${DECAY_MINUTES:-30}
COMPILE=${COMPILE:-1}
HOURS=${HOURS:-19.5}          # leave 30 min of the 20-hour block as headroom
MICRO=${MICRO:-24}            # per-GPU micro-batch (auto-sized below unless MICRO_SET=1)
MICRO_SET=${MICRO_SET:-}      # set to 1 to force your own MICRO/ACCUM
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
# -i 0 ONLY. On a Node B allocation the host shows all eight cards but exactly
# one is ours, and the environment is already locked to it. CUDA_VISIBLE_DEVICES
# is deliberately never set or unset anywhere in this script: the allocation is
# handled upstream, and overriding it is a violation of the lease.
nvidia-smi -i 0 --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -c "import torch;print('torch',torch.__version__,'| cuda',torch.cuda.is_available(),'|',torch.cuda.get_device_name(0))"

# Size the micro-batch to the card actually allocated. Fixed cost is ~5.4 GB
# (fp32 params, grads and Adam moments) and each sample adds ~1.04 GB of
# activations plus logits. All three settings below emit the SAME 196,608
# tokens per optimizer step, so changing it does not change the training maths.
VRAM_GB=$(nvidia-smi -i 0 --query-gpu=memory.total --format=csv,noheader,nounits | awk '{printf "%d", $1/1024}')
if [ -z "${MICRO_SET:-}" ]; then
  if   [ "$VRAM_GB" -ge 100 ]; then MICRO=48; ACCUM=4    # H200, 141 GB
  elif [ "$VRAM_GB" -ge 70  ]; then MICRO=24; ACCUM=8    # H100, 80 GB
  else                              MICRO=16; ACCUM=12
  fi
fi
echo "  ${VRAM_GB} GB card -> MICRO=$MICRO ACCUM=$ACCUM ($((MICRO*ACCUM*1024)) tokens/step)"
: "${HF_TOKEN:?set HF_TOKEN before running (fine-grained, read on shards, write on model)}"

echo "=== 1. deps (torch is already here; do not reinstall it) ==="
pip install -q -r requirements-gpu.txt
python -c "import tokenizers, huggingface_hub; print('tokenizers', tokenizers.__version__, '| hub', huggingface_hub.__version__)"

echo "=== 2. corpus (~24 GB) and eval sets (~290 MB) ==="
mkdir -p "$SHARDS" "$CKPT" "$EVAL"
echo "  shards -> $SHARDS"
echo "  ckpt   -> $CKPT"
echo "  eval   -> $EVAL"
# DOWNLOAD THROUGH THE PYTHON API, NOT A CLI. The `hf` command exists only in
# huggingface_hub >= 1.0; the 0.x line ships the same tool as `huggingface-cli`,
# and this cluster has 0.36.2. Rather than force an upgrade on a shared node, or
# branch on which binary is present and hope it is on PATH, call
# snapshot_download directly — it has the same name and behaviour in both lines
# and needs nothing on PATH at all.
# HF_HUB_ENABLE_HF_TRANSFER=1 IS SET ON THIS CLUSTER BUT hf_transfer IS NOT
# INSTALLED, which makes every download raise ValueError before it starts.
# The variable only selects a faster Rust downloader; without it the hub uses
# plain HTTP, which is entirely adequate for 290 MB. Turn it off unless the
# package is actually importable, so the run does not depend on the caller
# having noticed.
if ! python -c "import hf_transfer" 2>/dev/null; then
  if [ "${HF_HUB_ENABLE_HF_TRANSFER:-0}" != "0" ]; then
    echo "  hf_transfer requested but not installed — falling back to HTTP"
  fi
  export HF_HUB_ENABLE_HF_TRANSFER=0
fi

hf_get () {   # hf_get <repo_id> <dest>
  REPO="$1" DEST="$2" python - <<'PY'
import os
from huggingface_hub import snapshot_download
p = snapshot_download(repo_id=os.environ["REPO"], repo_type="dataset",
                      local_dir=os.environ["DEST"])
print(f"    -> {p}")
PY
}

# COUNT WITH find, NOT ls. `ls *.bin` on an empty directory exits 2, and
# under `set -o pipefail` the assignment takes that status, so `set -e`
# killed the script here -- silently, right after printing the paths, on
# every FRESH box. Round 1 never saw it because the directory already had
# files. find succeeds on no matches, which is the behaviour wanted.
HAVE=$(find "$SHARDS" -maxdepth 1 -name "*.bin" 2>/dev/null | wc -l)
if [ "$HAVE" -ge 121 ] && [ -f "$SHARDS/bpe_32768_v2.json" ]; then
  echo "  $HAVE shards already present — skipping the 24 GB download"
else
  echo "  $HAVE/121 shards present — downloading"
  hf_get "$REPO_DATA" "$SHARDS"
fi
find "$SHARDS" -maxdepth 1 -name "*.bin" | wc -l
du -sh "$SHARDS"
# WITHOUT THESE THE RUN IS BLIND TO FORGETTING. train.py prints "no per-slice
# sets found" and trains anyway, so a missing eval directory costs the one
# measurement the anneal phase makes most necessary — and costs it silently.
hf_get "$REPO_EVAL" "$EVAL"
find "$EVAL" -maxdepth 1 -name "ppl_*.json" | wc -l

echo "=== 3. verify what arrived, before spending GPU time on it ==="
# SHARDS is passed through the environment, not interpolated: the verification
# block hardcoded /workspace/shards and would have checked the wrong directory
# (or crashed) the moment the corpus lived anywhere else.
SHARDS="$SHARDS" python - <<'PY'
import glob, os, numpy as np, json
from tokenizers import Tokenizer
d = os.environ["SHARDS"]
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

# PERSIST THE TOKEN TO DISK BEFORE HANDING OFF TO tmux. A tmux server that
# predates your login keeps its OWN environment, and `tmux new-session`
# inherits from the server rather than from the calling shell -- so HF_TOKEN
# set in your terminal never reaches the training process. It authenticates as
# nobody, cannot see a private repo, falls through to creating one, and dies
# with "403: you don't have the rights to create a model". The write probe in
# the same shell succeeds the whole time, which makes it look like anything but
# an environment problem. Writing the token to ~/.cache/huggingface/token makes
# it independent of the environment entirely.
python - <<'PY'
import os
from huggingface_hub import login, HfApi
login(token=os.environ["HF_TOKEN"], add_to_git_credential=False)
print(f"  token persisted; whoami = {HfApi().whoami()['name']}")
PY

if [ "$DOWNLOAD_ONLY" = 1 ]; then
  cat <<EOF

=== DOWNLOAD_ONLY: stopping before launch ===

  shards     $SHARDS
  eval       $EVAL
  ckpt       $CKPT

  Add the Round 2 shards to \$SHARDS (the loader globs *.bin and never reads
  manifest.json, so new files are picked up without a repack), then launch:

    RESUME=$CKPT/predecay.pt bash bootstrap_gpu.sh

EOF
  exit 0
fi

echo "=== 4. launch under tmux so an SSH drop does not kill 20 hours ==="
END=$(python -c "import datetime;print((datetime.datetime.now()+datetime.timedelta(hours=$HOURS)).isoformat(timespec='minutes'))")
echo "  will decay and stop by $END"
if [ -n "$RESUME" ]; then
  echo "  RESUMING from $RESUME"
  if [ "$RESET_DATA" = 1 ]; then
    echo "  data stream RESTARTS at 0 (--reset-data-position)"
    echo "  end the run early and cleanly:  touch $DECAY_NOW_FILE"
  else
    echo "  data stream CONTINUES from the checkpoint's position — for a"
    echo "  second epoch you almost certainly want RESET_DATA=1"
  fi
  [ -f "$RESUME" ] || { echo "  ERROR: $RESUME does not exist"; exit 1; }
else
  echo "  starting from RANDOM WEIGHTS (no RESUME set) — intended?"
fi
echo "  batch: $MICRO x $ACCUM x 1024 = $((MICRO*ACCUM*1024)) tokens/step"
# THE TOKEN GOES THROUGH THE ENVIRONMENT, NOT THE COMMAND LINE. tmux keeps the
# command string, and `ps` shows it to every other user on a shared box.
tmux kill-session -t "$SESSION" 2>/dev/null || true
tmux new-session -d -s "$SESSION" "
  cd $PWD &&
  python -u train.py \
    --shards $SHARDS \
    --tokenizer $SHARDS/bpe_32768_v2.json \
    --eval-dir $EVAL \
    --out $CKPT \
    --end-by $END \
    --hf-repo $REPO_MODEL \
    --arch modern $( [ "$COMPILE" = 1 ] && echo --compile ) $( [ -n "$RESUME" ] && echo --resume $RESUME ) $( [ "$RESET_DATA" = 1 ] && echo --reset-data-position ) \
    --micro-batch $MICRO --grad-accum $ACCUM --seq-len 1024 \
    --decay-now-file $DECAY_NOW_FILE --decay-minutes $DECAY_MINUTES --ckpt-prefix $PREFIX --ckpt-minutes $CKPT_MIN --ckpt-full-hours $FULL_HOURS $( [ -n "$DECAY_FRAC" ] && echo --decay-frac $DECAY_FRAC ) --val-every 500 \
    2>&1 | tee $LOG
"
sleep 25
tmux capture-pane -pt "$SESSION" | tail -20
cat <<EOF

  attach     tmux attach -t $SESSION    (detach with ctrl-b then d)
  progress   tail -f $LOG
  gpu        watch -n5 nvidia-smi -i 0     (only our allocated card)

  The two gates abort within minutes if MFU or loss is wrong. Watch for them
  before walking away: a failed gate now is cheap, at hour six it is not.
EOF
