#!/usr/bin/env bash
# Slot 2 bootstrap — run this FIRST on the H200 box, before train.py.
#
# Every check here exists because the thing it checks has already gone wrong
# once on this project. The slot is six hours and there is no second one, so
# the cost of a check that never fires is a few seconds and the cost of a
# missing one is the whole slot.
#
#   bash bootstrap_slot2.sh --data-only   # BEFORE the slot: stage and verify data,
#                                         # skipping every GPU check
#   bash bootstrap_slot2.sh               # verify everything, changes nothing
#   bash bootstrap_slot2.sh --go          # verify, then print the train command
#
# --data-only exists because the 28 GB download does not need the GPU and should
# not be paid for out of a six-hour slot. The allocation is a systemd cgroup
# DeviceAllow, not a login restriction -- /dev/nvidia* read crw-rw-rw- while
# access was denied -- so the box is reachable beforehand and the transfer can
# run then. Without this flag the GPU check fails first and exits before saying
# anything about the data.
#
set -uo pipefail

DATA_ONLY=0
for arg in "$@"; do [ "$arg" = "--data-only" ] && DATA_ONLY=1; done

REPO_MODEL=legalslm/legal-slm-336m
REPO_SHARDS=legalslm/legal-slm-shards
WORK=${WORK:-$HOME/slot2}
SHARDS=$WORK/shards
TOKJSON=$SHARDS/bpe_32768_v2.json
FAIL=0

say()  { printf '  %-34s %s\n' "$1" "$2"; }
bad()  { printf '  %-34s FAIL  %s\n' "$1" "$2"; FAIL=1; }

echo
echo "=== slot 2 bootstrap ==="
echo

# --------------------------------------------------------------- 1. the GPU
if [ "$DATA_ONLY" -eq 1 ]; then
    say "GPU checks" "SKIPPED (--data-only); re-run without it once the slot opens"
else
# The allocation is a systemd cgroup DeviceAllow, not file permissions:
# /dev/nvidia* read crw-rw-rw- while access was denied. nvidia-smi succeeding
# is NOT proof that torch can allocate.
if ! nvidia-smi >/dev/null 2>&1; then
    bad "nvidia-smi" "no driver response"
else
    say "nvidia-smi" "$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
fi
python - <<'PY'
import sys
try:
    import torch
    ok = torch.cuda.is_available()
    print("  %-34s %s" % ("torch.cuda", "ok, %d device(s)" % torch.cuda.device_count() if ok else "FAIL not available"))
    if ok:
        a = torch.zeros(1024, 1024, device="cuda:0")   # actually allocate
        print("  %-34s ok" % "cuda:0 allocation")
except Exception as e:
    print("  %-34s FAIL %s" % ("torch.cuda", e)); sys.exit(1)
PY
[ $? -ne 0 ] && FAIL=1

# ONE GPU ONLY. The allocation rule is strict: cuda:0, never touch
# CUDA_VISIBLE_DEVICES, never a multi-GPU job. Violations have consequences.
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    bad "CUDA_VISIBLE_DEVICES" "set to '$CUDA_VISIBLE_DEVICES' -- unset it and use cuda:0"
else
    say "CUDA_VISIBLE_DEVICES" "unset (correct)"
fi

fi

# ------------------------------------------------------- 2. the HF token
# A tmux server predating the login hands new sessions ITS environment, not
# the caller's. HF_TOKEN exported in the shell never reached the training
# process, which authenticated as nobody and died on 403 -- while a write
# probe in the SAME shell succeeded throughout. So the token goes in the file,
# and the check is "can this process see the private repo", not "is the
# variable set".
TOKFILE=$HOME/.cache/huggingface/token
if [ ! -s "$TOKFILE" ]; then
    bad "hf token file" "$TOKFILE missing. Run: huggingface-cli login"
else
    say "hf token file" "present"
fi
python - <<PY
from huggingface_hub import model_info, dataset_info
import sys
# model_info first, never create_repo(exist_ok=True): that still needs CREATE
# rights on the namespace, so a token correctly scoped to write one existing
# repo fails on it.
for fn, rid, kind in ((model_info, "$REPO_MODEL", "model"),
                      (dataset_info, "$REPO_SHARDS", "dataset")):
    try:
        i = fn(rid)
        print("  %-34s ok (private=%s)" % (kind + " repo readable", i.private))
    except Exception as e:
        print("  %-34s FAIL %s" % (kind + " repo readable", type(e).__name__)); sys.exit(1)
PY
[ $? -ne 0 ] && FAIL=1

# ------------------------------------------------------------ 3. the shards
mkdir -p "$SHARDS"
N=$(ls "$SHARDS"/*.bin 2>/dev/null | wc -l)
if [ "$N" -eq 0 ]; then
    say "shards" "none yet -- download with:"
    echo "      huggingface-cli download $REPO_SHARDS --repo-type dataset --local-dir $SHARDS"
    FAIL=1
else
    LAST=$(ls "$SHARDS"/*.bin | sort | tail -1)
    say "shards" "$N files, last = $(basename "$LAST")"
    # THE OVERLAY MUST SORT LAST. train.py reads a sorted glob in curriculum
    # order; an overlay that sorts into the middle is read at full LR and the
    # whole point is lost.
    case "$(basename "$LAST")" in
        shard_0121.bin) say "overlay position" "sorts last (correct)" ;;
        *) bad "overlay position" "last shard is $(basename "$LAST"), expected shard_0121.bin" ;;
    esac
    # CONTIGUITY, NOT JUST COUNT AND LAST. An interrupted transfer left 120 of
    # 122 with shard_0116 and shard_0119 missing -- both in the anneal region
    # 108-120, which is exactly what the decay phase reads. The last shard was
    # still shard_0121.bin, so a check on count-and-last passes while the
    # curriculum is quietly thinned. numpy memmaps a short set without
    # complaint and nothing downstream reports it.
    MISS=$(python - "$SHARDS" <<'PY'
import os, sys, glob, re
d = sys.argv[1]
have = {int(re.search(r"(\d+)", os.path.basename(f)).group(1))
        for f in glob.glob(os.path.join(d, "shard_*.bin"))}
gaps = [i for i in range(0, max(have) + 1) if i not in have] if have else []
print(",".join("shard_%04d.bin" % i for i in gaps[:8]))
PY
)
    if [ -n "$MISS" ]; then
        bad "shard contiguity" "MISSING: $MISS"
    else
        say "shard contiguity" "no gaps in 0000..$(basename "$LAST" .bin | tr -dc 0-9)"
    fi
    # A truncated shard reads as a short array with no error, so size matters
    # as much as presence. Every full shard is 200,000,000 bytes; only the
    # overlay and the final shard are legitimately smaller.
    SHORT=$(find "$SHARDS" -name "shard_*.bin" -size -190000000c             ! -name shard_0121.bin | sort | head -4 | tr '
' ' ')
    [ -n "$SHORT" ] && say "shard sizes" "unexpectedly small: $SHORT"                     || say "shard sizes" "none truncated"
fi

# ------------------------------------------------------ 4. tokenizer match
# v1 and v2 both report vocab 32,768 but v2 reserves two more specials, so
# every learned token shifts by 2. Feeding the wrong pair together produces
# fluent, silently wrong text with no error anywhere.
if [ ! -s "$TOKJSON" ]; then
    bad "tokenizer beside shards" "$TOKJSON missing"
else
    python - <<PY
import json, sys
d = json.load(open("$TOKJSON"))
sp = [t for t in d["added_tokens"]] if "added_tokens" in d else []
n = len(sp)
print("  %-34s %d specials %s" % ("tokenizer", n, "ok (v2)" if n == 38 else "FAIL expected 38 (v2); 36 means v1"))
sys.exit(0 if n == 38 else 1)
PY
    [ $? -ne 0 ] && FAIL=1
fi

# ------------------------------------------------------- 5. the checkpoint
CK=$WORK/predecay.pt
if [ ! -s "$CK" ]; then
    say "predecay.pt" "not present -- download with:"
    echo "      huggingface-cli download $REPO_MODEL predecay.pt --local-dir $WORK"
    FAIL=1
else
    python - <<PY
import torch, sys
ck = torch.load("$CK", map_location="cpu", weights_only=False)
rt = ck.get("runtime") or {}
print("  %-34s step %s, data_progress %.1f%%"
      % ("predecay.pt", "{:,}".format(ck.get("step", 0)),
         100 * float(rt.get("data_progress", 0.0))))
# data_progress near 0.90 is exactly why --reset-data-position is mandatory:
# it is a FRACTION, so resuming without the flag walks 0.90 -> 1.00 across the
# whole new run and trains many epochs on the last tenth of the corpus -- six
# hours of anneal, when Round 1's 1h45 of it already cost 8 points downstream.
if float(rt.get("data_progress", 0.0)) > 0.5:
    print("  %-34s REQUIRED (data_progress > 50%%)" % "--reset-data-position")
PY
fi

# ------------------------------------------------- 6. the BPB eval slices
# train.py guards SliceVal with `os.path.isdir(a.eval_dir)`, so a missing
# directory means per-slice bits-per-byte is SILENTLY not reported -- and the
# per-slice trace is what made Round 1's anneal transition legible at all.
# Default is data/eval2, which will not exist here, so it must be passed.
EVALD=$WORK/eval
N_PPL=$(ls "$EVALD"/ppl_*.json 2>/dev/null | wc -l)
if [ "$N_PPL" -lt 1 ]; then
    say "BPB eval slices" "none in $EVALD -- download with:"
    echo "      huggingface-cli download legalslm/legal-slm-eval --repo-type dataset --local-dir $EVALD"
    echo "      (not fatal: the run proceeds, but reports NO per-slice BPB)"
else
    say "BPB eval slices" "$N_PPL ppl_*.json in $EVALD"
fi

# --------------------------------------- 7. nothing of Round 1 gets clobbered
# push() uses the BASENAME as the name in the Hub repo, so an empty or wrong
# --ckpt-prefix would push predecay.pt / final.pt / model_bf16.pt straight over
# Round 1's. predecay.pt is both this run's resume source and its fallback.
say "ckpt prefix" "r2_ -> r2_predecay.pt, r2_final.pt (Round 1 untouched)"

# EVERY artifact this run writes must carry the prefix, and that is checked
# against the repo rather than assumed. ensure_repo() used to write a bare
# RUN_STARTED.txt on every run -- the one Round 1 file this run would have
# clobbered, since all seven checkpoint paths already carry --ckpt-prefix.
python - <<'PY'
from huggingface_hub import HfApi
WRITES = ["r2_predecay.pt", "r2_final.pt", "r2_latest.pt",
          "r2_model_bf16.pt", "r2_run.json", "r2_RUN_STARTED.txt"]
R1 = ["predecay.pt", "final.pt", "latest.pt", "model_bf16.pt", "train.log",
      "eval_report.json", "benchmark.json", "results.json", "RESULTS.md",
      "RUN_STARTED.txt", "sft_a4v4.pt", "sft_fmt_v1.pt"]
try:
    have = set(HfApi().list_repo_files("legalslm/legal-slm-336m"))
except Exception as e:
    print("  %-34s could not check (%s)" % ("round 1 safety", type(e).__name__))
    raise SystemExit(0)
clash = [w for w in WRITES if w in R1]
exists = [w for w in WRITES if w in have]
present = [r for r in R1 if r in have]
print("  %-34s %d round-1 artifacts present, 0 in this run's write set"
      % ("round 1 safety", len(present)))
if clash:
    print("  %-34s FAIL  would overwrite: %s" % ("round 1 safety", clash))
    raise SystemExit(1)
if exists:
    print("  %-34s NOTE  a previous r2 run left: %s" % ("round 1 safety", exists))
print("  %-34s train.log must be uploaded as r2_train.log" % "reminder")
PY
[ $? -ne 0 ] && FAIL=1

echo
if [ "$FAIL" -ne 0 ]; then
    echo "  NOT READY -- fix the FAIL lines above before starting."
    exit 1
fi
if [ "$DATA_ONLY" -eq 1 ]; then
    echo "  data checks passed -- GPU not verified. Re-run without --data-only"
    echo "  when the slot opens, then use --go for the command."
    exit 0
fi
echo "  all checks passed"

if [ "${1:-}" = "--go" ]; then
    # Printed as ONE line on purpose. A backslash-continued block inside an
    # unquoted heredoc has its continuations eaten before it reaches the
    # terminal, so the pretty version arrives mangled and half-joined. One
    # line copies and pastes correctly every time.
    echo
    echo "  Run inside tmux. NEVER 'tmux kill-server' on this box -- it is shared."
    echo
    echo "    tmux new -s slot2"
    echo
    printf '    python train.py --resume %s --reset-data-position --shards %s --tokenizer %s --end-by 2026-09-13T15:45 --decay-frac 0.18 --ckpt-minutes 15 --snap-decay --eval-dir %s --compile --out %s --ckpt-prefix r2_ --hf-repo %s
'         "$CK" "$SHARDS" "$TOKJSON" "$WORK/eval" "$WORK/ckpt" "$REPO_MODEL"
    echo
    echo "  --ckpt-minutes 15 --snap-decay: r2_latest.pt and r2_model_bf16.pt"
    echo "  are overwritten in place, so without this the end of the run offers"
    echo "  three checkpoints -- before the decay, one arbitrary sample, after."
    echo "  --snap-decay keeps a numbered weights-only copy at each checkpoint"
    echo "  ONCE THE DECAY HAS BEGUN, giving a series to select from:"
    echo
    echo "    r2_predecay.pt  r2_bf16_stepNNNNNN.pt x3-4  r2_final.pt"
    echo
    echo "  Round 1 shipped final.pt when predecay.pt was 8 points better on"
    echo "  outcome prediction and worse on BPB; nothing existed in between to"
    echo "  look at. Snapshots are local and never pushed -- score them at 15:30"
    echo "  and upload only the winner."
    echo
    echo "  --compile was worth 69% throughput and 30 GB in Round 1; a short"
    echo "  test understates it because compilation sits inside the average."
    echo "  --ckpt-prefix r2_ keeps Round 1's predecay.pt/final.pt untouched:"
    echo "  push() uses the basename as the filename in the Hub repo."
fi
