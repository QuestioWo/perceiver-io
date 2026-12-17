#!/usr/bin/env bash
# Train (or resume) the nnU-Net reference model for the AMOS queue; nnU-Net validates fold 0 (the official AMOS
# validation split) at the end and writes predictions to .../fold_0/validation.
#   scripts/amos/nnunet_train.sh RUN_DIR [CONFIGURATION] [PLANS]
# SIGTERM is passed on to nnU-Net (nnUNetTrainer_AMOSQueue checkpoints and exits with code 3).
set -uo pipefail
RUN_DIR=$1
CONFIG=${2:-3d_fullres}
PLANS=${3:-nnUNetResEncUNetMPlans}
REPO="$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)"
NN=/home/jimcarty/code/nnunet-amos
source "$NN/env.sh"
export nnUNet_results="$RUN_DIR/nnUNet_results"
mkdir -p "$nnUNet_results"
ln -sf "$REPO/scripts/amos/nnunet/nnUNetTrainer_AMOSQueue.py" \
    "$NN/.venv/lib/python3.12/site-packages/nnunetv2/training/nnUNetTrainer/variants/nnUNetTrainer_AMOSQueue.py"
"$NN/.venv/bin/python" "$REPO/scripts/amos/nnunet_setup.py" split --amos /mnt/d/datasets/amos22 \
    --nnunet-preprocessed "$nnUNet_preprocessed" || exit 1

"$NN/.venv/bin/nnUNetv2_train" 722 "$CONFIG" 0 -p "$PLANS" -tr nnUNetTrainer_AMOSQueue --c &
pid=$!
trap 'kill -TERM $pid 2>/dev/null' TERM INT
wait $pid; rc=$?
while kill -0 $pid 2>/dev/null; do wait $pid; rc=$?; done  # the trap interrupted wait: wait for the checkpoint

# progress record for the queue (it = epoch)
log=$(ls -t "$nnUNet_results"/Dataset722_AMOS22/*/fold_0/training_log_*.txt 2>/dev/null | head -1)
epoch=$([ -n "$log" ] && grep -oE "Epoch [0-9]+" "$log" | tail -1 | awk '{print $2}')
[ -n "$epoch" ] && echo "{\"it\": $epoch, \"unit\": \"epoch\"}" >> "$RUN_DIR/metrics.jsonl"
exit $rc
