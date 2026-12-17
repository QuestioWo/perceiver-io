#!/usr/bin/env bash
# Train + evaluate the Perceiver U-Net, then the conv-only ablation, one after the other.
# Resumable: re-running continues each training run from its last checkpoint; finished runs are skipped.
#
#   scripts/amos/run_queue.sh                         # foreground
#   systemd-run --user --unit=perceiver-amos -p MemoryHigh=30G -p MemoryMax=36G -p TimeoutStopSec=300 \
#       --working-directory="$PWD" scripts/amos/run_queue.sh      # detached; stop: systemctl --user stop perceiver-amos
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
DATA=${DATA:-/mnt/c/datasets/amos22_prep_1.5mm}
RAW=${RAW:-/mnt/d/datasets/amos22}
RUNS=${RUNS:-/mnt/d/ml_runs/perceiver-amos}
ITERS=${ITERS:-100000}
EXTRA=${EXTRA:-}

run() {
    local name=$1; shift
    local dir="$RUNS/$name"
    echo "=== $(date -Is) train $name"
    # shellcheck disable=SC2086
    $PY -W ignore -m perceiver.scripts.segmentation.train_perceiver_unet \
        --data-dir "$DATA" --run-dir "$dir" --iterations "$ITERS" $EXTRA "$@"
    if [ ! -f "$dir/eval_val/summary.json" ]; then
        echo "=== $(date -Is) evaluate $name"
        $PY -W ignore -m perceiver.scripts.segmentation.evaluate_perceiver_unet \
            --run-dir "$dir" --data-dir "$DATA" --raw-dir "$RAW" --hd95
    fi
}

mkdir -p "$RUNS"
run "perceiver_unet_${ITERS}"
run "conv_unet_${ITERS}" --no-perceiver
echo "=== $(date -Is) queue finished"
