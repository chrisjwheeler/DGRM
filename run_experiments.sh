#!/usr/bin/env bash
set -eu

# run_experiments.sh
# Usage:
#   ./run_experiments.sh <datasets_dir> <results_dir> "<sigmas>" "<sizes>" [smoke]
# Examples:
#   ./run_experiments.sh ./datasets_cifar_subsets ./results "0" "16" smoke
#   ./run_experiments.sh ./datasets_cifar_subsets ./results "0 2 0.5 4" "16 64 256 4096 32768"

DATASETS_DIR="$1"
RESULTS_DIR="$2"
SIGMAS="$3"   # quoted e.g. "0 2 0.5 4"
SIZES="$4"    # quoted e.g. "16 64 256 4096 32768"
SMOKE="${5:-}"  # if "smoke" provided we use very short runs

# --------- Hyperparams (tweakable) ----------
CBASE=64
BATCH=16
WORKERS=4
ARCH="ddpmpp"
SEED=7

# Duration is in MIMG (millions of images)
#  - 0.001 MIMG = 1 kimg = 1,000 images seen (good for smoke)
#  - 0.01  MIMG = 10 kimg = 10,000 images seen (short, visible)
if [ "$SMOKE" = "smoke" ]; then
  DURATION_MIMG=0.001    # 1 kimg (smoke)
  TICK=1                 # print every 1 kimg
  SNAP=1                 # snapshot every tick
  echo "SMOKE mode: duration=0.001 MIMG (1 kimg), tick=1, snap=1"
else
  DURATION_MIMG=0.01     # 10 kimg (adjust as desired)
  TICK=1                 # print every 1 kimg (keeps logs frequent)
  SNAP=1                 # save snapshot every tick (ok for small runs)
  echo "FULL mode: duration=0.01 MIMG (10 kimg), tick=1, snap=1"
fi
# ---------------------------------------------

mkdir -p "$RESULTS_DIR"

for sigma in $SIGMAS; do
  for N in $SIZES; do
    DATA_PATH="${DATASETS_DIR}/train_N_${N}"
    if [ ! -d "$DATA_PATH" ]; then
      echo "Dataset path $DATA_PATH not found; skipping"
      continue
    fi

    RUNNAME="cbase${CBASE}_N${N}_sigma${sigma}"
    OUTDIR="${RESULTS_DIR}/${RUNNAME}"
    mkdir -p "$OUTDIR"
    echo "Running: sigma=${sigma} N=${N} -> ${OUTDIR}"

    python train.py \
      --data "$DATA_PATH" \
      --outdir "$OUTDIR" \
      --cbase "$CBASE" \
      --duration "$DURATION_MIMG" \
      --tick "$TICK" \
      --snap "$SNAP" \
      --batch "$BATCH" \
      --workers "$WORKERS" \
      --arch "$ARCH" \
      --sigma "$sigma" \
      --seed "$SEED"

    # Expect stats.jsonl and network-snapshot-*.pkl inside $OUTDIR after run
  done
done

# Evaluate and plot results
HELDOUT_DIR="${DATASETS_DIR}/heldout_100"
if [ -d "$HELDOUT_DIR" ]; then
  echo "Evaluating results and generating plots..."
  python evaluate_and_plot.py \
    --results_dir "$RESULTS_DIR" \
    --heldout_dir "$HELDOUT_DIR" \
    --out "${RESULTS_DIR}/test_smoke.png" \
    --csv_out "${RESULTS_DIR}/test_smoke.csv"
else
  echo "Warning: Heldout directory $HELDOUT_DIR not found, skipping evaluation"
fi
