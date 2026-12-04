#!/bin/bash
# One array task = one line of a frozen batch's config list (config, job name, mode),
# prepared by scripts/prepare_frozen_batch.py. Verifies, then runs with the frozen
# runtime: train_test = TRAIN then TEST on the best-validation checkpoint;
# test = TEST only on an existing training directory; train = TRAIN/validation only.
# Submit from the project root with ASL_PYTHON naming the environment's Python:
#   sbatch --array=0-N [resources] sbatch/run_frozen_batch.sh BATCH_DIR CONFIG_LIST
set -uo pipefail

BATCH=${1:?"Frozen batch directory is required"}
LIST=${2:?"Config list is required"}
PY=${ASL_PYTHON:?"Set ASL_PYTHON to the project environment's Python"}
cd "${SLURM_SUBMIT_DIR:?"Submit with sbatch from the project root"}"

LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$LIST")
CONFIG=$(printf '%s' "$LINE" | cut -f1)
NAME=$(printf '%s' "$LINE" | cut -f2)
MODE=$(printf '%s' "$LINE" | cut -f3)
[ -n "$CONFIG" ] || { echo "No config for task $SLURM_ARRAY_TASK_ID"; exit 1; }
scontrol update jobid="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" jobname="$NAME" 2>/dev/null || true
echo "task=$SLURM_ARRAY_TASK_ID config=$CONFIG mode=$MODE node=${SLURMD_NODENAME:-unknown} start=$(date -u +%FT%TZ)"

export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MKL_THREADING_LAYER=GNU
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# Never dispatch from a list's mode unless the frozen manifest agrees. Older
# frozen verifiers without this guard fail closed; do not edit old bundles.
"$PY" -B "$BATCH/runtime/prepare_frozen_batch.py" verify --batch "$BATCH" --config "$CONFIG" --expected-mode "$MODE" || exit 1
nvidia-smi -L || exit 1

case "$MODE" in
    train)
        srun "$PY" -B "$BATCH/runtime/src/train.py" -c "$CONFIG" -m TRAIN
        STATUS=$? ;;
    train_test)
        srun "$PY" -B "$BATCH/runtime/src/train.py" -c "$CONFIG" -m TRAIN
        STATUS=$?
        if [ "$STATUS" -eq 0 ]; then
            "$PY" -B "$BATCH/runtime/src/train.py" -c "$CONFIG" -m TEST
            STATUS=$?
        fi ;;
    test)
        srun "$PY" -B "$BATCH/runtime/src/train.py" -c "$CONFIG" -m TEST
        STATUS=$? ;;
    *)
        echo "Unknown mode: $MODE"; exit 1 ;;
esac
echo "task=$SLURM_ARRAY_TASK_ID status=$STATUS end=$(date -u +%FT%TZ)"
exit "$STATUS"
