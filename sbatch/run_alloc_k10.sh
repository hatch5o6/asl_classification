#!/bin/bash
# One array task = one config from a frozen allocation batch prepared by
# scripts/prepare_allocation_batch.py: verify, TRAIN, then TEST on the best
# validation checkpoint, using the batch's frozen runtime.
# Submit from the project root with ASL_PYTHON naming the environment's Python:
#   sbatch --array=0-N [resources] sbatch/run_alloc_k10.sh BATCH_DIR CONFIG_LIST
set -uo pipefail

BATCH=${1:?"Frozen batch directory is required"}
LIST=${2:?"Config list is required"}
PY=${ASL_PYTHON:?"Set ASL_PYTHON to the project environment's Python"}
cd "${SLURM_SUBMIT_DIR:?"Submit with sbatch from the project root"}"

LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$LIST")
CONFIG=$(printf '%s' "$LINE" | cut -f1)
NAME=$(printf '%s' "$LINE" | cut -f2)
[ -n "$CONFIG" ] || { echo "No config for task $SLURM_ARRAY_TASK_ID"; exit 1; }
scontrol update jobid="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" jobname="$NAME" 2>/dev/null || true
echo "task=$SLURM_ARRAY_TASK_ID config=$CONFIG node=${SLURMD_NODENAME:-unknown} start=$(date -u +%FT%TZ)"

export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MKL_THREADING_LAYER=GNU
export CUBLAS_WORKSPACE_CONFIG=:4096:8

"$PY" -B "$BATCH/runtime/prepare_allocation_batch.py" verify --batch "$BATCH" --config "$CONFIG" || exit 1
nvidia-smi -L || exit 1

srun "$PY" -B "$BATCH/runtime/src/train.py" -c "$CONFIG" -m TRAIN
STATUS=$?
if [ "$STATUS" -eq 0 ]; then
    "$PY" -B "$BATCH/runtime/src/train.py" -c "$CONFIG" -m TEST
    STATUS=$?
fi
echo "task=$SLURM_ARRAY_TASK_ID status=$STATUS end=$(date -u +%FT%TZ)"
exit "$STATUS"
