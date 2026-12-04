#!/usr/bin/env bash
set -euo pipefail

# Submit the frozen per-batch copy. No installation, requeue or retry here.
if [[ $# -ne 3 || -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    echo "Usage: frozen-launcher BATCH MANIFEST_SHA256 RTMW_PYTHON (Slurm array only)" >&2
    exit 2
fi
rtmw_batch="$1"
rtmw_digest="$2"
rtmw_python="$3"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
# Do not let an interactive shell's local module paths alter the frozen pipeline.
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP PYTHONUSERBASE
exec "$rtmw_python" -I -B "$rtmw_batch/runtime/prepare_rtmw_chunks.py" run \
    --batch "$rtmw_batch" --manifest-sha256 "$rtmw_digest" --chunk "$SLURM_ARRAY_TASK_ID"
