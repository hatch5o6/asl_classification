#!/bin/bash
# Resources and dependencies are specified explicitly at submission.
# ASL_PYTHON must name the project environment's Python. sbatch exports the
# submitting environment by default; with --export, use --export=ALL,ASL_PYTHON=...
set -euo pipefail

PILOT_BUNDLE=${1:?"Frozen pilot bundle is required"}
PILOT_COMMAND=${2:?"preflight, smoke, or train is required"}
PILOT_PYTHON=${ASL_PYTHON:?"Set ASL_PYTHON to the project environment's Python"}
shift 2

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export MKL_THREADING_LAYER=GNU
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8

cd "$PILOT_BUNDLE/runtime"
exec "$PILOT_PYTHON" -B scripts/run_gru_pilot.py \
    "$PILOT_COMMAND" --bundle "$PILOT_BUNDLE" "$@"
