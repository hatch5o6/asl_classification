#!/bin/bash
# Explicit resources/dependencies are set at submission; submit only a frozen copy.
set -euo pipefail
GRAPH_BUNDLE=${1:?"Frozen graph bundle is required"}
GRAPH_CORPUS=${2:?"Corpus is required"}
GRAPH_CONDITION=${3:?"baseline or selector is required"}
GRAPH_PYTHON=${ASL_PYTHON:?"Set ASL_PYTHON to the project environment"}
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MKL_THREADING_LAYER=GNU
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
exec "$GRAPH_PYTHON" -I -B "$GRAPH_BUNDLE/runtime/scripts/run_graph_stage1.py" \
    run --bundle "$GRAPH_BUNDLE" --corpus "$GRAPH_CORPUS" --condition "$GRAPH_CONDITION"
