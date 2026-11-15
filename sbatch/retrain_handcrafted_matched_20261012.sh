#!/bin/bash
#SBATCH --job-name=hcMatched
#SBATCH --partition=cs
#SBATCH --qos=cs
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --gpus=a100:1
#SBATCH --exclude=dw-2-4,cs-1-2
#SBATCH --output=/home/ccoulson/asl_classification/logs/handcrafted_matched_20261012/%x_%A_%a.out

# One fresh hand-crafted training and validation-selected test pass per task.
# All outputs are isolated from the original frontier and manual-reference runs.
# Usage: sbatch --array=0-39%8 sbatch/retrain_handcrafted_matched_20261012.sh \
#          configs/handcrafted_matched_20261012/train_test_configs.txt
set -euo pipefail

cd /home/ccoulson/asl_classification
CONFIG_LIST=${1:?Config list required}
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$CONFIG_LIST")
IFS=$'\t' read -r CONFIG JOBNAME <<< "$LINE"
test -n "$CONFIG"
test -f "$CONFIG"

export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

source /vapps/rhel9/x86_64/miniconda3/latest/etc/profile.d/conda.sh
conda activate /home/ccoulson/.conda/envs/asl

python - "$CONFIG" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import torch
import yaml

manifest = json.loads(Path("configs/handcrafted_matched_20261012/manifest.json").read_text())
entry = manifest["runs"][int(os.environ["SLURM_ARRAY_TASK_ID"])]
config_path = Path(os.sys.argv[1])
assert str(config_path) == entry["config"], "Array index/config mismatch"
raw = config_path.read_text()
assert hashlib.sha256(raw.encode()).hexdigest() == entry["config_sha256"], "Submitted config changed"
config = yaml.safe_load(raw)
output = Path(config["save"])
assert str(output) == entry["save"], "Output directory changed"
assert not output.exists(), f"Refusing fresh TRAIN on existing output: {output}"
assert config["n_gpus"] == 1
assert not config["joint_pruning"]
assert config["use_tslformer_joints"] and config["num_pose_points"] == 50
assert config.get("joint_indices_file") is None
assert torch.cuda.is_available(), "Allocated GPU is unavailable"
assert torch.cuda.device_count() == 1, "Expected exactly one allocated GPU"
print({"config": str(config_path), "save": str(output), "seed": config["seed"],
       "max_steps": config["max_steps"], "bert_dropout": config["bert_dropout"],
       "label_smoothing": config.get("label_smoothing", 0.0),
       "effective_batch_size": config["effective_batch_size"],
       "gpu": torch.cuda.get_device_name(0)}, flush=True)
PY

echo "Training $JOBNAME"
srun --ntasks=1 python src/train.py -c "$CONFIG" -m TRAIN
echo "Testing the validation-selected checkpoint for $JOBNAME"
srun --ntasks=1 python src/train.py -c "$CONFIG" -m TEST
echo "Training and test evaluation completed for $JOBNAME"
