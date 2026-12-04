"""Audit the six completed AUTSL trainings whose TEST failed before prediction.

This is CPU/read-only inspection, not a runner. It never trains, evaluates,
submits jobs, removes directories or edits the original frozen bundle. A new
report binds the exact original runtime/configs, completed training checkpoints,
validation-only checkpoint choice and proposed fresh evaluation directories.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess

import yaml


ROOT = Path(__file__).resolve().parents[1]
BATCH = "analysis/gru_stage2_20261203"
MANIFEST_SHA256 = "c2c55fc6ffe5958af5604ede520a49a511e7ef148edec788ccba967d8d54b0ec"
JOBS = {f"top{k}_seed{seed}": f"15971148_{task}"
        for task, (k, seed) in enumerate((k, seed) for k in (10, 24) for seed in range(4200, 4203))}
PROTOCOL = {"version": 1, "encoder": "gru", "joint_pruning": False,
            "gate_type": None, "hc_beta": None, "joint_pruning_location": None,
            "stgcn_input_bn_layout": None}
CHECKPOINT_NAME = re.compile(r"epoch=(\d+)-step=(\d+)-val_loss=[\d.]+-val_acc=([\d.]+)\.ckpt")


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def checked(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Frozen file changed: {path}")


def failed_states(job_ids):
    """Live state overrides accounting, including a running/requeued attempt."""
    argument = ",".join(job_ids)
    result = subprocess.run(
        ["sacct", "-n", "-X", "-P", "-j", argument, "--format=JobID,State,ExitCode"],
        capture_output=True, text=True, check=True)
    states = {}
    for row in result.stdout.splitlines():
        fields = row.split("|")
        if len(fields) >= 3 and fields[0] in job_ids:
            state = {"state": fields[1].split()[0], "exit_code": fields[2]}
            if fields[0] in states and states[fields[0]] != state:
                raise ValueError("Conflicting accounting records")
            states[fields[0]] = state
    live = subprocess.run(["squeue", "-h", "-j", argument, "-o", "%i|%T"],
                          capture_output=True, text=True, check=True)
    for row in live.stdout.splitlines():
        fields = row.split("|")
        if len(fields) == 2 and fields[0] in job_ids:
            states[fields[0]] = {"state": fields[1], "exit_code": None}
    return states


def checkpoint_metadata(path, expected_step=None):
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    step = checkpoint.get("global_step")
    if (type(step) is not int or not 0 < step <= 40000
            or (expected_step is not None and step != expected_step)):
        raise ValueError(f"Unexpected checkpoint training step: {path}")
    if (checkpoint.get("landmark_selection_protocol") != PROTOCOL
            or not checkpoint.get("state_dict")
            or any(key.startswith("joint_pruning.") for key in checkpoint["state_dict"])):
        raise ValueError(f"Checkpoint is not an ungated GRU: {path}")
    return {"path": str(path), "sha256": sha256(path), "global_step": step,
            "selection_protocol": checkpoint["landmark_selection_protocol"]}


def audit(root=ROOT, expected_manifest=MANIFEST_SHA256, states=None):
    root = Path(root).resolve()
    batch = root / BATCH
    checked(batch / "manifest.json", expected_manifest)
    manifest = json.loads((batch / "manifest.json").read_text())
    if manifest.get("schema_version") != 1 or manifest.get("batch") != str(batch):
        raise ValueError("Wrong original batch identity")
    required_runtime = {f"runtime/src/{name}" for name in
                        ("train.py", "models/lightning_asl.py", "models/skeleton_encoders.py",
                         "models/joint_pruning.py", "data/asl_dataset.py")}
    if not required_runtime.issubset(manifest["runtime_sha256"]):
        raise ValueError("Missing required frozen runtime")
    for relative, digest in manifest["runtime_sha256"].items():
        path = (batch / relative).resolve()
        if not path.is_relative_to(batch):
            raise ValueError("Frozen runtime escapes original batch")
        checked(path, digest)
    for relative, digest in manifest["input_sha256"].items():
        checked(root / relative, digest)
    if states is None:
        states = failed_states(list(JOBS.values()))
    output_root = Path(manifest["output_root"]).resolve()
    fresh_root = output_root.parent / "gru_stage2_autsl_test_recovery_20261203"
    if fresh_root.exists():
        raise FileExistsError(f"Recovery output already exists: {fresh_root}")
    entries = []
    for name, job_id in JOBS.items():
        if states.get(job_id) != {"state": "FAILED", "exit_code": "1:0"}:
            raise ValueError(f"Original job is not the terminal failed attempt: {job_id}")
        matches = [run for run in manifest["runs"]
                   if run["corpus"] == "autsl" and run["name"] == name]
        if len(matches) != 1 or matches[0]["mode"] != "train_test":
            raise ValueError("Original training identity is missing or duplicated")
        run = matches[0]
        config_path = root / run["config"]
        checked(config_path, run["config_sha256"])
        config = yaml.safe_load(config_path.read_text())
        k, seed = map(int, name.removeprefix("top").split("_seed"))
        agreed = {"skeleton_encoder": "gru", "num_frames": 16, "max_steps": 40000,
                  "num_pose_points": k, "seed": seed, "num_coords": 2,
                  "joint_pruning": False, "use_gating": False, "normalization_scope": "global"}
        if any(config.get(key) != value for key, value in agreed.items()) or "test_checkpoint" in config:
            raise ValueError("Original config is not the affected agreed training protocol")
        save = output_root / "autsl" / name
        if (Path(run["save"]).resolve() != save or Path(config["save"]).resolve() != save
                or not save.is_dir()):
            raise ValueError("Original output is outside its frozen run identity")
        subset_path = root / config["joint_indices_file"]
        subset = json.loads(subset_path.read_text())
        if (config["joint_indices_file"] != run["joint_indices_file"]
                or subset != run["indices"] or len(subset) != k or len(set(subset)) != k
                or any(type(i) is not int or not 0 <= i < 543 for i in subset)):
            raise ValueError("Original subset differs from the frozen manifest")
        predictions = save / "predictions"
        if predictions.exists() and (not predictions.is_dir() or any(predictions.iterdir())):
            raise FileExistsError("Original run already has prediction artifacts; do not retry")
        log = batch / "logs" / f"gru2_autsl_{job_id}.out"
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 65536))
            tail = stream.read()
        if (b"max_steps=40000" not in tail or b"KeyError: 'test_checkpoint'" not in tail
                or b"status=1 end=" not in tail):
            raise ValueError("Log does not confirm completed TRAIN and the known pre-prediction TEST failure")
        checkpoints = save / "checkpoints"
        # Preserve the original TEST function's strict-greater comparison and
        # directory-order handling of ties, then bind the choice explicitly.
        candidates = []
        for path in checkpoints.iterdir():
            match = CHECKPOINT_NAME.fullmatch(path.name)
            if match:
                candidates.append((path, int(match[1]), int(match[2]), float(match[3])))
        if not candidates:
            raise ValueError("No retained validation checkpoints")
        selected = max(candidates, key=lambda item: item[3])
        path, epoch, step, accuracy = selected
        logs = list(save.glob("logs/lightning_logs/version_*/metrics.csv"))
        if len(logs) != 1:
            raise ValueError("Ambiguous or missing training/validation CSV")
        with logs[0].open(newline="") as stream:
            history = [row for row in csv.DictReader(stream) if row.get("val_acc_epoch")]
        selected_rows = [row for row in history
                         if int(row["step"]) == step - 1 and int(row["epoch"]) == epoch]
        if (len(selected_rows) != 1
                or round(float(selected_rows[0]["val_acc_epoch"]), 6) != accuracy
                or round(max(float(row["val_acc_epoch"]) for row in history), 6) != accuracy):
            raise ValueError("Checkpoint filename disagrees with recorded validation selection")
        entries.append({
            "name": name, "original_job_id": job_id, "original_slurm": states[job_id],
            "original_config": str(config_path), "original_config_sha256": sha256(config_path),
            "original_save": str(save), "subset_sha256": sha256(subset_path),
            "failure_log": str(log), "failure_log_sha256": sha256(log),
            "validation_csv": str(logs[0]), "validation_csv_sha256": sha256(logs[0]),
            "completed_training": checkpoint_metadata(checkpoints / "last.ckpt", 40000),
            "selected_checkpoint": checkpoint_metadata(path, step),
            "retained_validation_checkpoints_in_directory_order": [
                {"name": item[0].name, "sha256": sha256(item[0]), "filename_val_acc": item[3]}
                for item in candidates],
            "selection_rule": "Highest retained filename val_acc; equal scores retain original directory order",
            "selected_validation_accuracy": float(selected_rows[0]["val_acc_epoch"]),
            "original_predictions_directory": "empty" if predictions.exists() else "absent",
            "proposed_test_only_overrides": {"test_checkpoint": str(path),
                                            "save": str(fresh_root / name)},
        })
    return {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
            "auditor_sha256": sha256(__file__), "original_batch": str(batch),
            "original_manifest_sha256": expected_manifest, "test_evaluated": False,
            "scope": "Recovery readiness only; no trained weights or predictions modified",
            "runtime_to_use": str(batch / "runtime/src/train.py"),
            "recovery_instructions": [
                "Independently review this audit and prepare a frozen TEST-only runner/config bundle.",
                "Reverify all bound inputs/checkpoints and terminal jobs immediately before evaluation.",
                "Use the original frozen runtime; modify only save and explicit test_checkpoint.",
                "Exclusively create each fresh evaluation save directory and its empty checkpoints directory.",
                "Call TEST only. Never call TRAIN, remove original predictions, or overwrite existing output.",
                "Record the new job IDs and exact commands, and keep recovered artifacts linked to original training.",
            ], "runs": entries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Audit output must be new")
    path = args.out.resolve()
    if path.parent != ROOT / "analysis":
        parser.error("Write the new report directly under project analysis/, never inside a frozen bundle")
    report = audit()
    with path.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"report": str(path), "recovery_ready_runs": len(report["runs"]),
                      "test_evaluated": False, "original_artifacts_modified": False}))


if __name__ == "__main__":
    main()
