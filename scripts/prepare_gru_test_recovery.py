"""Freeze six AUTSL TEST-only recoveries without touching original outputs.

The original audited runtime is invoked with an explicit validation-selected
checkpoint. Only save/test_checkpoint change. Fresh saves and receipts prevent
reuse; this runner has no TRAIN, deletion, submission or automatic-retry path.
"""

import argparse
import csv
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml


ROOT = Path(__file__).resolve().parents[1]
AUDIT_HASH = "138e4e52dca51be6c4b8cd1e3fd51d6b375aa10409685f43c108c170e8b322a9"
SPEC = importlib.util.spec_from_file_location(
    "recovery_auditor", Path(__file__).with_name("audit_gru_test_recovery.py"))
AUDITOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDITOR)
sha256 = AUDITOR.sha256


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(value)


def now():
    return datetime.now(timezone.utc).isoformat()


def original_states(job_ids):
    """Accounting confirms failure; an unfiltered live query overrides it.

    Slurm can reject `squeue -j OLD_ARRAY_TASK` once the task leaves its live
    cache. Query our expanded live queue instead of treating that error as
    either proof of termination or a reason to restart completed training.
    """
    result = subprocess.run(["sacct", "-n", "-X", "-P", "-j", ",".join(job_ids),
                             "--format=JobID%40,State%30,ExitCode"],
                            capture_output=True, text=True, check=True)
    states = {}
    for row in result.stdout.splitlines():
        fields = row.split("|")
        if len(fields) >= 3 and fields[0] in job_ids:
            state = {"state": fields[1].split()[0], "exit_code": fields[2]}
            if fields[0] in states and states[fields[0]] != state:
                raise ValueError("Conflicting original-job accounting records")
            states[fields[0]] = state
    live = subprocess.run(["squeue", "-h", "--array", f"--user={os.getuid()}", "-o", "%i|%T"],
                          capture_output=True, text=True, check=True)
    for row in live.stdout.splitlines():
        fields = row.split("|")
        if len(fields) == 2 and fields[0] in job_ids:
            states[fields[0]] = {"state": fields[1], "exit_code": None}
    return states


def prepare(batch, report_path, report_hash=AUDIT_HASH, python=sys.executable,
            root=ROOT, states=None):
    root, batch, report_path, python = [Path(p).resolve() for p in (root, batch, report_path, python)]
    if batch.exists() or not batch.is_relative_to(root / "analysis"):
        raise FileExistsError("Use a new recovery batch under project analysis/")
    AUDITOR.checked(report_path, report_hash)
    report = json.loads(report_path.read_text())
    # Re-audit actual completed training and live scheduler state. No TEST here.
    states = original_states(list(AUDITOR.JOBS.values())) if states is None else states
    fresh = AUDITOR.audit(root, report["original_manifest_sha256"], states)
    if ({k: v for k, v in fresh.items() if k != "created_utc"}
            != {k: v for k, v in report.items() if k != "created_utc"}):
        raise ValueError("Original recovery evidence changed; investigate before preparing")
    original_batch = Path(report["original_batch"])
    original_manifest = json.loads((original_batch / "manifest.json").read_text())
    inputs = {str(report_path): report_hash,
              str(original_batch / "manifest.json"): report["original_manifest_sha256"],
              str(python): sha256(python)}
    inputs.update({str(original_batch / rel): digest
                   for rel, digest in original_manifest["runtime_sha256"].items()})
    inputs.update({str(root / rel): digest
                   for rel, digest in original_manifest["input_sha256"].items()})
    planned = []
    output_root = Path(report["runs"][0]["proposed_test_only_overrides"]["save"]).parent
    for entry in report["runs"]:
        config = yaml.safe_load(Path(entry["original_config"]).read_text())
        overrides = entry["proposed_test_only_overrides"]
        if (set(overrides) != {"save", "test_checkpoint"}
                or overrides["test_checkpoint"] != entry["selected_checkpoint"]["path"]
                or Path(overrides["save"]) != output_root / entry["name"]
                or Path(overrides["save"]).exists()
                or Path(overrides["save"]).is_relative_to(Path(entry["original_save"]))):
            raise ValueError("Recovery overrides are not the audited fresh TEST-only changes")
        recovered = dict(config, **overrides)
        config_path = batch / "configs" / f"{entry['name']}.yaml"
        run_inputs = {entry[key]: entry[f"{key}_sha256"] for key in
                      ("original_config", "failure_log", "validation_csv")}
        run_inputs[str(root / config["joint_indices_file"])] = entry["subset_sha256"]
        for key in ("completed_training", "selected_checkpoint"):
            run_inputs[entry[key]["path"]] = entry[key]["sha256"]
        for checkpoint in entry["retained_validation_checkpoints_in_directory_order"]:
            path = Path(entry["original_save"]) / "checkpoints" / checkpoint["name"]
            run_inputs[str(path)] = checkpoint["sha256"]
        planned.append((entry, recovered, config_path, run_inputs))
    # Every original read/audit above precedes new writes; never create outputs.
    runs = []
    for entry, config, path, run_inputs in planned:
        write_new(path, yaml.safe_dump(config, sort_keys=False))
        runs.append({"name": entry["name"], "mode": "TEST", "config": str(path),
                     "save": config["save"], "checkpoint": config["test_checkpoint"],
                     "original_job_id": entry["original_job_id"],
                     "original_config": entry["original_config"], "original_save": entry["original_save"],
                     "input_sha256": run_inputs,
                     "command": [str(python), "-B", report["runtime_to_use"],
                                 "-c", str(path), "-m", "TEST"]})
    for source in (Path(__file__), Path(AUDITOR.__file__)):
        target = batch / "runtime" / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    write_new(batch / "audit.json", report_path.read_text())
    manifest = {"schema_version": 1, "created_utc": now(), "batch": str(batch),
                "root": str(root), "python": str(python), "mode": "TEST_ONLY_RECOVERY",
                "purpose": "Recover six completed AUTSL trainings; do not retrain or overwrite originals",
                "original_batch": str(original_batch), "output_root": str(output_root),
                "original_runtime": report["runtime_to_use"], "input_sha256": inputs, "runs": runs,
                "frozen_sha256": {str(p.relative_to(batch)): sha256(p)
                                  for p in batch.rglob("*") if p.is_file()}}
    write_new(batch / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    return manifest


def verify(batch, expected_hash, task, states=None, check_output=True):
    batch = Path(batch).resolve()
    AUDITOR.checked(batch / "manifest.json", expected_hash)
    manifest = json.loads((batch / "manifest.json").read_text())
    if (manifest["batch"] != str(batch) or manifest["mode"] != "TEST_ONLY_RECOVERY"
            or type(task) is not int or not 0 <= task < len(manifest["runs"])):
        raise ValueError("Wrong recovery batch identity/mode/task")
    for rel, digest in manifest["frozen_sha256"].items():
        path = (batch / rel).resolve()
        if not path.is_relative_to(batch):
            raise ValueError("Frozen recovery path escapes its batch")
        AUDITOR.checked(path, digest)
    run = manifest["runs"][task]
    for path, digest in {**manifest["input_sha256"], **run["input_sha256"]}.items():
        AUDITOR.checked(path, digest)
    expected_command = [manifest["python"], "-B", manifest["original_runtime"],
                        "-c", run["config"], "-m", "TEST"]
    if run["mode"] != "TEST" or run["command"] != expected_command:
        raise ValueError("Recovery must invoke only the original TEST entry point")
    original = yaml.safe_load(Path(run["original_config"]).read_text())
    config = yaml.safe_load(Path(run["config"]).read_text())
    if config != dict(original, save=run["save"], test_checkpoint=run["checkpoint"]):
        raise ValueError("Recovery config differs beyond save/test_checkpoint")
    if (Path(run["save"]) != Path(manifest["output_root"]) / run["name"]
            or Path(run["save"]).is_relative_to(Path(run["original_save"]))):
        raise ValueError("Recovery output is not separate from original training")
    states = original_states([run["original_job_id"]]) if states is None else states
    if states.get(run["original_job_id"]) != {"state": "FAILED", "exit_code": "1:0"}:
        raise ValueError("Original training job is no longer the audited terminal attempt")
    original_predictions = Path(run["original_save"]) / "predictions"
    if original_predictions.exists() and (not original_predictions.is_dir()
                                         or any(original_predictions.iterdir())):
        raise FileExistsError("Original prediction artifacts changed; never overwrite or retry")
    if check_output and (Path(run["save"]).exists() or (batch / "state" / f"{task}.started.json").exists()):
        raise FileExistsError("Recovery output/task was already claimed; no automatic retry")
    return manifest, run


def output_evidence(run, root):
    config = yaml.safe_load(Path(run["config"]).read_text())
    predictions = Path(run["save"]) / "predictions"
    stem = Path(run["checkpoint"]).name
    csv_path, metrics_path = predictions / f"{stem}.predictions.csv", predictions / f"{stem}.metrics.json"
    if {p.name for p in predictions.iterdir()} != {csv_path.name, metrics_path.name}:
        raise ValueError("Recovery outputs do not match the one explicit checkpoint")
    with (Path(root) / config["test_csv"]).open(newline="") as stream:
        source = list(csv.DictReader(stream))
    with csv_path.open(newline="") as stream:
        observed = list(csv.DictReader(stream))
    expected = [("::::".join(row[key] for key in ("rgb_path", "depth_path", "skel_path")), int(row["label"]))
                for row in source]
    actual = [(row["test_video"], int(row["label"])) for row in observed]
    if not expected or actual != expected or any(int(row["prediction"]) < 0 for row in observed):
        raise ValueError("Recovery predictions do not match the frozen TEST examples/order")
    if not isinstance(json.loads(metrics_path.read_text()), dict):
        raise ValueError("Malformed recovery metrics artifact")
    # Bind artifacts, but do not print/select by their recognition scores.
    return {"rows": len(observed), "predictions": str(csv_path), "predictions_sha256": sha256(csv_path),
            "metrics": str(metrics_path), "metrics_sha256": sha256(metrics_path)}


def run_task(batch, expected_hash, task):
    manifest, run = verify(batch, expected_hash, task)
    if Path(sys.executable).resolve() != Path(manifest["python"]):
        raise ValueError("Use the frozen recognition interpreter")
    state = Path(batch).resolve() / "state"
    write_new(state / f"{task}.started.json", json.dumps({"started_utc": now(),
              "job_id": os.environ.get("SLURM_JOB_ID"), "original_job_id": run["original_job_id"],
              "manifest_sha256": expected_hash, "command": run["command"]}) + "\n")
    save = Path(run["save"])
    save.parent.mkdir(parents=True, exist_ok=True)
    save.mkdir(exist_ok=False)
    (save / "checkpoints").mkdir(exist_ok=False)
    environment = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
                       PYTHONPATH=str(Path(manifest["original_runtime"]).parent),
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    subprocess.run(run["command"], cwd=manifest["root"], env=environment, check=True)
    verify(batch, expected_hash, task, check_output=False)
    evidence = output_evidence(run, manifest["root"])
    write_new(state / f"{task}.completed.json", json.dumps({"completed_utc": now(),
              "job_id": os.environ.get("SLURM_JOB_ID"), "original_job_id": run["original_job_id"],
              "mode": "TEST", "trained": False, **evidence}, indent=2) + "\n")
    print(json.dumps({"name": run["name"], "mode": "TEST", "rows": evidence["rows"], "trained": False}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--batch", type=Path, required=True)
    prep.add_argument("--audit-report", type=Path, required=True)
    prep.add_argument("--audit-sha256", default=AUDIT_HASH)
    prep.add_argument("--python", type=Path, default=Path(sys.executable))
    for name in ("verify", "run"):
        child = commands.add_parser(name)
        child.add_argument("--batch", type=Path, required=True)
        child.add_argument("--manifest-sha256", required=True)
        child.add_argument("--task", type=int, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        manifest = prepare(args.batch, args.audit_report, args.audit_sha256, args.python)
        print(json.dumps({"runs": len(manifest["runs"]), "manifest_sha256": sha256(args.batch / "manifest.json")}))
    elif args.command == "verify":
        _, run = verify(args.batch, args.manifest_sha256, args.task)
        print(json.dumps({"name": run["name"], "mode": "TEST", "verified": True}))
    else:
        run_task(args.batch, args.manifest_sha256, args.task)


if __name__ == "__main__":
    main()
