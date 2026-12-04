"""Freeze a batch of runs from an explicit JSON spec, then verify each before it runs.

Each run names a source config, the only keys it changes, an optional landmark
subset and a mode:
  train_test - fresh TRAIN into a new output directory, then TEST on its
               best-validation checkpoint (the stage-2 protocol)
  test       - TEST only, on an existing completed training directory
  train      - fresh TRAIN and validation only; no test split is allowed
The runtime source is frozen into the batch. verify() rechecks the frozen
runtime, inputs, config and subset before each task. Nothing is overwritten.

Spec: {"batch_name": str, "purpose": str, "extra_inputs": [optional file paths], "runs": [{"name", "corpus", "source",
"overrides": {...}, "subset": [ints] or null, "subset_source": str,
"mode": "train_test"|"test", "existing_save": str (test mode only)}]}
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import yaml


ROOT = Path(__file__).resolve().parents[1]
# test_checkpoint: train.py TEST reads config["test_checkpoint"]; templates without the key
# (e.g. the GRU pilot templates) must set it explicitly, normally to null (best-validation).
ALLOWED = {"seed", "save", "joint_indices_file", "num_pose_points", "test_csv", "normalization_scope",
           "test_checkpoint"}
SPLIT_KEYS = ("train_csv", "val_csv", "test_csv", "class_id_csv")
MODES = ("train_test", "test", "train")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(text)


def read_indices(path):
    value = json.loads(Path(path).read_text())
    return value["indices"] if isinstance(value, dict) else value


def checkpoints_with_validation(save):
    return sorted(p.name for p in (Path(save) / "checkpoints").glob("*-val_acc=*.ckpt"))


def prepare(spec_path, batch, output_root, root=ROOT):
    root, batch, output_root = Path(root).resolve(), Path(batch).resolve(), Path(output_root)
    spec = json.loads(Path(spec_path).read_text())
    name = spec["batch_name"]
    subset_dir = root / "data/region_subsets" / name
    config_dir = root / "configs/acl2027" / name
    for path in (batch, subset_dir, config_dir, output_root):
        if path.exists():
            raise FileExistsError(f"Refusing to reuse {path}")
    names = [(run["corpus"], run["name"]) for run in spec["runs"]]
    if len(names) != len(set(names)):
        raise ValueError("Run names must be unique within each corpus")
    planned, inputs = [], {}
    for relative in spec.get("extra_inputs", []):
        inputs[relative] = sha256(root / relative)
    for run in spec["runs"]:  # validate everything in memory first; write nothing yet
        if run["mode"] not in MODES:
            raise ValueError(f"Unknown mode {run['mode']}")
        extra = set(run["overrides"]) - ALLOWED
        if extra:
            raise ValueError(f"Override keys not allowed: {sorted(extra)}")
        source = root / run["source"]
        base = yaml.safe_load(source.read_text())
        config = dict(base, **run["overrides"])
        subset = run.get("subset")
        subset_path = None
        if subset is not None:
            if (len(subset) != len(set(subset)) or not subset
                    or any(type(i) is not int or not 0 <= i < 543 for i in subset)):
                raise ValueError(f"Invalid subset for {run['name']}")
            subset_path = subset_dir / f"{run['corpus']}_{run['name']}.json"
            config["joint_indices_file"] = str(subset_path.relative_to(root))
            config["num_pose_points"] = len(subset)
        if run["mode"] in ("train_test", "train"):
            if "existing_save" in run:
                raise ValueError("Training runs get a fresh output directory")
            config["save"] = str(output_root / run["corpus"] / run["name"])
        else:
            save = Path(run["existing_save"])
            if not checkpoints_with_validation(save):
                raise ValueError(f"No validation checkpoints to test in {save}")
            if (save / "predictions").exists():
                raise FileExistsError(f"Already tested: {save}")
            config["save"] = str(save)
        if run["mode"] == "train" and config.get("test_csv") is not None:
            raise ValueError(f"{run['name']} is validation-only and must not carry a test_csv")
        if run["mode"] != "train" and not config.get("test_csv"):
            raise ValueError(f"{run['name']} needs test_csv for its TEST step")
        if run["mode"] != "train" and "test_checkpoint" not in config:
            raise ValueError(f"{run['name']} needs explicit test_checkpoint for its TEST step")
        changed = sorted(k for k in set(config) | set(base) if config.get(k) != base.get(k))
        if not set(changed) <= ALLOWED:
            raise ValueError(f"Unexpected change: {changed}")
        inputs[run["source"]] = sha256(source)
        for key in SPLIT_KEYS:
            if config.get(key):
                inputs[config[key]] = sha256(root / config[key])
        if run.get("subset_source"):
            source_file = run["subset_source"].split("#")[0]
            inputs[source_file] = sha256(root / source_file)
        planned.append((run, config, subset, subset_path, changed))
    runs = []
    for run, config, subset, subset_path, changed in planned:
        if subset_path is not None:
            write_new(subset_path, json.dumps(sorted(subset)) + "\n")
        config_path = config_dir / run["corpus"] / f"{run['name']}.yaml"
        write_new(config_path, yaml.safe_dump(config, sort_keys=False))
        runs.append({**{k: run.get(k) for k in ("name", "corpus", "mode", "subset_source")},
                     "source": run["source"], "changed_keys": changed,
                     "indices": sorted(subset) if subset is not None else None,
                     "joint_indices_file": config.get("joint_indices_file"),
                     "config": str(config_path.relative_to(root)), "save": config["save"],
                     "job_name": f"{name.split('_2')[0]}_{run['corpus']}_{run['name']}",
                     "config_sha256": sha256(config_path),
                     "tested_checkpoints": checkpoints_with_validation(config["save"])
                     if run["mode"] == "test" else None})
    for path in sorted((root / "src").rglob("*.py")):
        target = batch / "runtime/src" / path.relative_to(root / "src")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    shutil.copy2(Path(__file__), batch / "runtime/prepare_frozen_batch.py")
    for corpus in sorted({run["corpus"] for run in runs}):
        lines = [f"{r['config']}\t{r['job_name']}\t{r['mode']}" for r in runs if r["corpus"] == corpus]
        write_new(batch / f"configs_{corpus}.txt", "\n".join(lines) + "\n")
    write_new(batch / "spec.json", Path(spec_path).read_text())
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
    manifest = {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "batch_name": name, "purpose": spec["purpose"], "base_commit": commit.stdout.strip() or None,
        "batch": str(batch), "output_root": str(output_root), "input_sha256": inputs,
        "runtime_sha256": {str(p.relative_to(batch)): sha256(p)
                           for p in sorted((batch / "runtime").rglob("*")) if p.is_file()},
        "runs": runs,
    }
    write_new(batch / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    return manifest


def verify(batch, config, root=None, expected_mode=None):
    """Check the frozen runtime, inputs, this config and its subset before a task."""
    root = Path.cwd() if root is None else Path(root)
    root, batch = root.resolve(), Path(batch).resolve()
    manifest = json.loads((batch / "manifest.json").read_text())
    if manifest["batch"] != str(batch):
        raise ValueError("Batch moved; prepare a new batch")
    for relative, digest in manifest["runtime_sha256"].items():
        if sha256(batch / relative) != digest:
            raise ValueError(f"Frozen runtime changed: {relative}")
    for relative, digest in manifest["input_sha256"].items():
        if sha256(root / relative) != digest:
            raise ValueError(f"Input changed: {relative}")
    matches = [run for run in manifest["runs"] if run["config"] == str(config)]
    if len(matches) != 1:
        raise ValueError(f"Config is not in this batch: {config}")
    run = matches[0]
    if run["mode"] not in MODES or (expected_mode is not None and run["mode"] != expected_mode):
        raise ValueError(f"Dispatch mode {expected_mode!r} disagrees with manifest mode {run['mode']!r}")
    if sha256(root / run["config"]) != run["config_sha256"]:
        raise ValueError(f"Config changed: {config}")
    if run["indices"] is not None and read_indices(root / run["joint_indices_file"]) != run["indices"]:
        raise ValueError(f"Subset changed: {run['joint_indices_file']}")
    if run["mode"] == "test" and checkpoints_with_validation(run["save"]) != run["tested_checkpoints"]:
        raise ValueError(f"Checkpoints to test changed in {run['save']}")
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    child = commands.add_parser("prepare")
    child.add_argument("--spec", type=Path, required=True)
    child.add_argument("--batch", type=Path, required=True)
    child.add_argument("--output-root", type=Path, required=True)
    child = commands.add_parser("verify")
    child.add_argument("--batch", type=Path, required=True)
    child.add_argument("--config", type=Path, required=True)
    child.add_argument("--root", type=Path, help="Project root; defaults to the working directory")
    child.add_argument("--expected-mode", choices=MODES,
                       help="Require the launcher's dispatch mode to match the frozen manifest")
    args = parser.parse_args()
    if args.command == "prepare":
        manifest = prepare(args.spec, args.batch, args.output_root)
        print(json.dumps({"runs": len(manifest["runs"]),
                          "modes": {m: sum(r["mode"] == m for r in manifest["runs"]) for m in MODES}}))
    else:
        run = verify(args.batch, args.config, args.root, args.expected_mode)
        print(json.dumps({key: run[key] for key in ("corpus", "name", "mode", "save")}))


if __name__ == "__main__":
    main()
