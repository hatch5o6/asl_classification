"""Freeze and run the first MediaPipe/GRU development pilot without test evaluation.

Preparation and preflight never train. GPU smoke tests run both conditions for
32 steps. Full pilots require successful smoke reports and run for 40000 steps.
Every launch claims a new marker; existing runs are never resumed or replaced.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml


ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("baseline", "selector")
CORPORA = ("gsl", "autsl", "asl_citizen")
INPUT_KEYS = ("train_csv", "val_csv", "class_id_csv")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def validate_pair(configs):
    """Disallow the training-setting mismatch that affected the old reference."""
    a, b = (dict(configs[name]) for name in CONDITIONS)
    if a.pop("joint_pruning") is not False or b.pop("joint_pruning") is not True:
        raise ValueError("Pilot conditions must be ungated baseline and gated selector")
    if a != b:
        raise ValueError("Baseline and selector settings may differ only in joint_pruning")
    required = {"skeleton_encoder": "gru", "num_frames": 16,
                "num_pose_points": 543, "num_coords": 2, "n_gpus": 1,
                "max_steps": 40000, "joint_pruning_location": "input",
                "gate_type": "hard_concrete", "normalization_scope": "global"}
    if any(a.get(key) != value for key, value in required.items()):
        raise ValueError("Unexpected first-pilot protocol")
    if "test_csv" in a or a.get("use_gating") or a.get("joint_indices_file") is not None:
        raise ValueError("No test access, secondary gates, or inherited subsets in this pilot")


class OverflowGuard:
    """Tell routine fp16 loss-scale overflows apart from real gradient failures.

    Under 16-bit mixed precision, Lightning unscales gradients before
    ``on_before_optimizer_step``. GradScaler periodically tries a larger loss
    scale, so an occasional overflow leaves nonfinite values in those unscaled
    gradients; the scaler then skips that optimizer step and lowers the scale.
    Such a step is recorded rather than treated as a failure. Nonfinite gradients
    without an active scaler, an overflow the scaler did not back off from, and a
    loss scale that has collapsed below ``min_scale`` still stop the run.
    """

    def __init__(self, scaler, min_scale=1.0):
        self.scaler = scaler if scaler is not None and scaler.is_enabled() else None
        self.min_scale = min_scale
        self.pending = None
        self.events = []

    def check(self, step, nonfinite):
        """Return True if the gradients are finite and can be inspected further."""
        if self.pending is not None:
            raise RuntimeError("An earlier overflow was not confirmed after its optimizer step")
        if self.scaler is not None and self.scaler.get_scale() < self.min_scale:
            raise RuntimeError(f"AMP loss scale collapsed to {self.scaler.get_scale()}")
        if not nonfinite:
            return True
        if self.scaler is None:
            raise RuntimeError(f"Nonfinite unscaled gradient: {nonfinite[0]}")
        self.pending = {"step": int(step), "first_parameter": nonfinite[0],
                        "nonfinite_parameters": len(nonfinite),
                        "scale_before": float(self.scaler.get_scale())}
        return False

    def confirm(self):
        """After the optimizer step, require that the scaler skipped it and backed off."""
        if self.pending is None:
            return
        event, self.pending = self.pending, None
        event["scale_after"] = float(self.scaler.get_scale())
        if not event["scale_after"] < event["scale_before"]:
            raise RuntimeError("AMP loss scaler did not back off after nonfinite gradients")
        self.events.append(event)


def prepare(bundle, data_root, output_root, corpus="gsl", seed=None):
    bundle, data_root, output_root = map(lambda p: Path(p).resolve(),
                                         (bundle, data_root, output_root))
    if bundle.exists() or output_root.exists():
        raise FileExistsError("Bundle and output root must both be new")
    if corpus not in CORPORA:
        raise ValueError(f"Unknown corpus: {corpus}")
    configs = {name: yaml.safe_load((ROOT / "configs/acl2027" /
               f"gru_{corpus}_pilot_{name}.yaml").read_text()) for name in CONDITIONS}
    if seed is not None:
        for config in configs.values():
            config["seed"] = int(seed)
    validate_pair(configs)
    inputs = {key: (data_root / configs["baseline"][key]).resolve() for key in INPUT_KEYS}
    for path in inputs.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    bundle.mkdir(parents=True, exist_ok=False)
    (bundle / "runtime/scripts").mkdir(parents=True)
    for path in sorted((ROOT / "src").rglob("*.py")):
        target = bundle / "runtime" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    shutil.copy2(__file__, bundle / "runtime/scripts/run_gru_pilot.py")
    (bundle / "runtime/sbatch").mkdir()
    shutil.copy2(ROOT / "sbatch/run_gru_pilot.sh", bundle / "runtime/sbatch/run_gru_pilot.sh")
    shutil.copy2(ROOT / "requirements.txt", bundle / "runtime/requirements.txt")
    for key, path in inputs.items():
        target = bundle / "inputs" / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        for config in configs.values():
            config[key] = str(target)
    paths = {}
    for phase in ("smoke", "train"):
        paths[phase] = {}
        for name in CONDITIONS:
            config = dict(configs[name])
            config["save"] = str(output_root / f"{phase}_{name}")
            if phase == "smoke":
                config.update(max_steps=32, val_interval=32, save_top_k=1,
                              l0_anneal_steps=16, num_workers=2)
            relative = f"configs/{phase}_{name}.yaml"
            target = bundle / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("x") as stream:
                yaml.safe_dump(config, stream, sort_keys=False)
            paths[phase][name] = relative
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    base_commit = commit.stdout.strip() if commit.returncode == 0 else None  # None outside a Git checkout
    manifest = {
        "schema_version": 1, "created_utc": utc_now(),
        "corpus": corpus, "seed": configs["baseline"]["seed"],
        "purpose": "first_corpus_development_pilot_not_final_inference",
        "base_commit": base_commit, "bundle": str(bundle), "output_root": str(output_root),
        "test_evaluation": False, "configs": paths,
        "source_and_input_sha256": {
            str(path.relative_to(bundle)): sha256(path)
            for path in sorted(bundle.rglob("*")) if path.is_file()
        },
    }
    write_new(bundle / "manifest.json", manifest)
    return manifest


def verify_bundle(bundle):
    bundle = Path(bundle).resolve()
    manifest = json.loads((bundle / "manifest.json").read_text())
    if manifest["bundle"] != str(bundle):
        raise ValueError("Frozen bundle moved; prepare a new bundle with correct paths")
    for relative, expected in manifest["source_and_input_sha256"].items():
        path = bundle / relative
        if sha256(path) != expected:
            raise ValueError(f"Frozen file changed: {relative}")
    return manifest


def read_rows(path):
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["rgb_path", "depth_path", "skel_path", "label"]:
            raise ValueError(f"Unexpected annotation columns: {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Empty split: {path}")
    return rows


def preflight(bundle):
    """Hash every train/validation skeleton and inspect real preprocessing."""
    import numpy as np
    import torch

    bundle = Path(bundle).resolve()
    manifest = verify_bundle(bundle)
    write_new(bundle / "state/preflight.started.json",
              {"started_utc": utc_now(), "python": sys.executable})
    config = yaml.safe_load((bundle / manifest["configs"]["train"]["baseline"]).read_text())
    splits = {name: read_rows(config[f"{name}_csv"]) for name in ("train", "val")}
    labels = {name: {int(row["label"]) for row in rows} for name, rows in splits.items()}
    if labels["train"] != set(range(max(labels["train"]) + 1)):
        raise ValueError("Training labels must be contiguous and zero-based")
    if not labels["val"] <= labels["train"]:
        raise ValueError("Validation contains labels absent from training")
    paths = {name: {str(Path(row["skel_path"]).resolve()) for row in rows}
             for name, rows in splits.items()}
    if paths["train"] & paths["val"]:
        raise ValueError("Training and validation share a skeleton file")
    inventory = []
    all_paths = sorted(paths["train"] | paths["val"])
    for index, path_string in enumerate(all_paths):
        path = Path(path_string)
        values = np.load(path, mmap_mode="r", allow_pickle=False)
        if (values.ndim != 3 or values.shape[0] < 1 or values.shape[1] != 543
                or values.shape[2] < 2 or values.dtype.kind != "f"):
            raise ValueError(f"Unexpected MediaPipe skeleton shape or dtype: {path}")
        before = path.stat()
        digest = sha256(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"Input changed during preflight: {path}")
        inventory.append({"path": str(path), "sha256": digest, "size": after.st_size,
                          "mtime_ns": after.st_mtime_ns, "shape": list(values.shape),
                          "dtype": str(values.dtype)})
        if index % 2000 == 0:
            print(f"Hashed {index + 1}/{len(all_paths)} train/validation skeletons", flush=True)
    sys.path.insert(0, str(bundle / "runtime/src"))
    from data.asl_dataset import RGBDSkel_Dataset
    sample_hashes = {}
    for name in ("train", "val"):
        dataset = RGBDSkel_Dataset(config[f"{name}_csv"], processor=None,
                                  modalities=("skeleton",), num_frames=16,
                                  normalization_scope=config["normalization_scope"])
        indices = np.unique(np.linspace(0, len(dataset) - 1, 32).astype(int))
        for index in indices:
            value = dataset[int(index)]["skeleton_keypoints"]
            if value.shape != (16, 543, 2) or not torch.isfinite(value).all():
                raise ValueError(f"Invalid preprocessed {name} input at row {index}")
            sample_hashes[f"{name}:{index}"] = hashlib.sha256(value.numpy().tobytes()).hexdigest()
    inventory_path = bundle / "inputs/skeleton_inventory.json"
    write_new(inventory_path, inventory)
    report = {
        "status": "passed", "completed_utc": utc_now(), "test_evaluated": False,
        "manifest_sha256": sha256(bundle / "manifest.json"),
        "split_rows": {name: len(rows) for name, rows in splits.items()},
        "num_classes": len(labels["train"]), "skeleton_files": len(inventory),
        "skeleton_bytes": sum(item["size"] for item in inventory),
        "inventory_sha256": sha256(inventory_path),
        "preprocessed_sample_sha256": sample_hashes,
    }
    write_new(bundle / "state/preflight.passed.json", report)
    return report


def verify_data_preflight(bundle):
    bundle = Path(bundle)
    report = json.loads((bundle / "state/preflight.passed.json").read_text())
    if report["status"] != "passed" or report["manifest_sha256"] != sha256(bundle / "manifest.json"):
        raise ValueError("Preflight does not match this frozen bundle")
    inventory_path = bundle / "inputs/skeleton_inventory.json"
    if sha256(inventory_path) != report["inventory_sha256"]:
        raise ValueError("Input inventory changed")
    # Content hashes are recorded once in preflight. Recheck every size and mtime
    # before training, and reject changed inputs instead of silently accepting them.
    for entry in json.loads(inventory_path.read_text()):
        stat = Path(entry["path"]).stat()
        if (stat.st_size, stat.st_mtime_ns) != (entry["size"], entry["mtime_ns"]):
            raise ValueError(f"Input metadata changed since hashing: {entry['path']}")
    return report


def run_condition(bundle, condition, phase):
    import torch

    bundle = Path(bundle).resolve()
    manifest = verify_bundle(bundle)
    verify_data_preflight(bundle)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Pilot requires exactly one allocated CUDA device")
    if phase == "train":
        smoke = json.loads((bundle / "state/smoke.passed.json").read_text())
        if (smoke.get("status") != "passed" or set(smoke["report_sha256"]) != set(CONDITIONS)
                or smoke["manifest_sha256"] != sha256(bundle / "manifest.json")):
            raise ValueError("Smoke test belongs to a different bundle")
        for name, digest in smoke["report_sha256"].items():
            path = bundle / f"state/smoke_{name}.passed.json"
            report = json.loads(path.read_text())
            if (sha256(path) != digest or report.get("status") != "passed"
                    or report.get("global_step") != 32 or report.get("condition") != name):
                raise ValueError("Smoke report changed")
    sys.path.insert(0, str(bundle / "runtime/src"))
    import train as runtime
    from lightning.pytorch.callbacks import Callback

    config = runtime.read_config(str(bundle / manifest["configs"][phase][condition]))
    if Path(config["save"]).exists():
        raise FileExistsError(f"Output already exists: {config['save']}")
    report_path = bundle / f"state/{phase}_{condition}.passed.json"
    write_new(bundle / f"state/{phase}_{condition}.started.json", {
        "started_utc": utc_now(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "manifest_sha256": sha256(bundle / "manifest.json"), "python": sys.executable,
    })

    class Diagnostics(Callback):
        def on_fit_start(self, trainer, model):
            self.head_before = next(model.classifier.parameters()).detach().cpu().clone()
            self.gates_before = (model.joint_pruning.joint_logits.detach().cpu().clone()
                                 if condition == "selector" else None)
            self.checked_gradients = 0
            self.losses = []
            self.overflow = OverflowGuard(getattr(trainer.precision_plugin, "scaler", None))

        def on_train_batch_start(self, trainer, model, batch, batch_idx):
            values = batch["skeleton_keypoints"]
            if values.shape[1:] != (16, 543, 2) or not torch.isfinite(values).all():
                raise RuntimeError("Unexpected or nonfinite real training batch")

        def on_before_optimizer_step(self, trainer, model, optimizer):
            if phase == "smoke" or trainer.global_step % 100 == 0:
                nonfinite = [name for name, parameter in model.named_parameters()
                             if parameter.grad is not None
                             and not torch.isfinite(parameter.grad).all()]
                if not self.overflow.check(trainer.global_step, nonfinite):
                    return
                if condition == "selector":
                    gradient = model.joint_pruning.joint_logits.grad
                    if gradient is None or gradient.norm().item() == 0:
                        raise RuntimeError("GRU-specific gates received no gradient")
                self.checked_gradients += 1

        def on_train_batch_end(self, trainer, model, outputs, batch, batch_idx):
            self.overflow.confirm()
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs
            if not torch.isfinite(loss).all():
                raise RuntimeError("Nonfinite training loss")
            if len(self.losses) < 3 or trainer.global_step % 1000 == 0:
                self.losses.append({"step": int(trainer.global_step), "loss": loss.item()})

        def on_train_end(self, trainer, model):
            if trainer.global_step != config["max_steps"] or not self.checked_gradients:
                raise RuntimeError("Pilot did not finish the fixed training budget")
            if torch.equal(self.head_before, next(model.classifier.parameters()).detach().cpu()):
                raise RuntimeError("Classifier parameters did not update")
            report = {
                "status": "passed", "completed_utc": utc_now(), "phase": phase,
                "condition": condition, "test_evaluated": False,
                "manifest_sha256": sha256(bundle / "manifest.json"),
                "global_step": int(trainer.global_step), "checked_gradients": self.checked_gradients,
                "device": torch.cuda.get_device_name(), "torch": torch.__version__,
                "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                "precision": str(trainer.precision), "loss_samples": self.losses,
                "amp_overflows_at_checked_steps": self.overflow.events,
                "final_loss_scale": (self.overflow.scaler.get_scale()
                                     if self.overflow.scaler is not None else None),
                "selection_protocol": model._landmark_selection_protocol(),
                "validation_accuracy_at_end": float(trainer.callback_metrics["val_acc"]),
            }
            if condition == "selector":
                logits = model.joint_pruning.joint_logits.detach().cpu()
                if torch.equal(self.gates_before, logits) or not torch.isfinite(logits).all():
                    raise RuntimeError("Gate logits did not update finitely")
                probs = model.joint_pruning.get_selection_probs().detach().cpu()
                ranking = sorted(range(len(probs)), key=lambda joint: (-float(probs[joint]), joint))
                report["ranking"] = ranking
                report["gate_logit_range"] = [float(logits.min()), float(logits.max())]
                report["open_probability_range"] = [float(probs.min()), float(probs.max())]
                report["gate_update_l2"] = float((logits - self.gates_before).norm())
            checkpoint = Path(config["save"]) / "checkpoints/fixed_budget_final.ckpt"
            if checkpoint.exists():
                raise FileExistsError(checkpoint)
            trainer.save_checkpoint(str(checkpoint))
            report["checkpoint"] = str(checkpoint)
            report["checkpoint_sha256"] = sha256(checkpoint)
            self.report = report

    diagnostics = Diagnostics()
    try:
        runtime.train(config, additional_callbacks=[diagnostics])
        write_new(report_path, diagnostics.report)
    except BaseException as error:
        write_new(bundle / f"state/{phase}_{condition}.failed.json", {
            "failed_utc": utc_now(), "exception": type(error).__name__, "message": str(error)})
        raise
    return json.loads(report_path.read_text())


def smoke(bundle):
    for name in CONDITIONS:
        run_condition(bundle, name, "smoke")
    report = {"status": "passed", "completed_utc": utc_now(),
              "manifest_sha256": sha256(Path(bundle) / "manifest.json"),
              "report_sha256": {name: sha256(Path(bundle) / f"state/smoke_{name}.passed.json")
                                for name in CONDITIONS}}
    write_new(Path(bundle) / "state/smoke.passed.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "preflight", "smoke", "train"):
        child = commands.add_parser(command)
        child.add_argument("--bundle", type=Path, required=True)
        if command == "prepare":
            child.add_argument("--data-root", type=Path, required=True,
                               help="Project root that the template split paths are relative to")
            child.add_argument("--output-root", type=Path, required=True)
            child.add_argument("--corpus", choices=CORPORA, default="gsl")
            child.add_argument("--seed", type=int,
                               help="Override the template seed for both conditions")
        if command == "train":
            child.add_argument("--condition", choices=CONDITIONS, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.bundle, args.data_root, args.output_root, args.corpus, args.seed)
    elif args.command == "preflight":
        result = preflight(args.bundle)
    elif args.command == "smoke":
        result = smoke(args.bundle)
    else:
        result = run_condition(args.bundle, args.condition, "train")
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
