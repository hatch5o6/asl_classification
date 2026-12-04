"""Freeze and run the graph baseline and its own fixed-budget selector.

Preparation does not launch anything. A completed-validation recipe decision
and an independent review of the final bundle are required before training.
Each condition runs in a fresh, isolated process. Neither condition sees TEST.
The shared training runtime is copied, not patched; a callback saves the exact
final checkpoint and extracts the selector ranking from that checkpoint.
"""

import argparse
from collections import Counter
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time

import yaml


ROOT = Path(__file__).resolve().parents[1]
CORPORA = ("gsl", "autsl", "asl_citizen")
CONDITIONS = ("baseline", "selector")
RATES = ("pretrained_learning_rate", "new_learning_rate", "skel_learning_rate", "class_learning_rate")
SPLITS = {
    "gsl": ("data/gsl/train.csv", "data/gsl/val.csv", "data/gsl/class_ids.csv"),
    "autsl": ("data/train.csv", "data/val.csv", "data/SignList_ClassId_TR_EN.csv"),
    "asl_citizen": ("data/asl_citizen/train.csv", "data/asl_citizen/val.csv", "data/asl_citizen/class_ids.csv"),
}
METRIC_SHA = "33c9f14659f9c44467f64e811c7dca8a49f814528be35240138aee631fd37156"
READINESS = "analysis/graph_full_readiness_20261204_v1"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fresh(path):
    if os.path.lexists(path):
        raise FileExistsError(f"Refusing to reuse {path}")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_recipe(base):
    required = {"skeleton_encoder": "stgcnpp", "seed": 4300, "num_frames": 16,
                "num_pose_points": 48, "num_coords": 2, "use_z_coord": False,
                "modalities": ["skeleton"], "n_gpus": 1, "device": "cuda",
                "effective_batch_size": 64, "normalization_scope": "global",
                "augment_skeleton": False, "joint_pruning": False, "use_gating": False,
                "optimizer_name": "adamw", "lr_schedule": "linear", "weight_decay": .01,
                "max_steps": 40000, "warmup_steps": 2000, "early_stop": 1000000,
                "gate_type": "hard_concrete", "hc_beta": 2 / 3, "init_keep_probability": .5,
                "l0_warmup_steps": 0, "l0_anneal_steps": 5000, "l0_end_weight": 2.,
                "stgcnpp_subset_policy": "induced", "stgcnpp_adaptive": "init",
                "stgcnpp_base_channels": 64, "stgcnpp_num_stages": 10}
    if any(type(base.get(k)) is not type(v) or base[k] != v for k, v in required.items()):
        raise ValueError("Unexpected graph development recipe; review a new protocol explicitly")
    if (any(k.startswith("test_") for k in base)
            or any(k in base for k in ("selected_joint_indices", "gate_learning_rate"))
            or base.get("use_adam_optimizer") or base.get("use_reduce_lr_on_plateau")
            or base.get("signer_balanced_sampling")):
        raise ValueError("No TEST, hidden subsets, alternate gate LR or recipe overrides")
    lr = base.get(RATES[0])
    if lr not in (.001, .002) or any(base.get(k) != lr for k in RATES):
        raise ValueError("Use one of the completed 40k candidate rates, uniformly across groups")
    return lr


def configurations(base, bundle, output_root):
    validate_recipe(base)
    configs = {}
    for corpus in CORPORA:
        for condition in CONDITIONS:
            config = deepcopy(base)
            config.update(save=str(Path(output_root) / corpus / condition), num_pose_points=543,
                          joint_indices_file=None, joint_pruning=condition == "selector",
                          # The recognizer rejects post-normalization placement without active gates
                          # (lightning_asl constructor), so the ungated baseline keeps "input", exactly
                          # as the accepted full-543 readiness "ungated" condition did.
                          joint_pruning_location="post_input_normalization" if condition == "selector" else "input",
                          save_top_k=3, stgcnpp_graph_file=str(Path(bundle) / "graph.json"))
            config.update(zip(("train_csv", "val_csv", "class_id_csv"), SPLITS[corpus]))
            configs[f"{corpus}/{condition}"] = config
    return configs


def validate_decision(decision, recipe_path, lr):
    if (decision.get("status") != "accepted_completed_validation_recipe"
            or decision.get("recipe_sha256") != sha256(recipe_path)
            or decision.get("learning_rate") != lr or decision.get("max_steps") != 40000
            or decision.get("test_outcomes_used") is not False or not decision.get("rationale")
            or set(decision.get("completed_comparison_jobs", [])) != {"16018297_2", "16018297_3"}):
        raise ValueError("Need a completed-curve decision binding this exact recipe, not a partial-curve choice")


def prepare(bundle, output_root, recipe, decision_path, root=ROOT):
    root, bundle, output_root, recipe, decision_path = map(
        lambda p: Path(p).resolve(), (root, bundle, output_root, recipe, decision_path))
    fresh(bundle)
    fresh(output_root)
    if not bundle.is_relative_to(root / "analysis") or output_root.is_relative_to(bundle):
        raise ValueError("Use a new analysis bundle and separate output root")
    base = yaml.safe_load(recipe.read_text())
    lr = validate_recipe(base)
    decision = json.loads(decision_path.read_text())
    validate_decision(decision, recipe, lr)
    if sha256(root / "src/models/lightning_asl.py") != METRIC_SHA:
        raise ValueError("Require the corrected per-example metric runtime")
    readiness = root / READINESS
    readiness_helper = load_module("stage1_readiness_verifier", root / "scripts/run_graph_readiness.py")
    readiness_manifest = readiness_helper.verify(readiness, require_review=True)
    for name, stop in (("ungated", 32), ("selector", 2048)):
        report = json.loads((readiness / f"state/{name}.passed.json").read_text())
        if (report.get("manifest_sha256") != sha256(readiness / "manifest.json")
                or report.get("status") != "passed_for_development_readiness_only"
                or report.get("stop") != stop):
            raise ValueError("Missing accepted full543 readiness result")
    configs = configurations(base, bundle, output_root)
    inputs = {str(p): sha256(p) for p in (recipe, decision_path, readiness / "manifest.json",
              readiness / "review.json", readiness / "state/ungated.passed.json",
              readiness / "state/selector.passed.json")}
    # Retain exact tested graph rows; its development provenance remains visible.
    graph_source = readiness / "mediapipe_holistic_543_connected_v2.json"
    if sha256(graph_source) != readiness_manifest["frozen_sha256"][graph_source.name]:
        raise ValueError("Readiness graph changed")
    reference = root / base["stgcnpp_reference_dir"]
    inputs[str(reference / "reference_manifest.json")] = sha256(reference / "reference_manifest.json")
    # The encoder independently enforces the exact three native source hashes.
    for relative in ("LICENSE", "mmaction/models/backbones/stgcn.py",
                     "mmaction/models/utils/gcn_utils.py", "mmaction/models/utils/graph.py"):
        inputs[str(reference / relative)] = sha256(reference / relative)
    samples, counts = {}, {}
    for corpus in CORPORA:
        cfg = configs[f"{corpus}/baseline"]
        for key in ("train_csv", "val_csv", "class_id_csv"):
            path = root / cfg[key]
            inputs[str(path)] = sha256(path)
        with (root / cfg["train_csv"]).open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) < 2:
            raise ValueError("Need at least two training examples")
        counts[corpus] = len(rows)
        samples[corpus] = []
        for index, row in enumerate(rows[:2]):
            path = (root / row["skel_path"]).resolve()
            inputs[str(path)] = sha256(path)
            samples[corpus].append({"row_index": index, "label": int(row["label"]),
                                    "skeleton": str(path), "sha256": sha256(path)})
    bundle.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(graph_source, bundle / "graph.json")
    shutil.copyfile(decision_path, bundle / "recipe_decision.json")
    for source in [*sorted((root / "src").rglob("*.py")),
                   *[root / "scripts" / p for p in
                     ("run_graph_stage1.py", "run_graph_readiness.py", "run_gru_pilot.py")],
                   root / "sbatch/run_graph_stage1.sh", root / "requirements.txt"]:
        target = bundle / "runtime" / source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        before = sha256(source)
        shutil.copyfile(source, target)
        if sha256(source) != before or sha256(target) != before:
            raise ValueError(f"Source changed while freezing: {source}")
    for key, cfg in configs.items():
        path = bundle / "configs" / f"{key}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as stream:
            yaml.safe_dump(cfg, stream, sort_keys=False)
    for path, digest in inputs.items():
        if sha256(path) != digest:
            raise ValueError(f"Input changed during freeze: {path}")
    manifest = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                "root": str(root), "bundle": str(bundle), "output_root": str(output_root),
                "seed": 4300, "max_steps": 40000, "learning_rate": lr,
                "test_evaluation": False, "configs": {k: f"configs/{k}.yaml" for k in configs},
                "train_examples": counts, "fixed_train_samples": samples,
                "input_sha256": inputs,
                "frozen_sha256": {str(p.relative_to(bundle)): sha256(p)
                                  for p in sorted(bundle.rglob("*")) if p.is_file()},
                "gate_lr_policy": "same_as_encoder_zero_weight_decay",
                "ranking_policy": "final_fixed_budget_checkpoint_CPU_float64_open_probability_then_index",
                "data_hash_scope": "CSV/class inputs and two TRAIN arrays per corpus; not all array bytes",
                "capacity_caveat": "adaptive dense adjacency and joint pooling vary with input budget",
                "require_additional_gate_readiness": lr != .001}
    write_json(bundle / "manifest.json", manifest)
    return manifest


def verify(bundle, require_review=False):
    bundle = Path(bundle).resolve()
    manifest = json.loads((bundle / "manifest.json").read_text())
    if (manifest.get("bundle") != str(bundle) or manifest.get("schema_version") != 1
            or manifest.get("test_evaluation") is not False or manifest.get("seed") != 4300
            or manifest.get("max_steps") != 40000):
        raise ValueError("Wrong or moved scientific bundle")
    for name, digest in manifest["input_sha256"].items():
        if sha256(name) != digest:
            raise ValueError(f"Input changed: {name}")
    for name, digest in manifest["frozen_sha256"].items():
        path = (bundle / name).resolve()
        if not path.is_relative_to(bundle) or sha256(path) != digest:
            raise ValueError(f"Frozen artifact changed: {name}")
    runtime_files = {str(p.relative_to(bundle)) for p in (bundle / "runtime").rglob("*")
                     if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}
    if runtime_files != {n for n in manifest["frozen_sha256"] if n.startswith("runtime/")}:
        raise ValueError("Frozen runtime file inventory changed")
    if manifest["frozen_sha256"].get("runtime/src/models/lightning_asl.py") != METRIC_SHA:
        raise ValueError("Wrong metric runtime")
    if set(manifest["configs"]) != {f"{c}/{k}" for c in CORPORA for k in CONDITIONS}:
        raise ValueError("All three baseline/own-selector pairs must be present")
    if require_review:
        review = json.loads((bundle / "review.json").read_text())
        if (review.get("status") != "accepted_for_graph_stage1"
                or review.get("manifest_sha256") != sha256(bundle / "manifest.json")
                or not review.get("reviewer") or review.get("test_evaluation") is not False):
            raise ValueError("Independent review must bind this exact scientific bundle")
        if manifest["require_additional_gate_readiness"]:
            raise ValueError("New learning rate needs a separately reviewed gate-dynamics check")
    return manifest


def optimizer_membership(model, optimizer, selector, learning_rate):
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    actual = [id(p) for group in optimizer.param_groups for p in group["params"]]
    if (optimizer.__class__.__name__ != "AdamW" or len(actual) != len(set(actual))
            or set(actual) != expected):
        raise RuntimeError("Every trainable parameter must occur in AdamW exactly once")
    gate = model.joint_pruning.joint_logits if selector else None
    for group in optimizer.param_groups:
        has_gate = any(p is gate for p in group["params"])
        if (group.get("initial_lr") != learning_rate
                or group["weight_decay"] != (0. if has_gate else .01)
                or (has_gate and len(group["params"]) != 1)):
            raise RuntimeError("Unexpected encoder/gate rate, gate membership or weight decay")
    return {"parameters": sum(p.numel() for p in model.parameters()),
            "exactly_once": True, "base_lr_all_groups": learning_rate,
            "gate_weight_decay": 0. if selector else None}


def ranking_from_checkpoint(checkpoint, beta=2 / 3):
    """CPU float64 fixes cross-device sigmoid rounding and explicit tie order."""
    import torch
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    logits = saved["state_dict"]["joint_pruning.joint_logits"].double()
    if logits.shape != (543,) or not torch.isfinite(logits).all():
        raise RuntimeError("Need exactly 543 finite saved selector logits")
    probabilities = torch.sigmoid(logits - beta * torch.log(torch.tensor(.1 / 1.1, dtype=torch.float64)))
    ranking = sorted(range(543), key=lambda j: (-probabilities[j].item(), j))
    return {"ranking": ranking, "joint_logits": logits.tolist(), "open_probs": probabilities.tolist(),
            "ranking_source": "exact_final_checkpoint_CPU_float64", "hc_beta": beta}


def diagnostics_callback(bundle, corpus, condition, manifest, config):
    import torch
    from lightning.pytorch.callbacks import Callback
    helper = load_module("stage1_graph_diagnostics", bundle / "runtime/scripts/run_graph_readiness.py")
    overflow = load_module("stage1_amp_guard", bundle / "runtime/scripts/run_gru_pilot.py")
    selector = condition == "selector"
    stop = config["max_steps"]
    snapshots = {0, 2000, 5000, 5001, 10000, 20000, stop}

    class Diagnostics(Callback):
        def on_train_start(self, trainer, model):
            loader = trainer.train_dataloader
            if (loader.batch_size != 64 or trainer.accumulate_grad_batches != 1
                    or trainer.num_devices != 1 or trainer.max_steps != stop
                    or len(loader.dataset) != manifest["train_examples"][corpus]):
                raise RuntimeError("Loader/device/fixed-budget mismatch; no automatic fallback")
            self.size = len(loader.dataset)
            self.membership = optimizer_membership(model, trainer.optimizers[0], selector, manifest["learning_rate"])
            self.guard = overflow.OverflowGuard(getattr(trainer.precision_plugin, "scaler", None))
            self.initial_head = next(model.classifier.parameters()).detach().clone()
            self.initial_gate = model.joint_pruning.joint_logits.detach().clone() if selector else None
            self.gradient_checks, self.batch_sizes = 0, Counter()
            self.gate_steps = []
            samples = [loader.dataset[r["row_index"]] for r in manifest["fixed_train_samples"][corpus]]
            self.values = torch.stack([r["skeleton_keypoints"] for r in samples]).to(model.device)
            self.labels = torch.tensor([int(r["labels"]) for r in samples], device=model.device)
            if (tuple(self.values.shape) != (2, 16, 543, 2)
                    or self.labels.tolist() != [r["label"] for r in manifest["fixed_train_samples"][corpus]]):
                raise RuntimeError("Frozen TRAIN probe identity/layout mismatch")
            if selector:
                if not torch.equal(self.initial_gate, torch.zeros_like(self.initial_gate)):
                    raise RuntimeError("Selector must start from zero logits")
                self.endpoints = helper.gate_endpoints(model, self.values)
                self.snapshot(model, 0)
            torch.cuda.reset_peak_memory_stats()
            self.started = time.monotonic()

        def snapshot(self, model, step):
            evidence = helper.gate_evidence(model, self.values, self.labels, step)
            evidence["last_training_l0_weight"] = 2. * min(max(0, step - 1) / 5000., 1.)
            write_json(bundle / f"state/{corpus}/{condition}.gates_{step}.json", evidence)
            self.gate_steps.append(step)

        def on_train_batch_start(self, trainer, model, batch, batch_idx):
            values = batch["skeleton_keypoints"]
            helper.check_batch(values.shape, batch_idx, self.size)
            if not torch.isfinite(values).all():
                raise RuntimeError("Nonfinite real TRAIN coordinates")
            self.batch_sizes[values.shape[0]] += 1

        def on_before_optimizer_step(self, trainer, model, optimizer):
            if self.guard.check(trainer.global_step, helper.nonfinite_gradients(model)):
                self.gradient_checks += 1

        def on_train_batch_end(self, trainer, model, outputs, batch, batch_idx):
            self.guard.confirm()
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs
            if not torch.isfinite(loss).all():
                raise RuntimeError("Nonfinite TRAIN loss")
            step = int(trainer.global_step)
            if selector and step in snapshots and step not in self.gate_steps:
                self.snapshot(model, step)
            if step in {8, 32, 5001, 10000, 20000, stop}:
                updates = [int(s["step"]) for s in trainer.optimizers[0].state.values() if "step" in s]
                if not updates or min(updates) < 2:
                    raise RuntimeError("AdamW update state did not materialize")
                write_json(bundle / f"state/{corpus}/{condition}.progress_{step}.json",
                           {"global_step": step, "successful_updates_min_max": [min(updates), max(updates)],
                            "seconds_including_validation_and_diagnostics": time.monotonic() - self.started,
                            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                            "amp_skips": len(self.guard.events), "not_an_inference_benchmark": True})

        def on_train_end(self, trainer, model):
            if int(trainer.global_step) != stop or self.gradient_checks < 2 or self.guard.pending is not None:
                raise RuntimeError("Run did not finish its fixed training budget")
            if torch.equal(self.initial_head, next(model.classifier.parameters())):
                raise RuntimeError("Classifier never updated")
            if any(not torch.isfinite(p).all() for p in model.parameters()):
                raise RuntimeError("Nonfinite final parameters")
            for state in trainer.optimizers[0].state.values():
                if any(not torch.isfinite(v).all() for v in state.values() if isinstance(v, torch.Tensor)):
                    raise RuntimeError("Nonfinite final optimizer state")
            if selector and (5001 not in self.gate_steps or not self.initial_gate.sub(
                    model.joint_pruning.joint_logits.detach()).abs().max().item() > 1e-5):
                raise RuntimeError("Full-strength L0 or nontrivial gate movement was not checked")
            checkpoint = Path(config["save"]) / "checkpoints/fixed_budget_final.ckpt"
            fresh(checkpoint)
            trainer.save_checkpoint(str(checkpoint))
            report = {"corpus": corpus, "condition": condition, "seed": 4300, "global_step": stop,
                      "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
                      "optimizer_membership": self.membership, "finite_gradient_checks": self.gradient_checks,
                      "amp_skip_events": self.guard.events, "actual_batch_sizes": dict(self.batch_sizes),
                      "selection_protocol": model._landmark_selection_protocol(), "test_evaluation": False,
                      "reload_max_abs_error": helper.reload_agreement(model, config, checkpoint, self.values),
                      "gate_snapshot_steps": self.gate_steps, "device": torch.cuda.get_device_name()}
            if selector:
                report.update(ranking_from_checkpoint(checkpoint, config["hc_beta"]),
                              gate_endpoints=self.endpoints, last_applied_l0_weight=2.)
            self.report = report

    return Diagnostics()


def run(bundle, corpus, condition):
    bundle = Path(bundle).resolve()
    manifest = verify(bundle, require_review=True)
    if Path(__file__).resolve() != bundle / "runtime/scripts/run_graph_stage1.py" or not sys.flags.isolated:
        raise ValueError("Use the frozen runner in a fresh python -I -B process")
    if any(n == "train" or n == "models" or n.startswith("models.") for n in sys.modules):
        raise RuntimeError("Ambient model/training modules are forbidden")
    raw_path = bundle / manifest["configs"][f"{corpus}/{condition}"]
    raw = yaml.safe_load(raw_path.read_text())
    fresh(raw["save"])
    manifest_digest, review_digest = sha256(bundle / "manifest.json"), sha256(bundle / "review.json")
    write_json(bundle / f"state/{corpus}/{condition}.started.json",
               {"manifest_sha256": manifest_digest, "review_sha256": review_digest,
                "slurm_job_id": os.getenv("SLURM_JOB_ID"), "test_evaluation": False})
    try:
        os.chdir(manifest["root"])
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
        sys.path.insert(0, str(bundle / "runtime/src"))
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Exactly one visible GPU is required; no CPU/batch fallback")
        import train as runtime
        if Path(runtime.__file__).resolve() != bundle / "runtime/src/train.py":
            raise RuntimeError("Wrong runtime")
        config = runtime.read_config(str(raw_path))
        callback = diagnostics_callback(bundle, corpus, condition, manifest, config)
        runtime.train(config, additional_callbacks=[callback])
        verify(bundle, require_review=True)
        if sha256(bundle / "manifest.json") != manifest_digest or sha256(bundle / "review.json") != review_digest:
            raise ValueError("Manifest/review changed during training")
        report = dict(callback.report, status="passed_fixed_budget_training",
                      manifest_sha256=manifest_digest, review_sha256=review_digest)
        write_json(bundle / f"state/{corpus}/{condition}.passed.json", report)
        return report
    except BaseException as error:
        write_json(bundle / f"state/{corpus}/{condition}.failed.json",
                   {"exception": type(error).__name__, "message": str(error),
                    "test_evaluation": False, "automatic_retry": False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    child = commands.add_parser("prepare")
    child.add_argument("--recipe", type=Path, required=True)
    child.add_argument("--decision", type=Path, required=True)
    child.add_argument("--output-root", type=Path, required=True)
    for name in ("verify", "run"):
        commands.add_parser(name)
    for child in commands.choices.values():
        child.add_argument("--bundle", type=Path, required=True)
    commands.choices["run"].add_argument("--corpus", choices=CORPORA, required=True)
    commands.choices["run"].add_argument("--condition", choices=CONDITIONS, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.bundle, args.output_root, args.recipe, args.decision)
        print(json.dumps({"status": "prepared_not_launched", "manifest_sha256": sha256(args.bundle / "manifest.json")}))
    elif args.command == "verify":
        verify(args.bundle)
        print(json.dumps({"status": "hashes_verified_only"}))
    else:
        report = run(args.bundle, args.corpus, args.condition)
        print(json.dumps({"status": report["status"], "corpus": args.corpus, "condition": args.condition}))


if __name__ == "__main__":
    main()
