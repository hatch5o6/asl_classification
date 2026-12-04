"""Prepare, verify, or explicitly run one reviewed full543 development check.

Preparation never imports torch, loads clips, allocates a GPU, or submits work.
Run each condition in a fresh process using the frozen copy of this script.
The 32/2048 stop is independent of the unchanged 10000/500 LR horizon.
"""

import argparse
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import csv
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
SOURCE = "configs/acl2027/graph_recipe_20261203_v1/gsl/adamw1e3_t16.yaml"
SOURCE_SHA = "9b4de9966de87baa90b6bbb895a8baa85d9b441761753283ea6d6df249667410"
GRAPH = "configs/acl2027/graphs/mediapipe_holistic_543_connected_v1.json"
GRAPH_SHA = "d3e048a1b873029227080b38744f9b22fca7e6e41e93cdd7e1f523f30194b77f"
METRIC_SHA = "33c9f14659f9c44467f64e811c7dca8a49f814528be35240138aee631fd37156"
STOPS = {"ungated": 32, "selector": 2048}
SNAPSHOTS = (0, 500, 1024, 2048)
PROVENANCE = (
    "Project-proposed connected MediaPipe Holistic initialization, provenance-only v2. "
    "Exact ordered node_indices and inward rows preserved from v1 SHA256 " + GRAPH_SHA + ". "
    "Base data/mediapipe_edges.json SHA256 "
    "3e1179a1146d835d7cd284c52e0bff6ffaf20efb4d1df9d5b67e905dcbed15c9. "
    "Five project-chosen undirected connectors: mesh nose tip 1--pose nose 468; "
    "pose ears 475/476--shoulders 479/480; pose mouth corners 477/478--nose 468. "
    "Ear--shoulder links are NOT the captured MMAction2 COCO wiring, which instead "
    "connects shoulders directly to the nose. These are project anatomical choices. "
    "Stored inward pairs follow BFS distance toward pose nose 468, equal depths by "
    "higher-to-lower global index, using the full connected candidate. Native "
    "spatial mode supplies self/in/out partitions; adaptive init learns dense A. "
    "Development initialization only, not scientific topology acceptance."
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fresh(path):
    if os.path.lexists(path):
        raise FileExistsError(f"Refusing to reuse {path}")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def clone_graph(original):
    clone = deepcopy(original)
    clone["provenance"] = PROVENANCE
    if clone["schema_version"] != 1 or clone["node_indices"] != list(range(543)):
        raise ValueError("Unexpected original graph identities/schema")
    return clone


def configurations(base, graph_path, output_root):
    expected = {"seed": 4300, "num_frames": 16, "num_pose_points": 48,
                "optimizer_name": "adamw", "lr_schedule": "linear", "max_steps": 10000,
                "warmup_steps": 500, "effective_batch_size": 64, "n_gpus": 1,
                "skeleton_encoder": "stgcnpp", "joint_pruning": False,
                "normalization_scope": "global", "augment_skeleton": False,
                "stgcnpp_base_channels": 64, "stgcnpp_num_stages": 10,
                "stgcnpp_adaptive": "init", "l0_anneal_steps": 5000,
                "l0_warmup_steps": 0, "l0_end_weight": 2.0}
    if any(type(base.get(k)) is not type(v) or base[k] != v for k, v in expected.items()):
        raise ValueError("Unexpected strongest tested recipe")
    if any(k.startswith("test_") for k in base) or base.get("use_gating"):
        raise ValueError("TEST and secondary gates are forbidden")
    for key in ("skel_learning_rate", "class_learning_rate", "pretrained_learning_rate", "new_learning_rate"):
        if base.get(key) != .001:
            raise ValueError("All recipe learning rates must be .001")
    configs = {}
    for condition in STOPS:
        config = deepcopy(base)
        config.update(save=str(Path(output_root) / condition), num_pose_points=543,
                      joint_indices_file=None, stgcnpp_graph_file=str(graph_path),
                      joint_pruning=condition == "selector",
                      joint_pruning_location="post_input_normalization" if condition == "selector" else "input")
        # The short ungated stop occurs before an epoch ends; arrange one validation.
        if condition == "ungated":
            config["val_interval"] = 32
        configs[condition] = config
    return configs


def prepare(bundle, output_root, root=ROOT):
    root, bundle, output_root = (Path(p).resolve() for p in (root, bundle, output_root))
    if not bundle.is_relative_to(root / "analysis") or output_root.is_relative_to(bundle):
        raise ValueError("Use a new analysis bundle and separate output root")
    fresh(bundle)
    fresh(output_root)
    if sha256(root / SOURCE) != SOURCE_SHA or sha256(root / GRAPH) != GRAPH_SHA:
        raise ValueError("Reviewed recipe or original graph changed")
    if sha256(root / "src/models/lightning_asl.py") != METRIC_SHA:
        raise ValueError("Require the actual-size metric runtime 33c9f146")
    graph = clone_graph(json.loads((root / GRAPH).read_text()))
    base = yaml.safe_load((root / SOURCE).read_text())
    configs = configurations(base, bundle / "mediapipe_holistic_543_connected_v2.json", output_root)
    inputs = {str(root / p): sha256(root / p) for p in
              (SOURCE, GRAPH, "data/mediapipe_edges.json", "scripts/audit_graph_topology.py",
               "tests/test_graph_readiness.py",
               "analysis/graph_recipe_checkpoint_audit_20261203_v1.json")}
    for key in ("train_csv", "val_csv", "class_id_csv"):
        path = root / base[key]
        inputs[str(path)] = sha256(path)
    reference = root / base["stgcnpp_reference_dir"]
    ref = json.loads((reference / "reference_manifest.json").read_text())
    inputs[str(reference / "reference_manifest.json")] = sha256(reference / "reference_manifest.json")
    for relative in ("LICENSE", "mmaction/models/backbones/stgcn.py",
                     "mmaction/models/utils/gcn_utils.py", "mmaction/models/utils/graph.py"):
        path = reference / relative
        if sha256(path) != ref["files"][relative]["sha256"]:
            raise ValueError(f"Native source changed: {relative}")
        inputs[str(path)] = sha256(path)
    samples = []
    with (root / base["train_csv"]).open() as stream:
        reader = csv.DictReader(stream)
        for index in range(2):
            row = next(reader)
            path = (root / row["skel_path"]).resolve()
            digest = sha256(path)
            inputs[str(path)] = digest
            samples.append({"row_index": index, "skeleton": str(path), "sha256": digest,
                            "label": int(row["label"])})
        train_examples = 2 + sum(1 for _ in reader)
    source_paths = sorted((root / "src").rglob("*.py"))
    source_paths += [root / "scripts" / p for p in
                     ("run_graph_readiness.py", "run_gru_pilot.py", "prepare_frozen_batch.py")]
    source_digests = {str(p): sha256(p) for p in source_paths}
    bundle.mkdir(parents=True, exist_ok=False)
    write_json(bundle / "mediapipe_holistic_543_connected_v2.json", graph)
    for name, config in configs.items():
        path = bundle / "configs" / f"{name}.yaml"
        path.parent.mkdir(exist_ok=True)
        with path.open("x") as stream:
            yaml.safe_dump(config, stream, sort_keys=False)
    for source in source_paths:
        relative = source.relative_to(root)
        target = bundle / "runtime" / (relative if relative.parts[0] == "src" else Path(relative.name))
        target.parent.mkdir(parents=True, exist_ok=True)
        fresh(target)
        shutil.copyfile(source, target)
        if sha256(target) != source_digests[str(source)] or sha256(source) != source_digests[str(source)]:
            raise ValueError(f"Source changed during freeze: {source}")
    design = {
        "scope": "Full543 development execution and early gate movement only; no convergence/scientific acceptance",
        "phase_stops": STOPS, "scheduler_horizon": 10000, "lr_warmup": 500,
        "stop_mechanism": "on_train_batch_end sets trainer.should_stop; max_steps is never shortened",
        "l0_ramp": 5000, "l0_end_weight": 2.0, "last_applied_l0_weight_at_selector_stop": .8188,
        "full_strength_regularization_tested": False, "diagnostic_steps": SNAPSHOTS,
        "diagnostic_gradient_mode": "Fixed two TRAIN rows; model and gates eval, FP32, deterministic; no optimizer update",
        "training_gate_mode": "Stochastic shared hard-concrete sample, fixed beta 2/3",
        "resources": {"gpu": "one A100, prior timing evidence on 80GB", "maximum_walltime_hours": 2,
                      "requeue": False, "batch_fallback": False},
        "early_memory_gate": "At least two successful AdamW updates and completed full B64 batches by step8, each condition; OOM stops, no fallback",
        "batch_contract": {"nominal_actual_batch": 64, "train_examples": train_examples,
                           "legal_last_batch": train_examples % 64 or 64,
                           "accumulate_grad_batches": 1},
        "fresh_process_per_condition": True, "selector_requires_ungated_pass": True,
        "data_hash_scope": "CSV identities and two fixed TRAIN arrays; not all training/validation array bytes",
        "test_evaluation": False, "gpu_run_performed": False,
        "independent_review": "Required before GPU launch; review.json must bind the final manifest SHA256",
    }
    write_json(bundle / "design.json", design)
    for path, digest in inputs.items():
        if sha256(path) != digest:
            raise ValueError(f"Input changed during preparation: {path}")
    manifest = {"schema_version": 1, "root": str(root), "bundle": str(bundle),
                "output_root": str(output_root), "input_sha256": inputs,
                "frozen_sha256": {str(p.relative_to(bundle)): sha256(p)
                                  for p in sorted(bundle.rglob("*")) if p.is_file()},
                "metric_runtime_sha256": METRIC_SHA, "fixed_train_samples": samples,
                "conditions": {k: {"config": f"configs/{k}.yaml", "stop": v} for k, v in STOPS.items()}}
    write_json(bundle / "manifest.json", manifest)
    return manifest


def verify(bundle, require_review=False):
    bundle = Path(bundle).resolve()
    manifest = json.loads((bundle / "manifest.json").read_text())
    if manifest["bundle"] != str(bundle) or manifest["metric_runtime_sha256"] != METRIC_SHA:
        raise ValueError("Moved bundle or wrong metric runtime")
    for path, digest in manifest["input_sha256"].items():
        if sha256(path) != digest:
            raise ValueError(f"Input changed: {path}")
    for relative, digest in manifest["frozen_sha256"].items():
        if sha256(bundle / relative) != digest:
            raise ValueError(f"Frozen artifact changed: {relative}")
    if sha256(bundle / "runtime/src/models/lightning_asl.py") != METRIC_SHA:
        raise ValueError("Frozen metric runtime changed")
    if manifest["conditions"] != {k: {"config": f"configs/{k}.yaml", "stop": v} for k, v in STOPS.items()}:
        raise ValueError("Unexpected condition/stopping protocol")
    if require_review:
        review = json.loads((bundle / "review.json").read_text())
        if (review.get("status") != "accepted_for_development_readiness"
                or review.get("manifest_sha256") != sha256(bundle / "manifest.json")
                or not review.get("reviewer") or review.get("conditions") != list(STOPS)):
            raise ValueError("Independent review must accept this exact frozen manifest and both conditions")
    return manifest


def check_batch(shape, batch_idx, dataset_size):
    expected = min(64, dataset_size - batch_idx * 64)
    if tuple(shape) != (expected, 16, 543, 2) or not 1 <= expected <= 64:
        raise RuntimeError(f"Unexpected real batch {tuple(shape)}, expected {(expected, 16, 543, 2)}; no fallback")


def optimizer_membership(model, optimizer, selector):
    expected = {id(p): name for name, p in model.named_parameters() if p.requires_grad}
    actual = [id(p) for group in optimizer.param_groups for p in group["params"]]
    if len(actual) != len(set(actual)) or set(actual) != set(expected):
        raise RuntimeError("Optimizer must contain every trainable parameter exactly once")
    if optimizer.__class__.__name__ != "AdamW":
        raise RuntimeError("Expected AdamW")
    if selector:
        gate = model.joint_pruning.joint_logits
        group, = [g for g in optimizer.param_groups if any(p is gate for p in g["params"])]
        if len(group["params"]) != 1 or group["weight_decay"] != 0.:
            raise RuntimeError("Gate needs its own zero-weight-decay parameter group")
    if any(g.get("initial_lr") != .001 for g in optimizer.param_groups):
        raise RuntimeError("Expected .001 base LR for every parameter group")
    return {"parameters": sum(p.numel() for p in model.parameters()),
            "parameter_tensors": len(actual), "exactly_once": True,
            "adaptive_A_tensors": sum(name.endswith(".A") for name in expected.values())}


def nonfinite_gradients(model):
    """One host synchronization on the normal path, preserving named failures."""
    import torch
    checks = [(name, torch.isfinite(parameter.grad).all())
              for name, parameter in model.named_parameters() if parameter.grad is not None]
    if not checks or torch.stack([check for _, check in checks]).all().item():
        return []
    return [name for name, check in checks if not check.item()]


@contextmanager
def evaluation(model):
    modes = [(m, m.training) for m in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for module, mode in modes:
            module.training = mode


def gate_evidence(model, values, labels, step):
    import torch
    from models.joint_pruning import l0_penalty
    gate = model.joint_pruning.joint_logits
    devices = [values.device.index] if values.is_cuda else []
    with evaluation(model), torch.random.fork_rng(devices=devices), torch.enable_grad(), \
            torch.autocast(device_type=values.device.type, enabled=False):
        ce = model.loss_fn(model(skeleton_keypoints=values.float()), labels)
        ce_grad, = torch.autograd.grad(ce, gate)
        coefficient = 2. * min(step / 5000., 1.)
        penalty = l0_penalty(model.joint_pruning, weight=coefficient, normalize=True)
        l0_grad, = torch.autograd.grad(penalty, gate)
        for value in (gate, ce_grad, l0_grad, ce, penalty):
            if not torch.isfinite(value).all():
                raise RuntimeError("Nonfinite deterministic gate diagnostic")
        if ce_grad.norm().item() == 0:
            raise RuntimeError("Fixed TRAIN CE does not reach gate logits")
        return {"step": step, "mode": "deterministic_eval_FP32_unscaled_autograd_no_update",
                "joint_logits": gate.detach().cpu().tolist(),
                "open_probs": model.joint_pruning.get_open_probs().detach().cpu().tolist(),
                "ce": ce.item(), "ce_gradient": ce_grad.detach().cpu().tolist(),
                "ce_gradient_l2": ce_grad.norm().item(), "l0_weight": coefficient,
                "l0": penalty.item(), "l0_gradient": l0_grad.detach().cpu().tolist(),
                "l0_gradient_l2": l0_grad.norm().item()}


def gate_endpoints(model, values):
    import torch
    gate = model.joint_pruning.joint_logits
    original = gate.detach().clone()
    encoder = model.skel_encoder_module
    with evaluation(model), torch.no_grad():
        try:
            gate.fill_(100.)
            opened = encoder.forward_with_joint_pruning(values, model.joint_pruning,
                                                       location="post_input_normalization")
            direct = encoder(values)
            torch.testing.assert_close(opened, direct, rtol=1e-5, atol=1e-6)
            gate.fill_(-100.)
            closed = encoder.forward_with_joint_pruning(values, model.joint_pruning,
                                                       location="post_input_normalization")
            perturbed = encoder.forward_with_joint_pruning(values * 1.7 + .25, model.joint_pruning,
                                                          location="post_input_normalization")
            torch.testing.assert_close(closed, perturbed, rtol=0., atol=0.)
            return {"mode": "eval", "all_open_max_abs_error": (opened-direct).abs().max().item(),
                    "all_closed_input_invariance_max_abs_error": (closed-perturbed).abs().max().item()}
        finally:
            gate.copy_(original)


def reload_agreement(model, config, checkpoint, values):
    """Fresh instance, real state-dict/protocol load, same-device eval comparison."""
    import torch
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    with evaluation(model), torch.no_grad():
        expected = model(skeleton_keypoints=values).detach()
        restored = type(model)(deepcopy(config)).to(values.device).eval()
        restored.on_load_checkpoint(saved)
        restored.load_state_dict(saved["state_dict"], strict=True)
        actual = restored(skeleton_keypoints=values)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        return (actual-expected).abs().max().item()


def diagnostics_callback(bundle, condition, manifest, config):
    import torch
    from lightning.pytorch.callbacks import Callback
    helper = load_module("graph_readiness_overflow", bundle / "runtime/run_gru_pilot.py")
    stop = STOPS[condition]
    selector = condition == "selector"

    class Diagnostics(Callback):
        def on_train_start(self, trainer, model):
            loader = trainer.train_dataloader
            if (loader.batch_size != 64 or trainer.accumulate_grad_batches != 1
                    or trainer.num_devices != 1 or trainer.max_steps != 10000
                    or len(loader.dataset) != json.loads((bundle / "design.json").read_text())["batch_contract"]["train_examples"]):
                raise RuntimeError("Loader/device/horizon differs from frozen readiness design")
            self.size = len(loader.dataset)
            self.membership = optimizer_membership(model, trainer.optimizers[0], selector)
            self.overflow = helper.OverflowGuard(getattr(trainer.precision_plugin, "scaler", None))
            self.initial_head = next(model.classifier.parameters()).detach().clone()
            self.gate_rows, self.windows, self.batch_sizes = [], [], Counter()
            self.gradient_checks = 0
            self.initial_gate = model.joint_pruning.joint_logits.detach().clone() if selector else None
            samples = [loader.dataset[row["row_index"]] for row in manifest["fixed_train_samples"]]
            self.values = torch.stack([row["skeleton_keypoints"] for row in samples]).to(model.device)
            self.labels = torch.stack([torch.as_tensor(row["labels"]) for row in samples]).long().to(model.device)
            if self.values.shape != (2, 16, 543, 2) or self.labels.tolist() != [r["label"] for r in manifest["fixed_train_samples"]]:
                raise RuntimeError("Fixed original TRAIN dataset sample disagrees with manifest")
            if selector:
                self.endpoints = gate_endpoints(model, self.values)
                self.snapshot(model, 0)
            self.start_window()

        def start_window(self):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            self.window_start = time.monotonic()
            self.window_steps = 0
            self.window_examples = 0

        def snapshot(self, model, step):
            evidence = gate_evidence(model, self.values, self.labels, step)
            write_json(bundle / "state" / f"{condition}.gates_{step}.json", evidence)
            self.gate_rows.append(evidence)

        def on_train_batch_start(self, trainer, model, batch, batch_idx):
            values = batch["skeleton_keypoints"]
            check_batch(values.shape, batch_idx, self.size)
            if not torch.isfinite(values).all():
                raise RuntimeError("Nonfinite real TRAIN batch")
            self.batch_sizes[values.shape[0]] += 1
            self.window_examples += values.shape[0]

        def on_before_optimizer_step(self, trainer, model, optimizer):
            if self.overflow.check(trainer.global_step, nonfinite_gradients(model)):
                self.gradient_checks += 1

        def on_train_batch_end(self, trainer, model, outputs, batch, batch_idx):
            self.overflow.confirm()
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs
            if not torch.isfinite(loss).all():
                raise RuntimeError("Nonfinite training loss")
            step = int(trainer.global_step)
            self.window_steps += 1
            if step in (8, 32, 500, 1024, 2048):
                torch.cuda.synchronize()
                elapsed = time.monotonic() - self.window_start
                optimizer = trainer.optimizers[0]
                updates = [int(s["step"].item()) for s in optimizer.state.values() if "step" in s]
                if not updates or min(updates) < 2:
                    raise RuntimeError("Early memory probe did not materialize successful AdamW updates")
                window = {"step": step, "seconds": elapsed, "steps": self.window_steps,
                          "steps_per_second": self.window_steps / elapsed,
                          "examples_per_second": self.window_examples / elapsed,
                          "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                          "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                          "adam_update_steps_min_max": [min(updates), max(updates)],
                          "lr": [g["lr"] for g in optimizer.param_groups],
                          "includes_validation_and_checkpoint_time": True}
                self.windows.append(window)
                write_json(bundle / "state" / f"{condition}.memory_{step}.json", window)
                if selector and step in SNAPSHOTS:
                    self.snapshot(model, step)
                self.start_window()
            if step >= stop:
                if step != stop:
                    raise RuntimeError("Readiness stop overshot")
                trainer.should_stop = True

        def on_train_end(self, trainer, model):
            if int(trainer.global_step) != stop or self.gradient_checks < 2:
                raise RuntimeError("Readiness stopped before its prescribed budget")
            if torch.equal(self.initial_head, next(model.classifier.parameters())):
                raise RuntimeError("Classifier never moved")
            optimizer = trainer.optimizers[0]
            if any(not torch.isfinite(p).all() for p in model.parameters()):
                raise RuntimeError("Nonfinite final parameters")
            if any(not torch.isfinite(v).all() for s in optimizer.state.values()
                   for v in s.values() if isinstance(v, torch.Tensor)):
                raise RuntimeError("Nonfinite final AdamW state")
            report = {"condition": condition, "stop": stop, "scheduler_horizon": config["max_steps"],
                      "warmup_steps": config["warmup_steps"], "optimizer_membership": self.membership,
                      "windows": self.windows, "actual_batch_sizes": dict(self.batch_sizes),
                      "amp_skip_events": self.overflow.events,
                      "finite_gradient_checks": self.gradient_checks,
                      "device": torch.cuda.get_device_name(),
                      "device_total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
                      "selection_protocol": model._landmark_selection_protocol(),
                      "test_evaluation": False, "full_strength_regularization_tested": False}
            if selector:
                delta = model.joint_pruning.joint_logits.detach() - self.initial_gate
                if not torch.isfinite(delta).all() or delta.abs().max().item() <= 1e-5:
                    raise RuntimeError("Gate movement did not exceed numerical jitter")
                report.update(gate_update_l2=delta.norm().item(), gate_update_max_abs=delta.abs().max().item(),
                              gate_endpoints=self.endpoints, gate_snapshot_steps=[r["step"] for r in self.gate_rows],
                              last_applied_l0_weight=2. * (stop-1) / 5000.)
            checkpoint = Path(config["save"]) / "checkpoints/readiness_stop.ckpt"
            fresh(checkpoint)
            trainer.save_checkpoint(str(checkpoint))
            report["reload_max_abs_error"] = reload_agreement(model, config, checkpoint, self.values)
            report.update(checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint))
            self.report = report

    return Diagnostics()


def run(bundle, condition):
    bundle = Path(bundle).resolve()
    manifest = verify(bundle, require_review=True)
    if Path(__file__).resolve() != bundle / "runtime/run_graph_readiness.py":
        raise ValueError("Run only the exact frozen runner, in a fresh isolated process")
    if not sys.flags.isolated:
        raise ValueError("Run frozen readiness with python -I -B (isolated imports)")
    if any(name == "train" or name == "models" or name.startswith("models.") for name in sys.modules):
        raise RuntimeError("Refusing ambient training/model modules")
    root = Path(manifest["root"])
    os.chdir(root)
    config_path = bundle / manifest["conditions"][condition]["config"]
    raw = yaml.safe_load(config_path.read_text())
    fresh(raw["save"])
    manifest_digest = sha256(bundle / "manifest.json")
    review_digest = sha256(bundle / "review.json")
    baseline_digest = None
    if condition == "selector":
        baseline = json.loads((bundle / "state/ungated.passed.json").read_text())
        if (baseline.get("manifest_sha256") != sha256(bundle / "manifest.json") or baseline.get("stop") != 32
                or baseline.get("condition") != "ungated"
                or baseline.get("status") != "passed_for_development_readiness_only"):
            raise ValueError("Selector requires this bundle's completed ungated memory check")
        baseline_digest = sha256(bundle / "state/ungated.passed.json")
    write_json(bundle / "state" / f"{condition}.started.json",
               {"manifest_sha256": manifest_digest, "baseline_pass_sha256": baseline_digest,
                "review_sha256": review_digest, "slurm_job_id": os.getenv("SLURM_JOB_ID"),
                "condition": condition, "test_evaluation": False})
    try:
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        sys.path.insert(0, str(bundle / "runtime/src"))
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Readiness requires exactly one visible GPU; no CPU/batch fallback")
        import train as runtime
        if Path(runtime.__file__).resolve() != bundle / "runtime/src/train.py":
            raise RuntimeError("Wrong training runtime")
        config = runtime.read_config(str(config_path))
        callback = diagnostics_callback(bundle, condition, manifest, config)
        runtime.train(config, additional_callbacks=[callback])
        verify(bundle, require_review=True)
        if sha256(bundle / "manifest.json") != manifest_digest or sha256(bundle / "review.json") != review_digest:
            raise ValueError("Manifest/review changed during readiness")
        report = dict(callback.report, status="passed_for_development_readiness_only",
                      manifest_sha256=manifest_digest, review_sha256=review_digest)
        write_json(bundle / "state" / f"{condition}.passed.json", report)
        return report
    except BaseException as error:
        write_json(bundle / "state" / f"{condition}.failed.json",
                   {"exception": type(error).__name__, "message": str(error),
                    "oom_fallback": False, "test_evaluation": False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    child = commands.add_parser("prepare")
    child.add_argument("--bundle", type=Path, required=True)
    child.add_argument("--output-root", type=Path, required=True)
    for name in ("verify", "run"):
        child = commands.add_parser(name)
        child.add_argument("--bundle", type=Path, required=True)
        if name == "run":
            child.add_argument("--condition", choices=STOPS, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.bundle, args.output_root)
        print(json.dumps({"status": "prepared_awaiting_independent_review", "gpu_run_performed": False,
                          "manifest_sha256": sha256(args.bundle / "manifest.json")}))
    elif args.command == "verify":
        verify(args.bundle)
        print(json.dumps({"status": "hashes_verified_only", "launch_approved": False}))
    else:
        report = run(args.bundle, args.condition)
        print(json.dumps({"status": report["status"], "stop": report["stop"]}))


if __name__ == "__main__":
    main()
