"""Re-score retained validation checkpoints with per-example accuracy.

Historical runtimes logged validation accuracy with Lightning's batch_size set
to the configured batch size, so the epoch score is an unweighted mean of
mini-batch accuracies and a short final batch counts as a full one. With batch
64 that affects GSL (2330 = 36*64 + 26) and AUTSL (4418 = 69*64 + 2); ASL
Citizen (10304 = 161*64) is exact. Checkpoint retention (top-k) and the
original TEST choice used that legacy score.

User decision, December 3 2026: re-score correctly, no retraining. Rule, fixed
before any re-scoring output existed:
  * candidates are a run's retained '*-val_acc=*.ckpt' files, the same set the
    original TEST rule chose from;
  * validation is rerun with the run's own frozen runtime and training config
    at 16-mixed precision; the legacy mini-batch mean recomputed from the new
    predictions must reproduce each filename's logged val_acc (fidelity);
  * pick the highest per-example validation accuracy; on a tie keep the
    originally tested checkpoint if tied, otherwise the earliest step;
  * report a diagnostic bound for discarded epochs using the relation
    t = L + c (L - y), c = (B - r) / N. This is not all-epochs rescoring.
Scalar agreement does not establish prediction identity: weighted errors can
cancel. A scalar mismatch remains unresolved; a minimum consistent flip count
is diagnostic, never an upper bound or an acceptance certificate. Fresh
per-example scores still compare the retained candidates.

Schema 2 adds explicit decision status and full inference pins for future TEST
plans. Legacy manifests remain readable for validation audits, with limited
provenance identified explicitly. They are never upgraded in place. Strict
selection requires schema-2 evidence, including separately audited original
TEST receipts for unchanged picks. selection_metadata() checks bindings without
opening outcome artifacts; selection() additionally hashes those artifacts and
must only be called after the applicable outcome-opening gate.
This is a forward-only provenance change. Missing historical pins do not prove
that old TEST outputs are wrong and do not call for retraining. A separately
reviewed repeat-validation count audit can investigate scalar mismatches; this
helper does not launch such an audit or resolve an exception by assumption.

Subcommands:
  plan       CPU: enumerate affected runs, hash configs/runtimes, write tasks
  run        GPU: evaluate the runs of one task; results are written exclusively
  summarize  CPU: verify fidelity, apply the rule, write the decisions
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys


ROOT = Path(__file__).resolve().parents[1]
AFFECTED = ("gsl", "autsl")
FIDELITY_TOLERANCE = 2e-6
SCHEMA_VERSION = 2
FULL_PINS = "full-inference-v2"
LEGACY_PINS = "legacy-limited-inputs-v1"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def write_new(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(text)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def object_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def runtime_hashes(runtime):
    """Pin the complete source tree, excluding interpreter-generated caches."""
    runtime = Path(runtime)
    files = [p for p in runtime.rglob("*")
             if "__pycache__" not in p.parts and p.suffix != ".pyc"]
    require(not any(p.is_symlink() for p in files), "Runtime symlinks are not supported")
    hashes = {str(p.relative_to(runtime)): sha256(p) for p in sorted(files) if p.is_file()}
    require("train.py" in hashes, f"Missing runtime train.py: {runtime}")
    return hashes


def inference_hashes(config, root, *, testing=False):
    keys = ("train_csv", "class_id_csv", "test_csv" if testing else "val_csv")
    require(all(config.get(k) for k in keys), "Missing inference split/label input")
    paths = [config[k] for k in keys]
    if config.get("joint_indices_file"):
        paths.append(config["joint_indices_file"])
    return {str(p): sha256(Path(root) / p) for p in paths}


def parse_checkpoint(name):
    """'epoch=E-step=S-val_loss=V-val_acc=A.ckpt' -> (E, S, A)."""
    stem = name[:-len(".ckpt")]
    fields = dict(part.split("=", 1) for part in stem.split("-") if "=" in part)
    return int(fields["epoch"]), int(fields["step"]), float(fields["val_acc"])


def candidates(save):
    folder = Path(save) / "checkpoints"
    names = sorted(p.name for p in folder.glob("*-val_acc=*.ckpt"))
    return sorted(names, key=lambda n: parse_checkpoint(n)[1])


def legacy_pick(names):
    """The original rule: strict '>' over os.listdir order (train.py TEST)."""
    best, pick = None, None
    for name in names:
        value = parse_checkpoint(name)[2]
        if best is None or value > best:
            best, pick = value, name
    return pick


def tested_checkpoint(save):
    folder = Path(save) / "predictions"
    found = sorted(p.name[:-len(".predictions.csv")] for p in folder.glob("*.predictions.csv"))
    return found[0] if len(found) == 1 else None


# ── run inventory ──────────────────────────────────────────────────────────

def inventory(root=ROOT):
    """Every current-revision GSL/AUTSL run whose TEST used a legacy-selected checkpoint."""
    root = Path(root)
    runs = []

    def add(batch, corpus, name, runtime, config, save, tested, note=None):
        runs.append({"id": f"{batch}__{corpus}__{name}", "batch": batch, "corpus": corpus,
                     "name": name, "runtime_src": str(runtime), "config": str(config),
                     "save": str(save), "tested_checkpoint": tested, "note": note})

    for batch in ("alloc_k10_20261202", "tf_controls_20261203", "gru_stage2_v2_20261203"):
        manifest = json.loads((root / "analysis" / batch / "manifest.json").read_text())
        for run in manifest["runs"]:
            if run["corpus"] not in AFFECTED:
                continue
            name = run.get("name") or Path(run["config"]).stem
            if run.get("mode") == "test":
                # Full-input references were trained in their own pilot bundle.
                save = Path(run["save"])
                bundle = root / "analysis" / save.parent.name
                config = bundle / "configs" / "train_baseline.yaml"
                add(batch, run["corpus"], name, bundle.relative_to(root) / "runtime" / "src",
                    config.relative_to(root), save, tested_checkpoint(save),
                    note=f"TEST-only reference; trained in {bundle.name}")
            else:
                add(batch, run["corpus"], name, Path("analysis") / batch / "runtime" / "src",
                    run["config"], run["save"], tested_checkpoint(run["save"]))
    recovery = root / "analysis/gru_stage2_autsl_test_recovery_20261203_v2"
    manifest = json.loads((recovery / "manifest.json").read_text())
    original = json.loads((root / "analysis/gru_stage2_20261203/manifest.json").read_text())
    configs = {(r["corpus"], r["name"]): r for r in original["runs"]}
    for index, run in enumerate(manifest["runs"]):
        completed = json.loads((recovery / "state" / f"{index}.completed.json").read_text())
        if Path(completed["predictions"]).parent.parent.name != run["name"]:
            raise ValueError(f"Recovery receipt {index} does not belong to {run['name']}")
        tested = Path(completed["predictions"]).name[:-len(".predictions.csv")]
        source = configs[("autsl", run["name"])]
        add("gru_stage2_20261203", "autsl", run["name"], "analysis/gru_stage2_20261203/runtime/src",
            source["config"], source["save"], tested,
            note="Trained in gru_stage2_20261203; TEST recovered by 15976222")
    return runs


HISTORICAL_RUNTIME = "analysis/alloc_k10_20261202/runtime/src"


def inventory_historical(root=ROOT):
    """The paper's historical Transformer stage-2 runs (configs/stage2_hc), GSL/AUTSL.

    They are all BERT, num_frames video_mae (16), save_top_k 10, test_checkpoint
    null. The December 2 loader fix does not change 16-frame inputs, so the
    allocation batch's frozen runtime evaluates them; the fidelity check (legacy
    score reproduced from fresh predictions) is the arbiter for every checkpoint.
    """
    import yaml
    root = Path(root)
    runs = []
    for corpus in AFFECTED:
        for path in sorted((root / "configs/stage2_hc" / corpus).glob("*.yaml")):
            config = yaml.safe_load(path.read_text())
            save = config["save"]
            runs.append({"id": f"stage2_hc__{corpus}__{path.stem}", "batch": "stage2_hc", "corpus": corpus,
                         "name": path.stem, "runtime_src": HISTORICAL_RUNTIME,
                         "config": str(path.relative_to(root)), "save": save,
                         "tested_checkpoint": tested_checkpoint(save),
                         "note": "Historical Transformer stage 2 reported in the paper"})
    return runs


def plan(out, root=ROOT, per_task=4, scope="current"):
    root, out = Path(root), Path(out)
    if out.exists():
        raise FileExistsError(f"Refusing to reuse {out}")
    import yaml
    entries = []
    runs = inventory(root) if scope == "current" else inventory_historical(root)
    for run in runs:
        names = candidates(run["save"])
        if not names:
            raise ValueError(f"No retained validation checkpoints: {run['save']}")
        if run["tested_checkpoint"] is None:
            raise ValueError(f"Cannot identify the tested checkpoint: {run['save']}")
        if run["tested_checkpoint"] not in names:
            raise ValueError(f"Tested checkpoint is not a retained candidate: {run['id']}")
        if legacy_pick(os_listdir_order(run["save"], names)) != run["tested_checkpoint"]:
            raise ValueError(f"Legacy rule does not reproduce the tested checkpoint: {run['id']}")
        config = yaml.safe_load((root / run["config"]).read_text())
        if str(config.get("save")) != str(run["save"]):
            raise ValueError(f"Config save path disagrees with the run: {run['id']}")
        runtime = root / run["runtime_src"]
        metrics = sorted(str(p) for p in Path(run["save"]).glob("logs/lightning_logs/version_*/metrics.csv"))
        entries.append({**run, "candidates": names, "pinning_profile": FULL_PINS,
                        "checkpoint_sha256": {name: sha256(Path(run["save"]) / "checkpoints" / name)
                                              for name in names},
                        "input_sha256": inference_hashes(config, root),
                        "config_sha256": sha256(root / run["config"]),
                        "runtime_sha256": runtime_hashes(runtime),
                        "val_csv": config["val_csv"], "val_csv_sha256": sha256(root / config["val_csv"]),
                        "joint_indices_sha256": sha256(root / config["joint_indices_file"])
                        if config.get("joint_indices_file") else None,
                        "metrics_csv": metrics})
    entries.sort(key=lambda e: (e["runtime_src"], e["id"]))
    tasks, current = [], []
    for entry in entries:  # one runtime per task so each process imports one frozen copy
        if current and (len(current) == per_task or current[-1]["runtime_src"] != entry["runtime_src"]):
            tasks.append(current)
            current = []
        current.append(entry)
    if current:
        tasks.append(current)
    out.mkdir(parents=True)
    (out / "runtime").mkdir()
    shutil.copy2(Path(__file__), out / "runtime" / Path(__file__).name)
    manifest = {"schema_version": SCHEMA_VERSION, "pinning_profile": FULL_PINS,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "purpose": "Per-example re-scoring of retained GSL/AUTSL validation checkpoints; no TEST data",
                "scope": scope,
                "rule": __doc__.split("Subcommands:")[0].strip(),
                "runner_sha256": sha256(out / "runtime" / Path(__file__).name),
                "runs": len(entries), "tasks": [[e["id"] for e in task] for task in tasks],
                "entries": entries}
    write_new(out / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    return manifest


def os_listdir_order(save, names):
    """Replay train.py's os.listdir order over the same candidate names."""
    present = os.listdir(Path(save) / "checkpoints")
    return [name for name in present if name in set(names)]


# ── evaluation on GPU ─────────────────────────────────────────────────────

def batch_scores(results):
    """results: list of (correct, size) per mini-batch, in loader order."""
    correct = sum(c for c, _ in results)
    total = sum(n for _, n in results)
    legacy = sum(c / n for c, n in results) / len(results)
    return {"correct": int(correct), "examples": int(total), "per_example": correct / total,
            "legacy_batch_mean": legacy, "batches": len(results),
            "last_batch": {"size": int(results[-1][1]), "correct": int(results[-1][0])}}


def evaluate_entry(entry, root):
    import torch
    root = Path(root)
    runtime = root / entry["runtime_src"]
    for rel, digest in entry["runtime_sha256"].items():
        if sha256(runtime / rel) != digest:
            raise ValueError(f"Frozen runtime changed: {runtime / rel}")
    if entry.get("pinning_profile") == FULL_PINS:
        require(runtime_hashes(runtime) == entry["runtime_sha256"], "Runtime file inventory changed")
        for path, digest in entry["input_sha256"].items():
            require(sha256(root / path) == digest, f"Inference input changed: {path}")
    if sha256(root / entry["config"]) != entry["config_sha256"]:
        raise ValueError(f"Config changed: {entry['config']}")
    if sha256(root / entry["val_csv"]) != entry["val_csv_sha256"]:
        raise ValueError(f"Validation split changed: {entry['val_csv']}")
    if candidates(entry["save"]) != entry["candidates"]:
        raise ValueError(f"Retained checkpoints changed: {entry['save']}")
    sys.path.insert(0, str(runtime))
    import train as runtime_train  # noqa: E402  (the run's own frozen copy)
    from models.lightning_asl import SignClassificationLightning
    from data.asl_dataset import RGBDSkel_Dataset
    from torch.utils.data import DataLoader
    from transformers import VideoMAEImageProcessor
    if not str(Path(runtime_train.__file__).resolve()).startswith(str(runtime.resolve())):
        raise RuntimeError("Imported a train module outside the frozen runtime")
    config = runtime_train.read_config(str(root / entry["config"]))
    if config.get("joint_indices_file") and sha256(root / config["joint_indices_file"]) != entry["joint_indices_sha256"]:
        raise ValueError("Landmark subset changed")
    num_frames = runtime_train._resolve_num_frames(config)
    processor = VideoMAEImageProcessor.from_pretrained("MCG-NJU/videomae-base-finetuned-kinetics")
    dataset = RGBDSkel_Dataset(
        annotations=config["val_csv"], processor=processor, num_frames=num_frames,
        modalities=tuple(config["modalities"]),
        use_tslformer_joints=config.get("use_tslformer_joints", False),
        use_z_coord=config.get("use_z_coord", False),
        selected_joint_indices=config.get("selected_joint_indices", None),
        normalization_scope=config.get("normalization_scope", "global"))
    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=False,
                        **runtime_train._loader_kwargs(config, training=False))
    batches = [batch for batch in loader]  # eval data are deterministic; read once
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    scores = []
    for name in entry["candidates"]:
        path = Path(entry["save"]) / "checkpoints" / name
        before = sha256(path)
        if entry.get("pinning_profile") == FULL_PINS:
            require(before == entry["checkpoint_sha256"][name], f"Checkpoint changed: {path}")
        model = SignClassificationLightning.load_from_checkpoint(str(path), config=config,
                                                                 map_location="cpu").to(device).eval()
        results = []
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
            for index, batch in enumerate(batches):
                moved = {k: (v.to(device, non_blocking=True) if hasattr(v, "to") else v) for k, v in batch.items()}
                logits, labels = model.predict_step(moved, index)
                predictions = torch.argmax(logits.float(), dim=1)
                results.append((int((predictions == labels).sum().item()), int(labels.numel())))
        epoch, step, logged = parse_checkpoint(name)
        require(sha256(path) == before, f"Checkpoint changed during evaluation: {path}")
        scores.append({"checkpoint": name, "sha256": before, "epoch": epoch, "step": step,
                       "legacy_logged": logged, **batch_scores(results)})
        del model
        torch.cuda.empty_cache()
    sys.path.remove(str(runtime))
    return {"id": entry["id"], "completed_utc": datetime.now(timezone.utc).isoformat(),
            "job": os.environ.get("SLURM_JOB_ID"), "array_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "node": platform.node(), "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__, "examples_in_split": len(dataset), "batch_size": config["batch_size"],
            "scores": scores, "test_data_read": False}


def run_task(out, task, root=None):
    out = Path(out)
    root = Path.cwd() if root is None else Path(root)
    manifest = json.loads((out / "manifest.json").read_text())
    if sha256(out / "runtime" / Path(__file__).name) != manifest["runner_sha256"]:
        raise ValueError("Frozen re-scoring runner changed")
    entries = {e["id"]: e for e in manifest["entries"]}
    for run_id in manifest["tasks"][task]:
        target = out / "results" / f"{run_id}.json"
        if target.exists():
            raise FileExistsError(f"Result already exists: {target}")
        # Each runtime is imported once per process; tasks never mix runtimes.
        result = evaluate_entry(entries[run_id], root)
        write_new(target, json.dumps(result, indent=2) + "\n")
        print(json.dumps({"id": run_id, "candidates": len(result["scores"])}), flush=True)


# ── decisions ─────────────────────────────────────────────────────────────

def correction_factor(examples, batch_size):
    remainder = examples % batch_size
    return 0.0 if remainder == 0 else (batch_size - remainder) / examples


def logged_validations(paths):
    points = []
    for path in paths:
        with open(path, newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("val_acc_epoch"):
                    points.append((int(row["step"]), float(row["val_acc_epoch"])))
    return points


def implied_flips(score, batch_size, examples):
    """Minimum consistent correctness flips, not a bound on actual prediction changes.

    Zero means scalar agreement only. Opposing changes, including changes between
    two wrong classes, are invisible to this diagnostic. None means no consistent
    integer correction within tolerance; it does not certify a maximum either.
    """
    error = score["legacy_batch_mean"] - score["legacy_logged"]
    if abs(error) <= FIDELITY_TOLERANCE:
        return 0
    batches, remainder = score["batches"], examples % batch_size or batch_size
    target = error * batches
    tolerance = FIDELITY_TOLERANCE * batches * batch_size
    full_examples = examples - remainder
    best = None
    for last in range(-remainder, remainder + 1):
        center = (target - last / remainder) * batch_size
        low = max(-full_examples, math.ceil(center - tolerance))
        high = min(full_examples, math.floor(center + tolerance))
        if low <= high:
            full = min(max(0, low), high)
            count = abs(full) + abs(last)
            best = count if best is None else min(best, count)
    return best


def choose(scores, tested):
    best = max(s["correct"] for s in scores)
    tied = [s for s in scores if s["correct"] == best]
    return next((s for s in tied if s["checkpoint"] == tested), min(tied, key=lambda s: s["step"])), tied


def decide(entry, result):
    scores = result["scores"]
    fidelity = max(abs(s["legacy_batch_mean"] - s["legacy_logged"]) for s in scores)
    flips = {s["checkpoint"]: implied_flips(s, result["batch_size"], result["examples_in_split"]) for s in scores}
    tested = entry["tested_checkpoint"]
    pick, tied = choose(scores, tested)
    exact = fidelity <= FIDELITY_TOLERANCE
    factor = correction_factor(result["examples_in_split"], result["batch_size"])
    retained = {(s["step"] - 1, round(s["legacy_logged"], 6)) for s in scores}
    others = [(step, value) for step, value in logged_validations(entry["metrics_csv"])
              if (step, round(value, 6)) not in retained]
    bound = max((min(1.0, value * (1 + factor)) for _, value in others), default=0.0)
    return {"id": entry["id"], "batch": entry["batch"], "corpus": entry["corpus"], "name": entry["name"],
            "save": entry["save"], "config": entry["config"], "runtime_src": entry["runtime_src"],
            "tested_checkpoint": tested, "selected_checkpoint": pick["checkpoint"],
            "selected_sha256": pick["sha256"], "changed": pick["checkpoint"] != tested,
            "tested_per_example": next(s["per_example"] for s in scores if s["checkpoint"] == tested),
            "selected_per_example": pick["per_example"], "ties_at_best": len(tied),
            "max_fidelity_error": fidelity, "scalar_fidelity_exact": exact,
            "fidelity_status": "scalar_agreement" if exact else "unresolved_scalar_mismatch",
            "decision_status": "ready" if exact else "unresolved_fidelity",
            "minimum_consistent_flips": {s["checkpoint"]: flips[s["checkpoint"]] for s in scores
                                         if abs(s["legacy_batch_mean"] - s["legacy_logged"]) > FIDELITY_TOLERANCE},
            "prediction_identity_established": False,
            "fidelity_ok": exact,
            "certificate": {"non_retained_validations": len(others),
                            "max_possible_per_example": bound,
                            "logged_bound_below_fresh_pick": bool(entry["metrics_csv"]) and bound < pick["per_example"] - 1e-9,
                            "certified_best_of_all_logged": False,
                            "status": "diagnostic_only_not_all_epochs_rescoring",
                            "factor": factor}}


def summarize(out):
    out = Path(out)
    manifest = json.loads((out / "manifest.json").read_text())
    decisions, missing = [], []
    for entry in manifest["entries"]:
        path = out / "results" / f"{entry['id']}.json"
        if not path.exists():
            missing.append(entry["id"])
            continue
        result = json.loads(path.read_text())
        require(result["id"] == entry["id"], "Result ID disagrees with the plan")
        if [s["checkpoint"] for s in result["scores"]] != entry["candidates"]:
            raise ValueError(f"Result candidates disagree with the plan: {entry['id']}")
        decisions.append(dict(decide(entry, result), result_sha256=sha256(path)))
    summary = {"schema_version": SCHEMA_VERSION,
               "source_manifest_sha256": sha256(out / "manifest.json"),
               "source_pinning_profile": manifest.get("pinning_profile", LEGACY_PINS),
               "created_utc": datetime.now(timezone.utc).isoformat(), "runs_planned": len(manifest["entries"]),
               "summarizer_sha256": sha256(Path(__file__)),
               "fidelity_rule": "Scalar agreement within 2e-6 only; no prediction-identity or flip upper bound. "
                                "Scalar mismatches are unresolved pending a separate validation-count audit.",
               "runs_scored": len(decisions), "missing": missing,
               "fidelity_failures": [d["id"] for d in decisions if not d["fidelity_ok"]],
               "unresolved_fidelity": [d["id"] for d in decisions if not d["fidelity_ok"]],
               "changed": [d["id"] for d in decisions if d["changed"]],
               "uncertified": [d["id"] for d in decisions if not d["certificate"]["certified_best_of_all_logged"]],
               "test_data_read": False, "decisions": decisions}
    name = "decisions.json" if not missing else "decisions_partial.json"
    target = out / name
    write_new(target, json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


# ── TEST-only evaluation of changed picks ─────────────────────────────────

RECOVERY = "analysis/gru_stage2_autsl_test_recovery_20261203_v2"


def original_predictions(decision, root=ROOT):
    """Where the existing TEST predictions of a run's originally tested checkpoint live."""
    root = Path(root)
    if decision["batch"] == "gru_stage2_20261203":
        manifest = json.loads((root / RECOVERY / "manifest.json").read_text())
        index = [r["name"] for r in manifest["runs"]].index(decision["name"])
        return json.loads((root / RECOVERY / "state" / f"{index}.completed.json").read_text())["predictions"]
    return str(Path(decision["save"]) / "predictions" / f"{decision['tested_checkpoint']}.predictions.csv")


def test_base_config(decision, root=ROOT):
    """The config used for the run's original TEST, whose only changes will be save/test_checkpoint."""
    if decision["batch"] == "gru_stage2_v2_20261203" and decision["name"].startswith("full_seed"):
        return f"configs/acl2027/gru_stage2_v2_20261203/{decision['corpus']}/{decision['name']}.yaml"
    return decision["config"]


def indexed(rows, label):
    result = {row["id"]: row for row in rows}
    require(len(result) == len(rows), f"Duplicate {label} IDs")
    return result


def valid_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def validation_metadata(rescore_dir, required_ids=None):
    """Read legacy or current validation records without accepting a selection.

    Fresh diagnostics do not inherit old flip certificates. This API fingerprints
    the observed metadata, not its historical inputs or any TEST artifacts, and
    can be used before the allocation outcome gate. It never writes a file.
    """
    rescore_dir = Path(rescore_dir)
    manifest_path = rescore_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    require(manifest.get("schema_version", 1) in (1, SCHEMA_VERSION), "Unknown validation manifest schema")
    entries = indexed(manifest["entries"], "planned run")
    requested = set(entries) if required_ids is None else set(required_ids)
    require(bool(requested) and requested <= set(entries), "Unknown/empty required_ids")
    rows = []
    for rid, entry in entries.items():
        if rid not in requested:
            continue
        path = rescore_dir / "results" / f"{rid}.json"
        result = json.loads(path.read_text())
        require(result["id"] == rid and [s["checkpoint"] for s in result["scores"]] == entry["candidates"],
                f"Validation result identity/candidates disagree: {rid}")
        decision = decide(dict(entry, metrics_csv=[]), result)
        decision.pop("certificate")  # This audit does not read or certify training histories.
        rows.append(dict(decision, result_sha256=sha256(path)))
    return {"schema_version": SCHEMA_VERSION, "status": "validation_metadata_only_not_accepted",
            "source_pinning_profile": manifest.get("pinning_profile", LEGACY_PINS),
            "source_manifest_sha256": sha256(manifest_path), "historical_input_bindings_verified": False,
            "required_ids": sorted(requested), "test_data_read": False, "decisions": rows}


def validated_decisions(rescore_dir, required_ids=None, root=ROOT):
    """Validate complete schema-2 evidence with explicit decision status.

    Legacy files remain auditable with their frozen helper. No legacy status or
    flip certificate is silently translated into a new acceptance decision.
    This function reads validation evidence only, never TEST artifacts.
    """
    rescore_dir, root = Path(rescore_dir), Path(root)
    summary = json.loads((rescore_dir / "decisions.json").read_text())
    require(summary.get("schema_version") == SCHEMA_VERSION,
            "Legacy/unknown decisions are audit-only; schema-2 decision status is required")
    manifest_path = rescore_dir / "manifest.json"
    require(sha256(manifest_path) == summary["source_manifest_sha256"], "Decision source manifest changed")
    manifest = json.loads(manifest_path.read_text())
    require((manifest.get("schema_version", 1) == 1 and "pinning_profile" not in manifest)
            or (manifest.get("schema_version") == SCHEMA_VERSION and manifest.get("pinning_profile") == FULL_PINS),
            "Unknown/inconsistent source manifest schema and pinning profile")
    entries = indexed(manifest["entries"], "planned run")
    decisions = indexed(summary["decisions"], "decision")
    require(set(decisions) <= set(entries) and len(entries) > 0
            and summary["runs_planned"] == len(entries) and summary["runs_scored"] == len(decisions)
            and set(summary["missing"]) == set(entries) - set(decisions),
            "Incomplete decision coverage")
    requested = set(entries) if required_ids is None else set(required_ids)
    require(bool(requested) and requested <= set(entries), "Unknown/empty required_ids")
    require(requested <= set(decisions), "Incomplete requested decisions")
    require(not requested.intersection(summary["fidelity_failures"])
            and not requested.intersection(summary["unresolved_fidelity"]), "Unresolved fidelity decisions")
    require(summary["source_pinning_profile"] == manifest.get("pinning_profile", LEGACY_PINS),
            "Decision provenance profile disagrees with its source")
    for rid, decision in decisions.items():
        if rid not in requested:
            continue
        entry = entries[rid]
        if manifest.get("schema_version") == SCHEMA_VERSION:
            require(entry.get("pinning_profile") == FULL_PINS, f"Missing full source pins: {rid}")
        require(sha256(root / entry["config"]) == entry["config_sha256"], f"Source config changed: {rid}")
        for rel, digest in entry["runtime_sha256"].items():
            require(sha256(root / entry["runtime_src"] / rel) == digest, f"Source runtime changed: {rid}")
        if entry.get("pinning_profile") == FULL_PINS:
            require(runtime_hashes(root / entry["runtime_src"]) == entry["runtime_sha256"],
                    f"Source runtime inventory changed: {rid}")
        import yaml
        config = yaml.safe_load((root / entry["config"]).read_text())
        if config.get("joint_indices_file"):
            require(sha256(root / config["joint_indices_file"]) == entry["joint_indices_sha256"],
                    f"Source landmark subset changed: {rid}")
        for path, digest in entry.get("input_sha256", {}).items():
            require(sha256(root / path) == digest, f"Source inference input changed: {rid}: {path}")
        require(decision.get("decision_status") == "ready" and decision.get("fidelity_ok") is True
                and decision.get("scalar_fidelity_exact") is True
                and decision.get("fidelity_status") == "scalar_agreement", f"Unresolved fidelity: {rid}")
        path = rescore_dir / "results" / f"{rid}.json"
        require(sha256(path) == decision["result_sha256"], f"Validation result changed: {rid}")
        result = json.loads(path.read_text())
        scores = result["scores"]
        require(result["id"] == rid and [s["checkpoint"] for s in scores] == entry["candidates"],
                f"Validation result identity/candidates disagree: {rid}")
        require(len(set(entry["candidates"])) == len(scores), f"Duplicate candidates: {rid}")
        for score in scores:
            require(score["legacy_logged"] == parse_checkpoint(score["checkpoint"])[2]
                    and score["step"] == parse_checkpoint(score["checkpoint"])[1],
                    f"Checkpoint filename/validation metadata disagree: {rid}")
            require(type(score["correct"]) is int and type(score["examples"]) is int
                    and score["examples"] == result["examples_in_split"] > 0
                    and 0 <= score["correct"] <= score["examples"]
                    and math.isfinite(score["per_example"])
                    and abs(score["per_example"] - score["correct"] / score["examples"]) < 1e-12,
                    f"Invalid validation counts: {rid}")
            require(math.isfinite(score["legacy_batch_mean"]) and math.isfinite(score["legacy_logged"])
                    and abs(score["legacy_batch_mean"] - score["legacy_logged"]) <= FIDELITY_TOLERANCE,
                    f"Unresolved scalar fidelity: {rid}")
            require(valid_digest(score["sha256"]), f"Invalid checkpoint digest: {rid}")
            if "checkpoint_sha256" in entry:
                require(score["sha256"] == entry["checkpoint_sha256"][score["checkpoint"]],
                        f"Checkpoint disagrees with validation plan: {rid}")
        pick, _ = choose(scores, entry["tested_checkpoint"])
        for key in ("batch", "corpus", "name", "save", "config", "runtime_src", "tested_checkpoint"):
            require(decision[key] == entry[key], f"Decision lineage disagrees: {rid}: {key}")
        require(decision["selected_checkpoint"] == pick["checkpoint"]
                and decision["selected_sha256"] == pick["sha256"]
                and decision["selected_per_example"] == pick["per_example"]
                and type(decision["changed"]) is bool
                and decision["changed"] == (pick["checkpoint"] != entry["tested_checkpoint"]),
                f"Decision does not reproduce the retained-candidate rule: {rid}")
    return summary


def test_plan(rescore_dir, out, output_root, root=ROOT):
    import yaml
    root = Path(root).resolve()
    rescore_dir, out, output_root = (Path(p).resolve() for p in (rescore_dir, out, output_root))
    for path in (out, output_root):
        if path.exists():
            raise FileExistsError(f"Refusing to reuse {path}")
    decisions = validated_decisions(rescore_dir, root=root)
    items = []
    for decision in decisions["decisions"]:
        if not decision["changed"]:
            continue
        base_path = test_base_config(decision, root)
        base = yaml.safe_load((root / base_path).read_text())
        if not base.get("test_csv"):
            raise ValueError(f"No TEST split in {base_path}")
        checkpoint = str(Path(decision["save"]) / "checkpoints" / decision["selected_checkpoint"])
        require(sha256(checkpoint) == decision["selected_sha256"], f"Selected checkpoint changed: {checkpoint}")
        save = str(output_root / decision["batch"] / decision["corpus"] / decision["name"])
        config = dict(base, save=save, test_checkpoint=checkpoint)
        changed = sorted(k for k in set(config) | set(base) if config.get(k) != base.get(k) or (k in config) != (k in base))
        if not set(changed) <= {"save", "test_checkpoint"}:
            raise ValueError(f"Unexpected config change for {decision['id']}: {changed}")
        items.append({"id": decision["id"], "base_config": base_path, "base_config_sha256": sha256(root / base_path),
                      "runtime_src": decision["runtime_src"], "save": save, "checkpoint": checkpoint,
                      "runtime_sha256": runtime_hashes(root / decision["runtime_src"]),
                      "input_sha256": inference_hashes(base, root, testing=True),
                      "checkpoint_sha256": decision["selected_sha256"], "test_csv": base["test_csv"],
                      "test_csv_sha256": sha256(root / base["test_csv"]),
                      "original_predictions": original_predictions(decision, root),
                      "config": str((out / "configs" / f"{decision['id']}.yaml").relative_to(root)),
                      "config_text": yaml.safe_dump(config, sort_keys=False)})
    out.mkdir(parents=True)
    (out / "runtime").mkdir()
    shutil.copy2(Path(__file__), out / "runtime" / Path(__file__).name)
    for item in items:
        write_new(root / item["config"], item.pop("config_text"))
        item["config_sha256"] = sha256(root / item["config"])
    manifest = {"schema_version": SCHEMA_VERSION, "pinning_profile": FULL_PINS,
                "source_pinning_profile": decisions["source_pinning_profile"],
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "purpose": "TEST-only evaluation of checkpoints whose per-example validation pick changed",
                "rescore_decisions_sha256": sha256(rescore_dir / "decisions.json"), "rescore_dir": str(rescore_dir),
                "output_root": str(output_root), "runner_sha256": sha256(out / "runtime" / Path(__file__).name),
                "items": items}
    write_new(out / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    return manifest


def test_manifest(out):
    out = Path(out)
    manifest = json.loads((out / "manifest.json").read_text())
    require(manifest.get("schema_version") == SCHEMA_VERSION and manifest.get("pinning_profile") == FULL_PINS,
            "Legacy/unknown TEST plans are audit-only; full schema-2 pins are required")
    if sha256(out / "runtime" / Path(__file__).name) != manifest["runner_sha256"]:
        raise ValueError("Frozen runner changed")
    require(sha256(Path(manifest["rescore_dir"]) / "decisions.json") == manifest["rescore_decisions_sha256"],
            "TEST manifest decision digest disagrees")
    indexed(manifest["items"], "TEST item")
    return manifest


def verify_test_item(item, root, *, verify_checkpoint=True):
    import yaml
    checks = ((item["config"], item["config_sha256"]), (item["base_config"], item["base_config_sha256"]),
              (item["test_csv"], item["test_csv_sha256"]))
    for path, digest in checks:
        if sha256(root / path) != digest:
            raise ValueError(f"Input changed: {path}")
    config = yaml.safe_load((root / item["config"]).read_text())
    base = yaml.safe_load((root / item["base_config"]).read_text())
    require(config == dict(base, save=item["save"], test_checkpoint=item["checkpoint"]),
            "TEST config/checkpoint/output binding disagrees")
    require(config["test_csv"] == item["test_csv"]
            and inference_hashes(config, root, testing=True) == item["input_sha256"],
            "Inference split/label/subset input changed")
    require(runtime_hashes(root / item["runtime_src"]) == item["runtime_sha256"], "Frozen TEST runtime changed")
    if verify_checkpoint and sha256(item["checkpoint"]) != item["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint changed: {item['checkpoint']}")


def receipt_binding(out, item):
    return {"schema_version": SCHEMA_VERSION, "manifest_sha256": sha256(Path(out) / "manifest.json"),
            "item_sha256": object_sha256(item), "id": item["id"],
            "config": item["config"], "config_sha256": item["config_sha256"],
            "checkpoint": item["checkpoint"], "checkpoint_sha256": item["checkpoint_sha256"]}


def check_binding(receipt, expected):
    require(all(receipt.get(k) == v for k, v in expected.items()), "Receipt identity/config/checkpoint binding disagrees")


def artifact_bindings(receipt, predictions):
    """Validate recorded paths/digests only; never open outcome artifacts here."""
    metrics = str(predictions).replace(".predictions.csv", ".metrics.json")
    require(receipt.get("predictions") == str(predictions) and receipt.get("metrics") == metrics,
            "Receipt artifact path disagrees with the selected checkpoint")
    for key in ("predictions_sha256", "metrics_sha256", "config_sha256", "checkpoint_sha256"):
        require(valid_digest(receipt.get(key)), f"Missing/invalid receipt artifact hash: {key}")
    return {str(predictions): receipt["predictions_sha256"], metrics: receipt["metrics_sha256"],
            receipt["checkpoint"]: receipt["checkpoint_sha256"]}


def test_prepare(out, task, root=None):
    """Verify one item and exclusively claim a fresh output. Legacy plans fail closed."""
    out = Path(out)
    root = Path.cwd() if root is None else Path(root)
    manifest = test_manifest(out)
    item = manifest["items"][task]
    verify_test_item(item, root)
    receipt = out / "state" / f"{task}.started.json"
    write_new(receipt, json.dumps({**receipt_binding(out, item),
                                   "started_utc": datetime.now(timezone.utc).isoformat(),
                                   "job": os.environ.get("SLURM_JOB_ID")}) + "\n")
    save = Path(item["save"])
    save.parent.mkdir(parents=True, exist_ok=True)
    save.mkdir()                      # exclusive: never reuse an output
    (save / "checkpoints").mkdir()    # TEST requires the folder; the checkpoint path is explicit
    print(f"{root / item['runtime_src']}\t{item['config']}")


def test_finish(out, task, root=None):
    out = Path(out)
    root = Path.cwd() if root is None else Path(root)
    manifest = test_manifest(out)
    item = manifest["items"][task]
    verify_test_item(item, root)
    started = json.loads((out / "state" / f"{task}.started.json").read_text())
    check_binding(started, receipt_binding(out, item))
    require(started["job"] == os.environ.get("SLURM_JOB_ID"), "TEST completion job differs from dispatch")
    folder = Path(item["save"]) / "predictions"
    found = sorted(folder.glob("*.predictions.csv"))
    if len(found) != 1 or found[0].name != Path(item["checkpoint"]).name + ".predictions.csv":
        raise ValueError(f"Expected one predictions file for the selected checkpoint in {folder}")
    with open(root / item["test_csv"], newline="") as stream:
        expected = sum(1 for _ in csv.DictReader(stream))
    with open(found[0], newline="") as stream:
        rows = sum(1 for _ in csv.DictReader(stream))
    if rows != expected:
        raise ValueError(f"{rows} prediction rows, TEST split has {expected}")
    metrics = found[0].with_name(found[0].name.replace(".predictions.csv", ".metrics.json"))
    write_new(out / "state" / f"{task}.completed.json",
              json.dumps({**receipt_binding(out, item), "completed_utc": datetime.now(timezone.utc).isoformat(),
                          "job": os.environ.get("SLURM_JOB_ID"), "rows": rows,
                          "predictions": str(found[0]), "predictions_sha256": sha256(found[0]),
                          "metrics": str(metrics), "metrics_sha256": sha256(metrics),
                          "scores_inspected": False}, indent=2) + "\n")


def selection_metadata(rescore_dir, test_dir=None, root=ROOT, original_receipts=None, required_ids=None):
    """Audit bindings without opening TEST outcomes; this is never an accepted map.

    Unchanged picks need a separate schema-2 registry of original artifact
    receipts, made by an auditor after the outcome gate. Its `receipts` bind
    id/config/checkpoint/path hashes to `rescore_decisions_sha256`; this does not
    upgrade the original run's limited inference provenance. Old manifests and
    receipts are preserved and are insufficient for strict acceptance by design.
    """
    rescore_dir = Path(rescore_dir)
    root = Path(root)
    decisions = validated_decisions(rescore_dir, required_ids, root)
    decisions_digest = sha256(rescore_dir / "decisions.json")
    all_decisions = indexed(decisions["decisions"], "decision")
    requested = set(all_decisions) if required_ids is None else set(required_ids)
    by_id = {rid: d for rid, d in all_decisions.items() if rid in requested}
    changed = {rid for rid, d in by_id.items() if d["changed"]}
    tested = {}
    if test_dir is not None:
        manifest = test_manifest(test_dir)
        require(manifest["rescore_decisions_sha256"] == decisions_digest, "TEST manifest decision digest disagrees")
        all_changed = {rid for rid, d in all_decisions.items() if d["changed"]}
        require(set(indexed(manifest["items"], "TEST item")) == all_changed,
                "TEST items do not cover exactly the changed picks")
        for index, item in enumerate(manifest["items"]):
            if item["id"] not in requested:
                continue
            decision = by_id[item["id"]]
            require(item["checkpoint"] == str(Path(decision["save"]) / "checkpoints" / decision["selected_checkpoint"])
                    and item["checkpoint_sha256"] == decision["selected_sha256"]
                    and item["base_config"] == test_base_config(decision, root)
                    and item["runtime_src"] == decision["runtime_src"], "TEST item decision lineage disagrees")
            verify_test_item(item, root, verify_checkpoint=False)
            receipt = Path(test_dir) / "state" / f"{index}.completed.json"
            if not receipt.exists():
                raise ValueError(f"TEST for a changed pick is incomplete: {item['id']}")
            data = json.loads(receipt.read_text())
            check_binding(data, receipt_binding(test_dir, item))
            predictions = str(Path(item["save"]) / "predictions" / (decision["selected_checkpoint"] + ".predictions.csv"))
            hashes = artifact_bindings(data, predictions)
            hashes[str(root / item["config"])] = item["config_sha256"]
            tested[item["id"]] = (predictions, hashes, FULL_PINS, sha256(receipt))
    require(not changed or set(tested) == changed, "No TEST for changed pick(s)")
    unchanged = set(by_id) - changed
    originals = {}
    if original_receipts is not None:
        registry = json.loads(Path(original_receipts).read_text())
        require(registry.get("schema_version") == SCHEMA_VERSION
                and registry.get("provenance_profile") == "legacy-original-artifacts-audited"
                and registry.get("rescore_decisions_sha256") == decisions_digest,
                "Original artifact registry schema/decision binding disagrees")
        registered = indexed(registry["receipts"], "original receipt")
        require(set(registered) <= {rid for rid, d in all_decisions.items() if not d["changed"]},
                "Unexpected original receipt IDs")
        originals = {rid: data for rid, data in registered.items() if rid in requested}
    require(set(originals) == unchanged, "Unchanged picks require separately audited original artifact receipts")
    rows = []
    for decision in by_id.values():
        if decision["changed"]:
            predictions, hashes, profile, receipt_hash = tested[decision["id"]]
        else:
            data = originals[decision["id"]]
            config = test_base_config(decision, root)
            check_binding(data, {"schema_version": SCHEMA_VERSION, "id": decision["id"],
                                "config": config, "config_sha256": sha256(root / config),
                                "checkpoint": str(Path(decision["save"]) / "checkpoints" / decision["selected_checkpoint"]),
                                "checkpoint_sha256": decision["selected_sha256"]})
            predictions = original_predictions(decision, root)
            hashes = artifact_bindings(data, predictions)
            hashes[str(root / config)] = data["config_sha256"]
            profile, receipt_hash = "legacy-original-artifacts-audited", object_sha256(data)
        rows.append({"id": decision["id"], "batch": decision["batch"], "corpus": decision["corpus"],
                     "name": decision["name"], "checkpoint": decision["selected_checkpoint"],
                     "changed": decision["changed"], "predictions": predictions,
                     "provenance_profile": profile, "receipt_sha256": receipt_hash,
                     "artifact_sha256": hashes})
    return {"schema_version": SCHEMA_VERSION, "status": "metadata_only_not_accepted",
            "outcome_hashes_verified": False, "rescore_decisions_sha256": decisions_digest,
            "required_ids": sorted(requested),
            "source_pinning_profile": decisions["source_pinning_profile"],
            "test_manifest_sha256": sha256(Path(test_dir) / "manifest.json") if test_dir is not None else None,
            "original_receipts_sha256": sha256(original_receipts) if original_receipts is not None else None,
            "rule": "per-example validation accuracy over retained checkpoints", "runs": rows}


def selection(rescore_dir, test_dir=None, root=ROOT, original_receipts=None, required_ids=None):
    """Verify recorded artifact hashes after the outcome gate, then form a map.

    Hashes raw bytes without parsing metrics. Call selection_metadata() instead
    while allocation is sealed. No legacy evidence is modified by either API.
    """
    audit = selection_metadata(rescore_dir, test_dir, root, original_receipts, required_ids)
    for row in audit["runs"]:
        for path, digest in row["artifact_sha256"].items():
            require(sha256(path) == digest, f"Recorded artifact hash disagrees: {path}")
    return dict(audit, status="artifact_hashes_verified", outcome_hashes_verified=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    child = commands.add_parser("plan")
    child.add_argument("--out", type=Path, required=True)
    child.add_argument("--per-task", type=int, default=4)
    child.add_argument("--scope", choices=("current", "historical"), default="current")
    child = commands.add_parser("run")
    child.add_argument("--out", type=Path, required=True)
    child.add_argument("--task", type=int, required=True)
    child = commands.add_parser("summarize")
    child.add_argument("--out", type=Path, required=True)
    child = commands.add_parser("validation-metadata")
    child.add_argument("--rescore", type=Path, required=True)
    child.add_argument("--required-id", dest="required_ids", action="append")
    child.add_argument("--write", type=Path, required=True)
    child = commands.add_parser("test-plan")
    child.add_argument("--rescore", type=Path, required=True)
    child.add_argument("--out", type=Path, required=True)
    child.add_argument("--output-root", type=Path, required=True)
    for name in ("test-prepare", "test-finish"):
        child = commands.add_parser(name)
        child.add_argument("--out", type=Path, required=True)
        child.add_argument("--task", type=int, required=True)
    for name in ("selection", "selection-metadata"):
        child = commands.add_parser(name)
        child.add_argument("--rescore", type=Path, required=True)
        child.add_argument("--test", type=Path)
        child.add_argument("--original-receipts", type=Path)
        child.add_argument("--required-id", dest="required_ids", action="append")
        child.add_argument("--write", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "plan":
        manifest = plan(args.out, per_task=args.per_task, scope=args.scope)
        print(json.dumps({"runs": manifest["runs"], "tasks": len(manifest["tasks"])}))
    elif args.command == "run":
        run_task(args.out, args.task)
    elif args.command == "test-plan":
        manifest = test_plan(args.rescore, args.out, args.output_root)
        print(json.dumps({"changed_picks_to_test": len(manifest["items"])}))
    elif args.command == "test-prepare":
        test_prepare(args.out, args.task)
    elif args.command == "test-finish":
        test_finish(args.out, args.task)
    elif args.command in ("selection", "selection-metadata"):
        builder = selection if args.command == "selection" else selection_metadata
        write_new(args.write, json.dumps(builder(args.rescore, args.test, original_receipts=args.original_receipts,
                                                required_ids=args.required_ids),
                                        indent=2, allow_nan=False) + "\n")
    elif args.command == "validation-metadata":
        write_new(args.write, json.dumps(validation_metadata(args.rescore, args.required_ids),
                                        indent=2, allow_nan=False) + "\n")
    else:
        summary = summarize(args.out)
        print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in summary.items()
                          if k != "decisions"}))


if __name__ == "__main__":
    main()
