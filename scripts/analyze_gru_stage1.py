"""Audit explicitly supplied GRU development pairs without training or test access.

Checks the frozen inputs/runtime, Slurm completion, report/checkpoint identity,
saved gates and validation CSV. The fixed-budget selector is never replaced by a
best-validation checkpoint. Validation is descriptive, not a stage-2 result.

Example (repeat --pair for each selector/baseline pair):
  python scripts/analyze_gru_stage1.py --pair SELECTOR_BUNDLE BASELINE_BUNDLE \
      --budgets 10 24 48 100 270 --out analysis/NEW_REPORT.json

A moved historical bundle needs --allow-relocated-bundle PATH. This permits
read-only auditing of unchanged content, never running that bundle again.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import subprocess

import yaml


INPUT_KEYS = ("train_csv", "val_csv", "class_id_csv")
REGIONS = (("face", 0, 468), ("body", 468, 501),
           ("left_hand", 501, 522), ("right_hand", 522, 543))
# These first two immutable manifests predate explicit corpus/seed fields.
# Identity is accepted by exact recorded content hash, never a directory guess.
LEGACY_PILOTS = {
    "32de2b8f8f629fdc9f65efd2fa5c197493dc3239394f9124ae31f0ce93630ea0": ("gsl", 4200),
    "6af3e242e595605d7b7b63ec29b6a0c958225637f46738178cfb6b3beb55d438": ("gsl", 4200),
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def finite(value, label, low=None, high=None):
    if isinstance(value, bool):
        raise ValueError(f"Invalid {label}")
    value = float(value)
    if (not math.isfinite(value) or (low is not None and value < low)
            or (high is not None and value > high)):
        raise ValueError(f"Invalid {label}: {value}")
    return value


def validation_history(path, global_step, reported_accuracy):
    """Use epoch aggregates, not the last batch's val_acc_step column."""
    history, rates = [], {}
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"step", "epoch", "val_acc_epoch"}.issubset(reader.fieldnames or ()):
            raise ValueError("Validation CSV lacks epoch aggregate columns")
        for row in reader:
            if row.get("val_acc_epoch"):
                step = int(row["step"])
                if not 0 <= step < global_step or (history and step <= history[-1]["logged_step"]):
                    raise ValueError("Validation steps are duplicated, unordered or outside the run")
                history.append({"logged_step": step, "epoch": int(row["epoch"]),
                                "accuracy": finite(row["val_acc_epoch"], "validation accuracy", 0, 1)})
            for key, value in row.items():
                if key and key.startswith("lr-") and value:
                    rates[key] = {"logged_step": int(row["step"]),
                                  "value": finite(value, "learning rate", 0)}
    if not history or not math.isclose(history[-1]["accuracy"], reported_accuracy, abs_tol=1e-7):
        raise ValueError("Latest logged validation disagrees with the end-of-training report")
    return {"metric": "val_acc_epoch", "accuracy_units": "fraction",
            "step_convention": "CSV logger step retained verbatim; checkpoint global_step is separate",
            "history": history, "best": max(history, key=lambda item: item["accuracy"]),
            "latest": history[-1], "last_logged_learning_rates": rates,
            "exact_final_checkpoint_evaluation_verified": False}


def gate_summary(checkpoint, report, config):
    """Recompute hard-concrete probabilities from the actual saved logits."""
    import torch

    logits = checkpoint["state_dict"].get("joint_pruning.joint_logits")
    if logits is None or logits.shape != (543,) or not torch.isfinite(logits).all():
        raise ValueError("Selector checkpoint lacks 543 finite gate logits")
    beta = finite(config["hc_beta"], "hard-concrete beta", 0)
    shift = beta * torch.log(torch.tensor(0.1 / 1.1, dtype=logits.dtype))
    probabilities = torch.sigmoid(logits - shift)
    ranking = report.get("ranking")
    if (not isinstance(ranking, list) or any(type(j) is not int for j in ranking)
            or sorted(ranking) != list(range(543))):
        raise ValueError("Reported ranking is not a permutation of 543 landmark IDs")
    cpu_ranking = sorted(range(543), key=lambda j: (-float(probabilities[j]), j))
    # CPU/CUDA sigmoid can round the last bit differently. Preserve the original
    # report order, allow only float32-sized ties, and expose any exact mismatch.
    ordered = probabilities[ranking]
    if bool((ordered[1:] - ordered[:-1] > 2e-7).any()):
        raise ValueError("Reported ranking contradicts the checkpoint probabilities")
    for key, actual in (("gate_logit_range", [float(logits.min()), float(logits.max())]),
                        ("open_probability_range", [float(probabilities.min()), float(probabilities.max())])):
        recorded = report.get(key, ())
        if len(recorded) != 2 or any(not math.isclose(a, b, abs_tol=2e-7)
                                     for a, b in zip(recorded, actual)):
            raise ValueError(f"Checkpoint disagrees with reported {key}")
    deterministic = (torch.sigmoid(logits) * 1.2 - 0.1).clamp(0, 1)
    return {"ranking": ranking, "exact_cpu_ranking_match": cpu_ranking == ranking,
            "rounding_tolerance": 2e-7,
            "logit_range": [float(logits.min()), float(logits.max())],
            "open_probability_range": [float(probabilities.min()), float(probabilities.max())],
            "expected_open_count": float(probabilities.sum()),
            "deterministic_zero_gates": int((deterministic == 0).sum()),
            "deterministic_one_gates": int((deterministic == 1).sum())}


def query_states(job_ids):
    """Accounting success is insufficient while the same job is live."""
    jobs = ",".join(sorted(set(job_ids)))
    accounting = subprocess.run(
        ["sacct", "-n", "-X", "-P", "-j", jobs, "--format=JobIDRaw,State,ExitCode"],
        capture_output=True, text=True, check=True)
    states = {}
    for line in accounting.stdout.splitlines():
        fields = line.split("|")
        if len(fields) >= 3 and fields[0] in job_ids:
            value = {"state": fields[1].split()[0], "exit_code": fields[2]}
            if fields[0] in states and states[fields[0]] != value:
                raise ValueError(f"Conflicting Slurm accounting for {fields[0]}")
            states[fields[0]] = value
    live = subprocess.run(["squeue", "-h", "-j", jobs, "-o", "%i|%T"],
                          capture_output=True, text=True, check=True)
    for line in live.stdout.splitlines():
        fields = line.split("|")
        if len(fields) == 2 and fields[0] in job_ids:
            states[fields[0]] = {"state": fields[1], "exit_code": None}
    return states


def metadata(bundle, condition, allow_relocated=False):
    bundle = Path(bundle).resolve()
    manifest_path = bundle / "manifest.json"
    manifest = read_json(manifest_path)
    manifest_hash = sha256(manifest_path)
    identity_source = "manifest_fields"
    if "corpus" not in manifest or "seed" not in manifest:
        if manifest_hash not in LEGACY_PILOTS:
            raise ValueError("Unregistered historical manifest lacks explicit corpus/seed identity")
        corpus, seed = LEGACY_PILOTS[manifest_hash]
        if manifest.get("corpus", corpus) != corpus or manifest.get("seed", seed) != seed:
            raise ValueError("Historical manifest identity conflicts with its registered hash")
        manifest = dict(manifest, corpus=corpus, seed=seed)
        identity_source = "registered_immutable_first_pilot_manifest_hash"
    relocated = Path(manifest["bundle"]) != bundle
    if relocated and not allow_relocated:
        raise ValueError("Moved bundle requires explicit read-only relocation permission")
    if manifest.get("schema_version") != 1 or manifest.get("test_evaluation") is not False:
        raise ValueError("Not a validation-only pilot manifest")
    hashes = manifest["source_and_input_sha256"]
    required = {"runtime/src/train.py", "runtime/src/models/skeleton_encoders.py",
                "runtime/src/models/lightning_asl.py", "runtime/src/models/joint_pruning.py",
                "runtime/requirements.txt", manifest["configs"]["train"][condition]}
    if not required.issubset(hashes):
        raise ValueError("Frozen inventory lacks required runtime or configuration files")
    for relative, expected in hashes.items():
        path = (bundle / relative).resolve()
        if not path.is_relative_to(bundle) or sha256(path) != expected:
            raise ValueError(f"Frozen file changed or escapes bundle: {relative}")
    config = yaml.safe_load((bundle / manifest["configs"]["train"][condition]).read_text())
    required_config = {"skeleton_encoder": "gru", "num_frames": 16, "num_pose_points": 543,
                       "num_coords": 2, "max_steps": 40000, "normalization_scope": "global",
                       "joint_pruning_location": "input", "gate_type": "hard_concrete",
                       "hc_beta": 2 / 3, "n_gpus": 1, "use_z_coord": False,
                       "joint_pruning": condition == "selector", "use_gating": False,
                       "joint_indices_file": None, "seed": manifest["seed"]}
    if any(config.get(key) != value for key, value in required_config.items()) or "test_csv" in config:
        raise ValueError("Configuration is not the agreed full-input GRU stage-1 protocol")
    expected_save = Path(manifest["output_root"]) / f"train_{condition}"
    if Path(config["save"]).resolve() != expected_save.resolve():
        raise ValueError("Training output escapes the manifest's condition directory")
    if (bundle / f"state/train_{condition}.failed.json").exists():
        raise ValueError("Supplied attempt has a failure marker; do not substitute its checkpoint")
    submission = read_json(bundle / "submission.json")
    started = read_json(bundle / f"state/train_{condition}.started.json")
    job_id = str(submission["jobs"][condition]["job_id"])
    if (not job_id.isdigit() or started.get("slurm_job_id") != job_id
            or submission.get("manifest_sha256") != manifest_hash
            or submission.get("test_evaluation") is not False
            or started.get("manifest_sha256") != manifest_hash):
        raise ValueError("Job receipt or start marker does not match the frozen manifest")
    preflight = read_json(bundle / "state/preflight.passed.json")
    if (preflight.get("status") != "passed" or preflight.get("manifest_sha256") != manifest_hash
            or preflight.get("test_evaluated") is not False
            or preflight.get("inventory_sha256") != sha256(bundle / "inputs/skeleton_inventory.json")):
        raise ValueError("Input preflight does not match the pilot")
    canonical = dict(config)
    for key in INPUT_KEYS:
        relative = "inputs/" + Path(config[key]).name
        if relative not in hashes:
            raise ValueError(f"Input missing from frozen inventory: {key}")
        if Path(config[key]).resolve() != (Path(manifest["bundle"]) / relative).resolve():
            raise ValueError(f"Configured input is not the frozen copy: {key}")
        canonical[key] = hashes[relative]
    canonical.pop("save")
    canonical.pop("joint_pruning")
    runtime = {key: value for key, value in hashes.items()
               if key.startswith("runtime/src/") or key == "runtime/requirements.txt"}
    return {"bundle": bundle, "manifest": manifest, "manifest_sha256": manifest_hash,
            "condition": condition, "job_id": job_id, "config": config,
            "canonical_config": canonical, "runtime": runtime, "relocated": relocated,
            "identity_source": identity_source}


def completed_run(meta, states):
    import torch

    job_id, condition, bundle = meta["job_id"], meta["condition"], meta["bundle"]
    if states.get(job_id) != {"state": "COMPLETED", "exit_code": "0:0"}:
        raise ValueError(f"Job {job_id} is not independently confirmed complete: {states.get(job_id)}")
    report_path = bundle / f"state/train_{condition}.passed.json"
    report = read_json(report_path)
    config = meta["config"]
    if (report.get("status") != "passed" or report.get("phase") != "train"
            or report.get("condition") != condition or report.get("test_evaluated") is not False
            or report.get("manifest_sha256") != meta["manifest_sha256"]
            or report.get("global_step") != config["max_steps"]
            or type(report.get("checked_gradients")) is not int or report["checked_gradients"] <= 0):
        raise ValueError("Completion report does not identify the full fixed-budget run")
    checkpoint_path = Path(config["save"]) / "checkpoints/fixed_budget_final.ckpt"
    if (Path(report["checkpoint"]).resolve() != checkpoint_path.resolve()
            or sha256(checkpoint_path) != report["checkpoint_sha256"]):
        raise ValueError("Fixed-budget checkpoint path or content does not match the report")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("global_step") != config["max_steps"]:
        raise ValueError("Actual checkpoint is not at the fixed training budget")
    protocol = {"version": 1, "encoder": "gru", "joint_pruning": condition == "selector",
                "gate_type": "hard_concrete" if condition == "selector" else None,
                "hc_beta": config["hc_beta"] if condition == "selector" else None,
                "joint_pruning_location": "input" if condition == "selector" else None,
                "stgcn_input_bn_layout": None}
    if report.get("selection_protocol") != protocol or checkpoint.get("landmark_selection_protocol") != protocol:
        raise ValueError("Saved checkpoint or report has a different selection protocol")
    if condition == "baseline" and any(key.startswith("joint_pruning.") for key in checkpoint["state_dict"]):
        raise ValueError("Ungated baseline checkpoint contains trainable gates")
    logs = list(Path(config["save"]).glob("logs/lightning_logs/version_*/metrics.csv"))
    if len(logs) != 1:
        raise ValueError("Expected one unambiguous validation log for this fresh run")
    accuracy = finite(report["validation_accuracy_at_end"], "reported validation accuracy", 0, 1)
    result = {"bundle": str(bundle), "original_bundle": meta["manifest"]["bundle"],
              "relocated_read_only": meta["relocated"], "job_id": job_id,
              "pilot_identity_source": meta["identity_source"],
              "slurm": states[job_id], "completed_utc": report["completed_utc"],
              "manifest_sha256": meta["manifest_sha256"],
              "report_sha256": sha256(report_path), "checkpoint": str(checkpoint_path),
              "checkpoint_sha256": report["checkpoint_sha256"],
              "checkpoint_global_step": checkpoint["global_step"],
              "validation_csv": str(logs[0]), "validation_csv_sha256": sha256(logs[0]),
              "validation": validation_history(logs[0], checkpoint["global_step"], accuracy),
              "amp_overflows_at_checked_steps": report.get("amp_overflows_at_checked_steps"),
              "selection_protocol": protocol}
    if condition == "selector":
        result["gates"] = gate_summary(checkpoint, report, config)
    return result


def composition(indices):
    return {name: sum(start <= j < end for j in indices) for name, start, end in REGIONS}


def summarize_rankings(entries, budgets):
    if not budgets or any(type(k) is not int or not 1 <= k <= 543 for k in budgets) or len(set(budgets)) != len(budgets):
        raise ValueError("Budgets must be distinct integers in [1, 543]")
    summaries = {}
    for k in sorted(budgets):
        subsets = {entry["seed"]: set(entry["selector"]["gates"]["ranking"][:k]) for entry in entries}
        summaries[str(k)] = {
            "per_seed": [{"seed": seed, "indices": sorted(indices), "composition": composition(indices)}
                         for seed, indices in sorted(subsets.items())],
            "pairwise": [{"seeds": [a, b], "intersection": len(subsets[a] & subsets[b]),
                          "jaccard": len(subsets[a] & subsets[b]) / len(subsets[a] | subsets[b])}
                         for a, b in combinations(sorted(subsets), 2)],
            "all_seed_intersection": len(set.intersection(*subsets.values()))}
    return summaries


def analyze(pairs, budgets, allow_relocated=(), states=None):
    allowed = {Path(path).resolve() for path in allow_relocated}
    prepared, identities, recipes = [], set(), {}
    for selector_bundle, baseline_bundle in pairs:
        pair = {name: metadata(path, name, Path(path).resolve() in allowed)
                for name, path in (("selector", selector_bundle), ("baseline", baseline_bundle))}
        a, b = pair["selector"], pair["baseline"]
        identity = (a["manifest"]["corpus"], a["manifest"]["seed"])
        if identity in identities:
            raise ValueError("Duplicate corpus/seed pair would inflate replication")
        identities.add(identity)
        if (identity != (b["manifest"]["corpus"], b["manifest"]["seed"])
                or a["canonical_config"] != b["canonical_config"] or a["runtime"] != b["runtime"]):
            raise ValueError("Baseline/selector corpora, seeds, runtime or recognition settings differ")
        recipe = dict(a["canonical_config"])
        recipe.pop("seed")
        if identity[0] in recipes and recipes[identity[0]] != (recipe, a["runtime"]):
            raise ValueError("Selector replicates use different inputs, runtime or recognition settings")
        recipes[identity[0]] = (recipe, a["runtime"])
        prepared.append((identity, pair))
    if not prepared:
        raise ValueError("Supply at least one explicit pair")
    job_ids = [item["job_id"] for _, pair in prepared for item in pair.values()]
    if len(set(job_ids)) != len(job_ids):
        raise ValueError("One Slurm job cannot supply multiple independent conditions")
    if states is None:
        states = query_states(job_ids)
    corpora = {}
    for (corpus, seed), pair in prepared:
        entry = {"seed": seed, **{name: completed_run(meta, states) for name, meta in pair.items()}}
        corpora.setdefault(corpus, []).append(entry)
    result = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
              "analyzer_sha256": sha256(__file__), "test_evaluated": False,
              "scope": "Explicitly supplied completed development pairs only; no stage-2 accuracy or equivalence claim",
              "checkpoint_loading": "torch.load CPU weights_only=True; no unsafe fallback",
              "training_steps": "Global steps may include AMP-skipped optimizer updates",
              "corpora": {}}
    for corpus, entries in sorted(corpora.items()):
        entries.sort(key=lambda entry: entry["seed"])
        result["corpora"][corpus] = {"selector_replicates": len(entries), "pairs": entries,
                                     "ranking_stability": summarize_rankings(entries, budgets)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, action="append", required=True,
                        metavar=("SELECTOR_BUNDLE", "BASELINE_BUNDLE"))
    parser.add_argument("--allow-relocated-bundle", action="append", default=[])
    parser.add_argument("--budgets", nargs="+", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output must be new; existing reports are never overwritten")
    report = analyze(args.pair, args.budgets, args.allow_relocated_bundle)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"report": str(args.out), "test_evaluated": False,
                      "selector_replicates": {key: value["selector_replicates"]
                                              for key, value in report["corpora"].items()}}))


if __name__ == "__main__":
    main()
