"""Read-only analysis of the fixed December K=10 allocation batch.

Default mode reports scheduler completion only, without opening predictions.
--results requires every primary task to have completed successfully, then
verifies predictions and computes the prespecified paired comparisons. No
training, model loading, test-based selection, retries or output replacement.
"""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import getpass
import io
import importlib.util
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess

from scipy import stats, __version__ as SCIPY_VERSION
import yaml


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_SHA256 = "c84b36b64b52bc42c166a7dfcb19405e36c8c6268c15b3fb659a64a2dcb237be"
PLAN_SHA256 = "09d49e541ab3a06b74d0d209d98e41e8b2d776568ff4c2d2bff759f70c0a711f"
CORPORA = ("autsl", "asl_citizen", "gsl")
ALLOCATIONS = ("learned", "bilateral", "onehand")
CONTRASTS = (("bilateral", "learned"), ("onehand", "learned"), ("bilateral", "onehand"))
REGIONS = {"face": (0, 468), "body": (468, 501), "left": (501, 522), "right": (522, 543)}
FAILED_STATES = {"FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL",
                 "BOOT_FAIL", "DEADLINE", "PREEMPTED", "REVOKED"}
ARRAY_IDS = {"autsl": "15967168", "asl_citizen": "15967164", "gsl": "15967167"}
CURRENT_SELECTION = "analysis/val_rescore_20261203_v1/selection.json"
HISTORICAL_SELECTION = "analysis/val_rescore_hist_20261203_v1/selection.json"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def indices(path):
    value = json.loads(Path(path).read_bytes())
    if isinstance(value, dict):
        value = value.get("indices")
    require(isinstance(value, list) and len(value) == 10
            and all(type(i) is int and 0 <= i < 543 for i in value)
            and len(set(value)) == 10, f"Invalid ten-landmark subset: {path}")
    return value


def read_receipt(path):
    # Accept actual tabs, and a receipt containing literal escaped tabs/newlines.
    text = Path(path).read_text()
    if "\t" not in text:
        text = text.replace("\\t", "\t").replace("\\n", "\n")
    result = {}
    for row in csv.reader(io.StringIO(text), delimiter="\t"):
        require(len(row) == 5 and row[0] in CORPORA and row[0] not in result
                and row[1].isdigit(), "Invalid or duplicate allocation submission receipt")
        result[row[0]] = row[1]
    require(set(result) == set(CORPORA) and len(set(result.values())) == 3,
            "Submission receipt must name three distinct arrays")
    return result


def verify_design(batch, root, plan, *, manifest_sha=MANIFEST_SHA256, plan_sha=PLAN_SHA256):
    """Verify provenance and the complete fixed design, without opening outcomes."""
    batch, root, plan = Path(batch).resolve(), Path(root).resolve(), Path(plan).resolve()
    require(sha256(batch / "manifest.json") == manifest_sha, "Unexpected allocation manifest hash")
    require(sha256(plan) == plan_sha, "The prespecified analysis plan changed")
    manifest = json.loads((batch / "manifest.json").read_bytes())
    require(manifest["batch"] == str(batch), "Frozen allocation batch was moved")
    require(manifest["draws_per_allocation"] == 15 and len(manifest["runs"]) == 144,
            "Expected the fixed 144-run, fifteen-draw design")
    for relative, digest in manifest["runtime_sha256"].items():
        require(sha256(batch / relative) == digest, f"Frozen runtime changed: {relative}")
    for relative, digest in manifest["input_sha256"].items():
        require(sha256(root / relative) == digest, f"Frozen input changed: {relative}")
    hand_source = manifest["hand_choice_source"]
    require(sha256(root / hand_source["path"]) == hand_source["sha256"], "Hand-choice source changed")
    arrays = read_receipt(batch / "submission.tsv")
    if manifest_sha == MANIFEST_SHA256:
        require(arrays == ARRAY_IDS, "Submission receipt does not identify the approved December arrays")
    groups, saves, configs = {}, set(), {}
    for corpus in CORPORA:
        lines = (batch / f"configs_{corpus}.txt").read_text().splitlines()
        rows = [line.split("\t") for line in lines]
        require(len(rows) == 48 and all(len(row) == 2 for row in rows), "Invalid task/config list")
        for task, (config, name) in enumerate(rows):
            require(config not in configs, "Duplicate configuration/task mapping")
            configs[config] = (corpus, name, f"{arrays[corpus]}_{task}")
    require(len(configs) == 144, "Incomplete task/config mapping")
    verified = []
    for original in manifest["runs"]:
        run = dict(original)
        require(run["corpus"] in CORPORA and run["allocation"] in (*ALLOCATIONS, "learned_subset"),
                "Unknown corpus or allocation")
        require(run["config"] in configs, "Unmapped run configuration")
        corpus, name, task_id = configs[run["config"]]
        require((corpus, name) == (run["corpus"], run["job_name"]), "Task/config provenance mismatch")
        config_path = root / run["config"]
        require(sha256(config_path) == run["config_sha256"], "Run configuration changed")
        config = yaml.safe_load(config_path.read_text())
        source = yaml.safe_load((root / run["source"]).read_text())
        changed = {k for k in config.keys() | source.keys() if config.get(k) != source.get(k)}
        require(changed <= {"seed", "save", "joint_indices_file"}, "Unmatched within-corpus recipe")
        require(config["joint_pruning"] is False and not config.get("use_gating", False)
                and config["num_pose_points"] == 10 and config.get("num_coords", 2) == 2
                and config.get("normalization_scope") == "global"
                and config.get("test_checkpoint") in (None, "None", "null")
                and config.get("num_frames") in (16, "video_mae"), "Unexpected stage-2 protocol")
        require(config["save"] == run["save"] and config["seed"] == run["seed"]
                and config["joint_indices_file"] == run["joint_indices_file"], "Run/config fields disagree")
        selected = indices(root / config["joint_indices_file"])
        require(selected == run["indices"], "Selected identities changed")
        counts = {region: sum(lo <= i < hi for i in selected) for region, (lo, hi) in REGIONS.items()}
        require(counts == run["counts"], "Regional counts disagree with identities")
        if run["allocation"] in ALLOCATIONS:
            require({r: k for r, k in counts.items() if k}
                    == manifest["allocation_counts"][corpus][run["allocation"]], "Wrong allocation")
            require(type(run["draw"]) is int and 0 <= run["draw"] < 15
                    and run["seed"] == 4000 + run["draw"], "Broken draw/seed pairing")
        else:
            require(run["draw"] is None and run["seed"] in (4000, 4001, 4002)
                    and selected == indices(root / source["joint_indices_file"]), "Invalid learned-subset replay")
        key = (corpus, run["allocation"], run["seed"])
        require(key not in groups and run["save"] not in saves, "Duplicated block or output")
        groups[key] = run
        saves.add(run["save"])
        verified.append(dict(run, task_id=task_id, settings=config))
    for corpus in CORPORA:
        for allocation in (*ALLOCATIONS, "learned_subset"):
            expected = set(range(4000, 4003 if allocation == "learned_subset" else 4015))
            actual = {s for c, a, s in groups if (c, a) == (corpus, allocation)}
            require(actual == expected, "Missing planned draw or recognizer seed")
    return {"batch": batch, "root": root, "manifest": manifest, "runs": verified,
            "arrays": arrays, "manifest_sha256": manifest_sha, "plan_sha256": plan_sha,
            "submission_sha256": sha256(batch / "submission.tsv")}


def scheduler_snapshot(arrays):
    """Read specific array handles. A query failure is not a terminal state."""
    ids = ",".join(arrays.values())
    accounting = subprocess.run(
        ["sacct", "--array", "-j", ids, "-X", "-n", "-P", "--format=JobID%32,State%40,ExitCode"],
        check=True, capture_output=True, text=True, timeout=45).stdout
    queue = subprocess.run(
        ["/apps/slurm/latest/bin/squeue", "-r", "-u", getpass.getuser(), "-h", "-o", "%i|%T"],
        check=True, capture_output=True, text=True, timeout=45).stdout
    result = {}
    for line in accounting.splitlines():
        parts = line.strip().split("|")
        if len(parts) == 3 and "_" in parts[0] and parts[0].split("_", 1)[1].isdigit():
            require(parts[0] not in result, "Duplicate scheduler task record")
            result[parts[0]] = {"state": parts[1].split()[0].rstrip("+"), "exit_code": parts[2]}
    for line in queue.splitlines():
        parts = line.strip().split("|")
        if (len(parts) == 2 and "_" in parts[0] and parts[0].split("_", 1)[1].isdigit()
                and parts[0].split("_", 1)[0] in arrays.values()):
            # Live scheduler state takes precedence over delayed accounting.
            result[parts[0]] = {"state": parts[1], "exit_code": None}
    return result


def paired(first, second, expected_n):
    require(set(first) == set(second) and len(first) == expected_n and expected_n >= 2,
            "Paired comparisons require the full identical planned seed set")
    seeds = sorted(first)
    values = [float(first[s]) - float(second[s]) for s in seeds]
    require(all(math.isfinite(x) for x in values), "Nonfinite paired difference")
    average, sd = statistics.mean(values), statistics.stdev(values)
    se = sd / math.sqrt(expected_n)
    half = float(stats.t.ppf(.975, expected_n - 1)) * se
    if sd == 0:
        statistic, pvalue = (0., 1.) if average == 0 else (None, 0.)
    else:
        statistic = average / se
        pvalue = float(2 * stats.t.sf(abs(statistic), expected_n - 1))
    return {"n_paired_blocks": expected_n, "df": expected_n - 1, "seeds": seeds,
            "differences_pp": values, "mean_pp": average, "sample_sd_pp": sd,
            "standard_error_pp": se, "marginal_ci95_pp": [average - half, average + half],
            "t_statistic": statistic, "p_unadjusted": pvalue, "zero_sample_variance": sd == 0}


def holm(values):
    require(all(math.isfinite(p) and 0 <= p <= 1 for p in values), "Invalid p-value family")
    adjusted, previous = [0.] * len(values), 0.
    for rank, index in enumerate(sorted(range(len(values)), key=lambda i: (values[i], i))):
        previous = max(previous, min(1., (len(values) - rank) * values[index]))
        adjusted[index] = previous
    return adjusted


def analyze_accuracies(rows):
    """Only called for the full design; never average predictions as replicates."""
    scores = {c: {a: {} for a in (*ALLOCATIONS, "learned_subset")} for c in CORPORA}
    subsets = {c: {a: set() for a in (*ALLOCATIONS, "learned_subset")} for c in CORPORA}
    for row in rows:
        values = scores[row["corpus"]][row["allocation"]]
        require(row["seed"] not in values, "Duplicated accuracy seed/block")
        require(math.isfinite(row["accuracy_percent"]) and 0 <= row["accuracy_percent"] <= 100,
                "Invalid accuracy")
        values[row["seed"]] = row["accuracy_percent"]
        subsets[row["corpus"]][row["allocation"]].add(tuple(sorted(row["indices"])))
    primary, secondary, allocations = [], {}, {}
    for corpus in CORPORA:
        allocations[corpus] = {}
        for allocation in (*ALLOCATIONS, "learned_subset"):
            values = scores[corpus][allocation]
            expected = set(range(4000, 4003 if allocation == "learned_subset" else 4015))
            require(set(values) <= expected if allocation == "learned_subset" else set(values) == expected,
                    "Incomplete or invalid fixed result matrix")
            allocations[corpus][allocation] = {
                "n_runs": len(values), "n_distinct_subsets": len(subsets[corpus][allocation]),
                "accuracy_by_seed_percent": values,
                "mean_accuracy_percent": statistics.mean(values.values()) if values else None,
                "sample_sd_pp": statistics.stdev(values.values()) if len(values) >= 2 else None,
                "spread_scope": "training seeds only" if allocation == "learned_subset" else "identity and training variability combined"}
        for first, second in CONTRASTS:
            primary.append(dict(paired(scores[corpus][first], scores[corpus][second], 15),
                                corpus=corpus, contrast=f"{first}_minus_{second}"))
        learned = scores[corpus]["learned_subset"]
        if set(learned) == {4000, 4001, 4002}:
            secondary[corpus] = dict(paired(learned, {s: scores[corpus]["learned"][s] for s in learned}, 3),
                                     scope="exploratory, one learned subset and three matched seed/draw pairs")
        else:
            secondary[corpus] = {"status": "incomplete", "available_seeds": sorted(learned)}
    for row, adjusted in zip(primary, holm([r["p_unadjusted"] for r in primary])):
        row["p_holm_nine"] = adjusted
    return {"primary_family_size": 9, "primary": primary, "allocation_summaries": allocations,
            "secondary_learned_identities": secondary,
            "interpretation": "Marginal intervals; no equivalence test. One seed per random subset combines identity and training variation."}


class Predictions:
    def __init__(self, root):
        self.root, self.tests, self.artifacts = Path(root), {}, {}

    def record(self, path):
        path = Path(path)
        self.artifacts[str(path.resolve())] = sha256(path)
        return path

    def test_set(self, config):
        key = (config["test_csv"], config["class_id_csv"])
        if key not in self.tests:
            with self.record(self.root / key[1]).open(newline="") as stream:
                classes = {int(row["ClassId"]) for row in csv.DictReader(stream)}
            with self.record(self.root / key[0]).open(newline="") as stream:
                reader = csv.DictReader(stream)
                require(reader.fieldnames == ["rgb_path", "depth_path", "skel_path", "label"], "Invalid test columns")
                expected = {}
                for row in reader:
                    name = "::::".join(row[k] for k in ("rgb_path", "depth_path", "skel_path"))
                    require(name not in expected and int(row["label"]) in classes, "Duplicate/invalid test member")
                    expected[name] = int(row["label"])
            require(bool(expected), "Empty test set")
            self.tests[key] = expected, classes
        return self.tests[key]

    def read(self, config, *, not_before=None, selection=None):
        save = Path(config["save"])
        if not save.is_absolute():
            save = self.root / save
        if selection is None:
            # Only unaffected ASL Citizen uses this production path. Synthetic
            # fixtures may also exercise the original maximum-filename guard.
            metrics = list((save / "predictions").glob("*.metrics.json"))
            predictions = list((save / "predictions").glob("*.predictions.csv"))
            require(len(metrics) == len(predictions) == 1, "Missing or ambiguous prediction/metric output")
            name = metrics[0].name.removesuffix(".metrics.json")
            require(predictions[0].name == name + ".predictions.csv", "Prediction and metric checkpoints differ")
            candidates = {}
            for path in (save / "checkpoints").glob("*.ckpt"):
                if "-val_acc=" in path.name:
                    accuracy = float(path.name.split(".ckpt")[0].split("-val_acc=")[1])
                    require(math.isfinite(accuracy) and 0 <= accuracy <= 1, "Invalid validation checkpoint score")
                    candidates[path.name] = accuracy
            require(name in candidates and candidates[name] == max(candidates.values()),
                    "Prediction checkpoint is not a maximum-validation checkpoint")
        else:
            require(isinstance(selection.get("binding"), dict) and selection["binding"],
                    "Corrected selection requires reviewed binding evidence")
            name = selection["checkpoint"]
            require(isinstance(name, str) and Path(name).name == name and name.endswith(".ckpt"),
                    "Invalid selected checkpoint basename")
            path = Path(selection["predictions"])
            if not path.is_absolute():
                path = self.root / path
            require(path.name == name + ".predictions.csv", "Corrected prediction/checkpoint mismatch")
            predictions = [path]
            metrics = [path.with_name(name + ".metrics.json")]
        checkpoint = save / "checkpoints" / name
        for path in (metrics[0], predictions[0], checkpoint):
            require(not_before is None or path.stat().st_mtime >= not_before - 2,
                    "Outcome artifact predates the frozen batch")
            self.record(path)
        if selection is not None:
            binding = selection["binding"]
            require(self.artifacts[str(checkpoint.resolve())] == binding["selected_checkpoint_sha256"],
                    "Selected checkpoint bytes differ from validation evidence")
            recorded = binding.get("recorded_artifact_hashes", {})
            for path in (predictions[0], metrics[0]):
                expected_digest = recorded.get(str(path))
                require(expected_digest is None or self.artifacts[str(path.resolve())] == expected_digest,
                        "Corrected output bytes differ from TEST receipt")
        expected, classes = self.test_set(config)
        actual = {}
        with predictions[0].open(newline="") as stream:
            reader = csv.DictReader(stream)
            require(set(("test_video", "label", "prediction")) <= set(reader.fieldnames or []), "Invalid prediction columns")
            for row in reader:
                video, label, prediction = row["test_video"], int(row["label"]), int(row["prediction"])
                require(video in expected and video not in actual and label == expected[video]
                        and prediction in classes, "Invalid, duplicated or mislabeled prediction")
                actual[video] = prediction
        require(set(actual) == set(expected), "Missing test predictions")
        value = sum(actual[v] == label for v, label in expected.items()) / len(expected)
        saved = json.loads(metrics[0].read_bytes())
        require(math.isfinite(saved["accuracy"]) and abs(saved["accuracy"] - value) < 1e-10
                and math.isfinite(saved["my_accuracy"]) and abs(saved["my_accuracy"] - value) < 1e-6,
                "Saved accuracy disagrees with predictions")
        return {"accuracy_percent": 100 * value, "test_examples": len(expected),
                "checkpoint": str(checkpoint), "checkpoint_sha256": self.artifacts[str(checkpoint.resolve())],
                "predictions": str(predictions[0]), "metrics": str(metrics[0]),
                "predictions_sha256": self.artifacts[str(predictions[0].resolve())],
                "metrics_sha256": self.artifacts[str(metrics[0].resolve())]}, actual


def collect(design, snapshot, *, results=False, selection_binder=None):
    statuses = []
    for run in design["runs"]:
        status = snapshot.get(run["task_id"], {"state": "UNOBSERVED", "exit_code": None})
        complete = status["state"] == "COMPLETED" and status["exit_code"] == "0:0"
        statuses.append({"task_id": run["task_id"], "corpus": run["corpus"],
                         "allocation": run["allocation"], **status, "successful": complete})
    ready = all(row["successful"] for row in statuses if row["allocation"] in ALLOCATIONS)
    secondary_ready = all(row["successful"] for row in statuses if row["allocation"] == "learned_subset")
    report = {"schema_version": 1, "results_inspected": False,
              "status": "ready" if ready else "incomplete", "planned_runs": 144,
              "completed_successfully": sum(row["successful"] for row in statuses),
              "planned_primary_runs": 135,
              "completed_primary_runs": sum(row["successful"] for row in statuses if row["allocation"] in ALLOCATIONS),
              "primary_ready": ready, "secondary_ready": secondary_ready,
              "failed_tasks": [row["task_id"] for row in statuses if row["state"] in FAILED_STATES
                               or (row["state"] == "COMPLETED" and row["exit_code"] not in (None, "0:0"))],
              "state_counts": dict(Counter(row["state"] for row in statuses)),
              "tasks": statuses, "manifest_sha256": design["manifest_sha256"],
              "analysis_plan_sha256": design["plan_sha256"], "submission_sha256": design["submission_sha256"]}
    if not results or not ready:
        return report
    production = design["manifest_sha256"] == MANIFEST_SHA256
    require(not production or callable(selection_binder),
            "Reviewed corrected-selection binder required before allocation outcomes are opened")
    # Validate every primary/current route before reading the first outcome.
    # Status mode and an incomplete primary family never invoke the binder.
    successful = {row["task_id"] for row in statuses if row["successful"]}
    bindings = {}
    for run in design["runs"]:
        if (run["task_id"] in successful and run["corpus"] in ("autsl", "gsl")
                and callable(selection_binder)):
            rid = f"alloc_k10_20261202__{run['corpus']}__{Path(run['config']).stem}"
            selected = selection_binder(design["root"] / CURRENT_SELECTION, rid)
            require(selected.get("id") == rid, "Corrected allocation run identity mismatch")
            bindings[run["task_id"]] = selected
    evidence = Predictions(design["root"])
    created = datetime.fromisoformat(design["manifest"]["created_utc"]).timestamp()
    rows, reproduction = [], []
    historical_bindings = []
    for run in design["runs"]:
        if run["task_id"] not in successful:
            continue
        selected = bindings.get(run["task_id"])
        outcome, predicted = evidence.read(run["settings"], not_before=created, selection=selected)
        rows.append({k: run[k] for k in ("corpus", "allocation", "draw", "seed", "indices", "task_id", "config", "config_sha256")}
                    | outcome | {"corrected_selection": selected})
        if run["allocation"] == "learned_subset":
            diagnostic = {"corpus": run["corpus"], "seed": run["seed"],
                          "scope": "reproduction diagnostic, not a statistical equivalence test"}
            try:
                historical_path = Path(run["source"].replace("seed4000", f"seed{run['seed']}"))
                historical = yaml.safe_load(evidence.record(design["root"] / historical_path).read_text())
                changed = {k for k in historical.keys() | run["settings"].keys()
                           if historical.get(k) != run["settings"].get(k)}
                require(changed == {"save"}, "Historical replay config differs beyond output path")
                historical_selected = None
                if run["corpus"] in ("autsl", "gsl") and callable(selection_binder):
                    rid = f"stage2_hc__{run['corpus']}__{historical_path.stem}"
                    historical_selected = selection_binder(design["root"] / HISTORICAL_SELECTION, rid)
                    require(historical_selected.get("id") == rid, "Historical selection run identity mismatch")
                    historical_bindings.append(historical_selected)
                old, old_predictions = evidence.read(historical, selection=historical_selected)
                require(set(predicted) == set(old_predictions), "Historical replay test membership differs")
                diagnostic.update(status="checked",
                    new_minus_historical_accuracy_pp=outcome["accuracy_percent"] - old["accuracy_percent"],
                    prediction_disagreements=sum(predicted[v] != old_predictions[v] for v in predicted),
                    test_examples=len(predicted), historical_checkpoint_sha256=old["checkpoint_sha256"])
            except (OSError, ValueError, KeyError) as error:
                diagnostic.update(status="unavailable_or_not_comparable", reason=str(error))
            reproduction.append(diagnostic)
    report.update(status="complete" if secondary_ready else "complete_primary_secondary_incomplete",
                  results_inspected=True, runs=rows,
                  statistics=analyze_accuracies(rows), reproduction=reproduction,
                  historical_selection_bindings=historical_bindings,
                  checkpoint_rule="Best per-example validation among retained checkpoints for GSL/AUTSL; "
                                  "ASL Citizen aggregation was unaffected. No TEST-based checkpoint choice.",
                  protocol_correction="Validation aggregation was corrected before opening the allocation family. "
                                      "The original design, draws, seeds and nine-comparison analysis are unchanged.",
                  artifact_sha256=evidence.artifacts)
    return report


def write_new(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=ROOT / "analysis/alloc_k10_20261202")
    parser.add_argument("--plan", type=Path, default=ROOT / "docs/allocation_k10_analysis_plan_20261202.md")
    parser.add_argument("--results", action="store_true", help="Analyze only after all 135 primary tasks complete; otherwise status only")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out is not None and args.out.exists():
        parser.error(f"Refusing to replace an existing report: {args.out}")
    design = verify_design(args.batch, ROOT, args.plan)
    selection_binder = None
    if args.results:
        path = ROOT / "scripts/audit_legacy_selection_maps.py"
        spec = importlib.util.spec_from_file_location("allocation_legacy_binding", path)
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        selection_binder = helper.binder
    report = collect(design, scheduler_snapshot(design["arrays"]), results=args.results,
                     selection_binder=selection_binder)
    report.update(created_utc=datetime.now(timezone.utc).isoformat(),
                  analysis_source_sha256=sha256(__file__),
                  software_versions={"python": platform.python_version(),
                                     "scipy": SCIPY_VERSION, "pyyaml": yaml.__version__})
    if args.out is not None:
        write_new(args.out, report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
