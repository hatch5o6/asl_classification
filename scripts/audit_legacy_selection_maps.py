"""Explicit adoption bridge for the two December 3 schema-1 selection maps.

``binder(selection_path, run_id)`` fits the reviewed v2 first-pass analyzer.
For a future allocation adapter use ``audit_selection_map(..., required_ids=...)``
with its locked IDs. Metadata validation never opens predictions, metrics or
checkpoints. ``verify_artifacts=True`` hashes those bytes, without parsing them,
only after every requested row passes. The caller owns the outcome gate.

This is not schema-2 certification. Old TEST dispatch pinned only part of its
inputs; comparing current bytes to a frozen training parent does not establish
what unpinned code ran then. Scalar agreement is not prediction identity, and
the selection rule covers retained checkpoints only. No files are written.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import re

import yaml


ROOT = Path(__file__).resolve().parents[1]
PROFILE = "legacy-dispatch-limited-current-audited"
PHASES = {
    "val_rescore_20261203_v1": {
        "manifest": "758ecd8e492ef7a57a0299563567254649e82605b391692a01e00cfc4f9e3a5d",
        "decisions": "fede658e2c0b490470aa46e9a7099acb4c7ff7b36476a40179efc6e11ad659ca",
        "test": "val_rescore_test_20261203_v1",
        "test_manifest": "c06f46aeddcd52b202f839aff63c18e9f89e8c7fb783c0db9d4fc3fd7fcc9d55",
    },
    "val_rescore_hist_20261203_v1": {
        "manifest": "c2401a160b6ed90e4f1f6a41ffe8443701061b304511554b32665461dd653be7",
        "decisions": "2025bbddddce484eeb8f791ecc2bbe949640f23209803ca43c5bf89cabf48b0a",
        "test": "val_rescore_hist_test_20261203_v1",
        "test_manifest": "5fb760cd4e0559f01686e95dbf55cf90e5efd81670707a91f3b13d344c97a466",
    },
}
# Manifest identities observed in the prelaunch bundles; not hashes of live code.
PARENTS = {
    "alloc_k10_20261202": "c84b36b64b52bc42c166a7dfcb19405e36c8c6268c15b3fb659a64a2dcb237be",
    "tf_controls_20261203": "7b8d726a1bb7e771f4bbe8c877d7c876708f54007c3d42bdfca328e98d2b3290",
    "gru_stage2_v2_20261203": "074ddd52cd5f2e809e868233baa01ab3fee311218bc9eedc45beaa1150916f1d",
    "gru_stage2_20261203": "c2c55fc6ffe5958af5604ede520a49a511e7ef148edec788ccba967d8d54b0ec",
    "gru_autsl_pilot_20261202_seed4200": "069ab7a1e919e70a4aeda15255a28b00794f92a3d4c88b1dca0990b796d07a8b",
    "gru_autsl_pilot_20261202_seed4201": "067e839153afd787e028a2d89e3dc609fc23030310469e77ec7a9d3337192b9e",
    "gru_autsl_pilot_20261202_seed4202": "ff5704a02e5dab08a595d03bc4eb11a75144fdc62b19e7fecf39940a4cd488bb",
    "gru_gsl_pilot_20261202_seed4200_v2": "6af3e242e595605d7b7b63ec29b6a0c958225637f46738178cfb6b3beb55d438",
    "gru_gsl_pilot_20261202_seed4201": "e2b4d1893ee3d00446d11536c03bcf45290253db434303d7f231d5551881689a",
    "gru_gsl_pilot_20261202_seed4202": "d2efa7ee502976f6d92a5f39b7daa262b18950257b065912c19eb85f6a96d016",
}
RECOVERY = "gru_stage2_autsl_test_recovery_20261203_v2"
RECOVERY_PIN = "8d6ad63652bfd8a38cf66869641086b170421846299bef7cb5d6e171d768464a"
REPEAT = "val_rescore_repeat_20261204_v2"
REPEAT_PIN = "dc12a31ac1fa18a5f214d59161ae685408e8979947768f4b6c789e17f357c330"
REPEAT_AUDIT = "analysis/validation_repeat_audit_20261204_v2.json"
REPEAT_AUDIT_PIN = "05c5d812b75cb043d4b64279b7ff76f537e6eea6c90ab3c118c9c5b1aca4d0af"
EXCEPTIONS = {"gru_stage2_v2_20261203__autsl__full_seed4201",
              "gru_stage2_v2_20261203__autsl__top270_seed4200"}
CHECKPOINT = re.compile(r"epoch=(\d+)-step=(\d+)-val_loss=([\d.]+)-val_acc=([\d.]+)\.ckpt")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def digest(value):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value), "Invalid SHA-256")
    return value


def indexed(rows, key="id"):
    result = {r[key]: r for r in rows}
    require(len(rows) == len(result), f"Duplicate {key}")
    return result


class Audit:
    """Observe each input consistently within one call; keep artifact IO separate."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.files = {}

    def path(self, path):
        p = Path(path)
        return p if p.is_absolute() else self.root / p

    def read(self, path, expected=None):
        path = self.path(path)
        before = path.stat()
        data = path.read_bytes()
        after = path.stat()
        identity = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
        require(identity(before) == identity(after), f"Input changed during read: {path}")
        value = hashlib.sha256(data).hexdigest()
        if expected is not None:
            require(value == digest(expected), f"Input hash mismatch: {path}")
        record = {"sha256": value, "size_bytes": after.st_size, "mtime_ns": after.st_mtime_ns}
        require(str(path) not in self.files or self.files[str(path)] == record, f"Input changed: {path}")
        self.files[str(path)] = record
        return data

    def sha(self, path):
        return self.files[str(self.path(path))]["sha256"]

    def json(self, path, expected=None):
        def reject(value):
            raise ValueError(f"Nonfinite JSON: {value}")
        def pairs(items):
            obj = {}
            for key, value in items:
                require(key not in obj, f"Duplicate JSON key: {key}")
                obj[key] = value
            return obj
        return json.loads(self.read(path, expected), parse_constant=reject, object_pairs_hook=pairs)

    def config(self, path, expected):
        value = yaml.safe_load(self.read(path, expected))
        require(isinstance(value, dict), "Expected configuration mapping")
        return value

    def runtime(self, path, expected):
        path = self.path(path)
        files = [p for p in path.rglob("*") if "__pycache__" not in p.parts and p.suffix != ".pyc"]
        require(not any(p.is_symlink() for p in files), "Runtime symlink")
        actual = {str(p.relative_to(path)): hashlib.sha256(self.read(p)).hexdigest()
                  for p in sorted(files) if p.is_file()}
        require(actual == expected and "train.py" in actual, f"Full frozen runtime differs: {path}")
        return actual


def parent(audit, name):
    require(name in PARENTS, "Unregistered training parent")
    folder = audit.root / "analysis" / name
    m = audit.json(folder / "manifest.json", PARENTS[name])
    pins = m.get("runtime_sha256", m.get("source_and_input_sha256", {}))
    runtime = {k.removeprefix("runtime/src/"): v for k, v in pins.items() if k.startswith("runtime/src/")}
    audit.runtime(folder / "runtime/src", runtime)
    inputs = m.get("input_sha256", {}) if "runtime_sha256" in m else {
        str(folder / k): v for k, v in pins.items() if not k.startswith("runtime/")}
    return folder, m, {str(audit.path(k)): v for k, v in inputs.items()}, runtime


def inputs(audit, config, pins, *, testing=True):
    keys = ["train_csv", "val_csv", "class_id_csv"] + (["test_csv"] if testing else [])
    if config.get("joint_indices_file"):
        keys.append("joint_indices_file")
    observed = {}
    for key in keys:
        require(config.get(key), f"Missing input {key}")
        path = str(audit.path(config[key]))
        require(path in pins, f"Unbound {key}: {path}")
        audit.read(path, pins[path])
        observed[key] = {"path": path, "sha256": pins[path]}
    return observed


def same_config(a, b, allowed=()):
    require(canonical({k: v for k, v in a.items() if k not in allowed}) ==
            canonical({k: v for k, v in b.items() if k not in allowed}), "Unexpected full config change")


def run_row(manifest, entry):
    rows = [r for r in manifest["runs"] if r["corpus"] == entry["corpus"] and
            (r.get("name") or Path(r["config"]).stem) == entry["name"]]
    require(len(rows) == 1, "Missing/ambiguous parent run")
    row = rows[0]
    require(row["save"] == entry["save"], "Parent save mismatch")
    return row


UNPINNED_RANKING_PARENTS = {"tf_controls_20261203"}


def historical_ranking_pins(audit):
    """Ranking-file pins recorded by the pinned historical validation plan, keyed by resolved path."""
    if not hasattr(audit, "_historical_ranking_pins"):
        phase = PHASES["val_rescore_hist_20261203_v1"]
        manifest = audit.json(audit.root / "analysis/val_rescore_hist_20261203_v1/manifest.json", phase["manifest"])
        pins = {}
        for entry in manifest["entries"]:
            config = audit.config(entry["config"], entry["config_sha256"])
            if config.get("joint_indices_file"):
                pins.setdefault(str(audit.path(config["joint_indices_file"])), set()).add(entry["joint_indices_sha256"])
        audit._historical_ranking_pins = pins
    return audit._historical_ranking_pins


def lineage(audit, e):
    """Bind the rescore runtime to the actual training parent when one exists."""
    config = audit.config(e["config"], e["config_sha256"])
    require(config["save"] == e["save"], "Training config save mismatch")
    historical = e["batch"] == "stage2_hc"
    full = e["batch"] == "gru_stage2_v2_20261203" and e["name"].startswith("full_seed")
    name = "alloc_k10_20261202" if historical else e["batch"]
    if full:
        seed = e["name"].removeprefix("full_seed")
        require(seed in ("4200", "4201", "4202"), "Unknown reference seed")
        name = f"gru_{e['corpus']}_pilot_20261202_seed{seed}"
        if (e["corpus"], seed) == ("gsl", "4200"):
            name += "_v2"
    folder, m, pins, runtime = parent(audit, name)
    expected_runtime = str((folder / "runtime/src").relative_to(audit.root))
    require(e["runtime_src"] == expected_runtime, "Wrong rescore runtime route")
    require(all(runtime.get(k) == v for k, v in e["runtime_sha256"].items()), "Legacy runtime pins disagree")
    require(set(e["runtime_sha256"]) >= {"train.py", "models/lightning_asl.py", "models/skeleton_encoders.py",
                                         "models/joint_pruning.py", "data/asl_dataset.py"}, "Missing legacy runtime pins")
    subset_binding = None
    if historical:
        require(e["config"] == f"configs/stage2_hc/{e['corpus']}/{e['name']}.yaml", "Historical config route")
        # The historical training parent was not frozen in these bundles.
        # Split/label identity is checked against the rescore runtime's parent;
        # the subset and full config were pinned in the legacy validation plan.
        if config.get("joint_indices_file"):
            pins[str(audit.path(config["joint_indices_file"]))] = e["joint_indices_sha256"]
            subset_binding = "legacy_validation_byte_pin_training_parent_unavailable"
    elif full:
        require(e["config"] == str((folder / "configs/train_baseline.yaml").relative_to(audit.root)), "Reference training config route")
        require(pins.get(str(audit.path(e["config"]))) == e["config_sha256"], "Pilot config pin mismatch")
    else:
        row = run_row(m, e)
        require(row["config"] == e["config"] and row["config_sha256"] == e["config_sha256"], "Parent config mismatch")
        if config.get("joint_indices_file"):
            subset = audit.json(config["joint_indices_file"])
            path = str(audit.path(config["joint_indices_file"]))
            require(row["joint_indices_file"] == config["joint_indices_file"] and
                    isinstance(subset, list) and
                    all(type(i) is int and 0 <= i < 543 for i in subset) and len(subset) == len(set(subset)),
                    "Parent landmark identities differ")
            # Reused learned subsets have indices:null in the training run row;
            # their existing file is byte-pinned in the parent input registry.
            # Generated subsets instead record inline IDs, sometimes without a
            # parent byte pin. Require the evidence actually recorded for each.
            crosschecked = False
            if row["indices"] is None:
                if path not in pins:
                    # Narrow exception: tf_controls_20261203 reused the paper's
                    # ranking files through the source config without a parent byte pin. Accept only
                    # those files, and only when the pinned historical validation plan independently
                    # records the same file with the same bytes as this run's validation-plan pin.
                    require(e["batch"] in UNPINNED_RANKING_PARENTS and
                            re.search(r"informed_selection_hc/topk/top_\d+_indices\.json$", config["joint_indices_file"]),
                            "Parent subset lacks both indices and byte pin")
                    require(historical_ranking_pins(audit).get(path) == {e["joint_indices_sha256"]},
                            "Parent subset lacks both indices and byte pin, and no matching historical pin")
                    crosschecked = True
            else:
                require(canonical(subset) == canonical(row["indices"]), "Parent landmark identities differ")
            subset_binding = ("legacy_validation_byte_pin_crosschecked_with_historical_plan_parent_unpinned" if crosschecked
                              else "training_parent_byte_pin" if path in pins
                              else "training_parent_indices_plus_legacy_validation_byte_pin")
            if path not in pins:
                pins[path] = e["joint_indices_sha256"]
    observed = inputs(audit, config, pins, testing=not full)
    require(e["val_csv"] == config["val_csv"] and observed["val_csv"]["sha256"] == e["val_csv_sha256"], "Validation split mismatch")
    require((observed.get("joint_indices_file") or {}).get("sha256") == e["joint_indices_sha256"], "Region input mismatch")
    dispatch_config, dispatch_runtime, dispatch_pins = config, runtime, pins
    if full:
        df, dm, dispatch_pins, dispatch_runtime = parent(audit, e["batch"])
        row = run_row(dm, e)
        require(row["mode"] == "test" and audit.path(row["source"]) == audit.path(e["config"]), "Reference original TEST route")
        dispatch_config = audit.config(row["config"], row["config_sha256"])
        same_config(config, dispatch_config, ("test_csv", "test_checkpoint"))
        require(dispatch_config.get("test_checkpoint") is None, "Reference original checkpoint rule changed")
        observed = inputs(audit, dispatch_config, dispatch_pins)
    evidence = {"training_parent": None if historical else str(folder / "manifest.json"),
                "training_parent_available": not historical,
                "rescore_runtime_parent": str(folder / "manifest.json"),
                "full_current_runtime_compared_to_parent": True,
                "original_test_runtime_equals_training": None if historical else dispatch_runtime == runtime,
                "original_test_runtime_src": str(audit.root / "analysis" / e["batch"] / "runtime/src") if full else str(audit.path(e["runtime_src"])),
                "inputs": observed,
                "subset_parent_binding": subset_binding,
                "historical_dispatch_full_pins": False}
    return config, dispatch_config, evidence


def scores_checked(e, result):
    require(result["id"] == e["id"] and result["test_data_read"] is False, "Validation result identity/scope")
    scores = result["scores"]
    require(scores and [s["checkpoint"] for s in scores] == e["candidates"] and
            len(set(e["candidates"])) == len(scores) and e["tested_checkpoint"] in e["candidates"], "Candidate mismatch")
    n, batch = result["examples_in_split"], result["batch_size"]
    require(type(n) is int and type(batch) is int and n > 0 and batch > 0, "Invalid validation dimensions")
    errors = []
    for s in scores:
        match = CHECKPOINT.fullmatch(s["checkpoint"])
        require(match and s["epoch"] == int(match[1]) and s["step"] == int(match[2]) and
                s["legacy_logged"] == float(match[4]), "Checkpoint filename metadata differs")
        digest(s["sha256"])
        require(type(s["correct"]) is int and 0 <= s["correct"] <= n and s["examples"] == n and
                math.isclose(s["per_example"], s["correct"] / n, abs_tol=1e-12, rel_tol=0), "Invalid validation counts")
        size, correct = s["last_batch"]["size"], s["last_batch"]["correct"]
        require(size == (n % batch or batch) and type(correct) is int and 0 <= correct <= size and
                0 <= s["correct"] - correct <= n - size and s["batches"] == math.ceil(n / batch), "Invalid last-batch counts")
        mean = ((s["correct"] - correct) / batch + correct / size) / s["batches"]
        require(math.isfinite(s["legacy_batch_mean"]) and math.isclose(s["legacy_batch_mean"], mean, abs_tol=1e-12, rel_tol=0), "Legacy scalar/count mismatch")
        errors.append(abs(mean - s["legacy_logged"]))
    tied = [s for s in scores if s["correct"] == max(r["correct"] for r in scores)]
    pick = next((s for s in tied if s["checkpoint"] == e["tested_checkpoint"]), min(tied, key=lambda s: s["step"]))
    return pick, tied, max(errors)


def repeat_evidence(audit, e, result, pick):
    require(e["id"] in EXCEPTIONS, "Unapproved scalar fidelity exception")
    report = audit.json(REPEAT_AUDIT, REPEAT_AUDIT_PIN)
    folder = audit.root / "analysis" / REPEAT
    m = audit.json(folder / "manifest.json", REPEAT_PIN)
    require(report["manifest_sha256"] == REPEAT_PIN and report["selection_maps_changed"] is False and
            report["training_or_TEST_performed"] is False, "Repeat audit scope mismatch")
    require(set(indexed(m["entries"])) == EXCEPTIONS and m["tasks"] == [[r["id"]] for r in m["entries"]], "Unexpected repeat plan")
    index = [r["id"] for r in m["entries"]].index(e["id"])
    require(canonical(m["entries"][index]) == canonical(e), "Repeat validation lineage differs")
    comparisons = indexed(report["runs"])
    require(set(comparisons) == EXCEPTIONS, "Repeat audit run identities differ")
    comparison = comparisons[e["id"]]
    audit.read(folder / "runtime/rescore_validation_checkpoints.py", m["runner_sha256"])
    first_path = audit.root / "analysis/val_rescore_20261203_v1/results" / f"{e['id']}.json"
    require(comparison["first_result_sha256"] == audit.sha(first_path), "First-pass digest differs from repeat audit")
    started = audit.json(folder / f"state/{index}.started.json")
    receipt = audit.json(folder / f"state/{index}.completed.json")
    require(started["manifest_sha256"] == REPEAT_PIN and started["job"] == receipt["job"] and
            receipt["ids"] == [e["id"]] and receipt["TRAIN"] is False and receipt["TEST"] is False,
            "Repeat receipt identity/scope mismatch")
    require(report["states"][f"16029654_{index}"] == ["COMPLETED", "0:0"], "Repeat audit job not completed")
    repeat = audit.json(folder / "results" / f"{e['id']}.json", comparison["repeat_result_sha256"])
    require(receipt["result_sha256"][e["id"]] == comparison["repeat_result_sha256"] and
            repeat["job"] == receipt["job"] and repeat["array_task"] == str(index), "Repeat result receipt mismatch")
    second_pick, _, _ = scores_checked(e, repeat)
    require(repeat["examples_in_split"] == result["examples_in_split"] and repeat["batch_size"] == result["batch_size"], "Repeat dimensions changed")
    require(comparison["same_retained_pick"] is True and comparison["all_per_example_counts_identical"] is True and
            comparison["first_pick"] == comparison["repeat_pick"] == pick["checkpoint"] == second_pick["checkpoint"], "Repeat pick mismatch")
    require(len(comparison["candidates"]) == len(result["scores"]), "Repeat audit candidate count mismatch")
    pins = m["additional_input_sha256"]
    for key, path in (("config_sha256", e["config"]), ("val_csv_sha256", e["val_csv"])):
        require(pins.get(str(audit.path(path))) == e[key], "Repeat input lineage missing")
    require(pins.get(str(first_path)) == audit.sha(first_path), "Repeat first-result pin missing")
    # Validate current complete frozen runtime and inference inputs against the
    # repeat's own prelaunch pins; checkpoint bytes remain an optional check.
    for path, record in list(audit.files.items()):
        if path in pins:
            require(record["sha256"] == pins[path], "Repeat frozen input changed")
        if path.startswith(str(audit.path(e["runtime_src"])) + "/"):
            require(pins.get(path) == record["sha256"], "Repeat complete runtime pin missing")
    for a, b, c in zip(result["scores"], repeat["scores"], comparison["candidates"]):
        require(a["checkpoint"] == b["checkpoint"] == c["checkpoint"] and
                a["sha256"] == b["sha256"] == c["checkpoint_sha256"] and
                a["correct"] == b["correct"] == c["first_correct"] == c["repeat_correct"] and
                c["repeat_minus_first_correct"] == 0 and a["last_batch"] == c["first_last_batch"] and
                b["last_batch"] == c["repeat_last_batch"], "Repeat counts/checkpoint evidence differs")
        checkpoint = str(audit.path(e["save"]) / "checkpoints" / a["checkpoint"])
        require(pins.get(checkpoint) == a["sha256"], "Repeat candidate pin missing")
    return {"status": "explicit_validation_repeat_counts_and_pick_agree", "audit": REPEAT_AUDIT,
            "audit_sha256": REPEAT_AUDIT_PIN, "historical_scalar_mismatch_resolved": False}


def prediction_path(save, checkpoint):
    return str(Path(save) / "predictions" / (checkpoint + ".predictions.csv"))


def receipt_artifacts(audit, folder, index, expected, *, recovery=None):
    started = audit.json(folder / f"state/{index}.started.json")
    receipt = audit.json(folder / f"state/{index}.completed.json")
    job_key = "job_id" if recovery else "job"
    require(isinstance(receipt[job_key], str) and receipt[job_key].isdigit() and
            started[job_key] == receipt[job_key], "Receipt job identity mismatch")
    if recovery:
        require(started["manifest_sha256"] == RECOVERY_PIN and started["command"] == recovery["command"] and
                started["original_job_id"] == receipt["original_job_id"] == recovery["original_job_id"] and
                receipt["mode"] == "TEST" and receipt["trained"] is False, "Recovery receipt identity mismatch")
    else:
        require(receipt["id"] == expected["id"] and receipt["scores_inspected"] is False, "Receipt run identity mismatch")
    predictions = expected["predictions"]
    metrics = predictions.removesuffix(".predictions.csv") + ".metrics.json"
    require(receipt["predictions"] == predictions and receipt["metrics"] == metrics and
            type(receipt["rows"]) is int and receipt["rows"] > 0, "Receipt artifact path mismatch")
    return {predictions: digest(receipt["predictions_sha256"]), metrics: digest(receipt["metrics_sha256"])}


def original_route(audit, e, base, tested_sha):
    original = prediction_path(e["save"], e["tested_checkpoint"])
    if e["batch"] != "gru_stage2_20261203":
        return original, {}
    require(e["corpus"] == "autsl" and e["name"] in {f"top{k}_seed{s}" for k in (10, 24) for s in (4200, 4201, 4202)}, "Unknown recovery identity")
    folder = audit.root / "analysis" / RECOVERY
    m = audit.json(folder / "manifest.json", RECOVERY_PIN)
    rows = indexed(m["runs"], "name")
    row = rows[e["name"]]
    index = [r["name"] for r in m["runs"]].index(e["name"])
    require(row["mode"] == "TEST" and row["original_save"] == e["save"] and
            audit.path(row["original_config"]) == audit.path(e["config"]) and
            row["checkpoint"] == str(Path(e["save"]) / "checkpoints" / e["tested_checkpoint"]), "Recovery original lineage mismatch")
    require(m["original_runtime"] == str(audit.path(e["runtime_src"]) / "train.py"), "Recovery runtime route mismatch")
    require(row["input_sha256"][str(audit.path(e["config"]))] == e["config_sha256"], "Recovery training config pin mismatch")
    require(row["input_sha256"].get(row["checkpoint"]) == tested_sha, "Recovery checkpoint hash mismatch")
    config_path = audit.path(row["config"])
    frozen_key = str(config_path.relative_to(folder))
    config = audit.config(config_path, m["frozen_sha256"][frozen_key])
    same_config(base, config, ("save", "test_checkpoint"))
    require(config["save"] == row["save"] and config["test_checkpoint"] == row["checkpoint"], "Recovery config route mismatch")
    original = prediction_path(row["save"], e["tested_checkpoint"])
    hashes = receipt_artifacts(audit, folder, index, {"predictions": original}, recovery=row)
    return original, hashes


def changed_route(audit, phase, plan_folder, e, decision, base, original, all_decisions):
    folder = audit.root / "analysis" / phase["test"]
    manifest = audit.json(folder / "manifest.json", phase["test_manifest"])
    intent = audit.json(folder / "launch_intent.json")
    require(manifest["schema_version"] == 1 and intent["manifest_sha256"] == phase["test_manifest"] and
            manifest["rescore_decisions_sha256"] == intent["rescore_decisions_sha256"] == phase["decisions"] and
            audit.path(manifest["rescore_dir"]) == plan_folder, "Old TEST decision/manifest binding mismatch")
    audit.read(folder / "runtime/rescore_validation_checkpoints.py", manifest["runner_sha256"])
    items = indexed(manifest["items"])
    require(set(items) == {d["id"] for d in all_decisions if d["changed"]}, "Old TEST item IDs differ")
    item = items[e["id"]]
    index = [r["id"] for r in manifest["items"]].index(e["id"])
    full = e["batch"] == "gru_stage2_v2_20261203" and e["name"].startswith("full_seed")
    base_path = f"configs/acl2027/{e['batch']}/{e['corpus']}/{e['name']}.yaml" if full else e["config"]
    require(item["base_config"] == base_path, "Old TEST base config route mismatch")
    actual_base = audit.config(item["base_config"], item["base_config_sha256"])
    same_config(base, actual_base)
    require(item["runtime_src"] == e["runtime_src"] and item["checkpoint_sha256"] == decision["selected_sha256"] and
            item["checkpoint"] == str(Path(e["save"]) / "checkpoints" / decision["selected_checkpoint"]) and
            item["original_predictions"] == original, "Old TEST candidate/runtime/original route mismatch")
    expected_save = str(Path(manifest["output_root"]) / e["batch"] / e["corpus"] / e["name"])
    require(item["save"] == expected_save and item["config"] == str((folder / "configs" / f"{e['id']}.yaml").relative_to(audit.root)), "Old TEST save/config route mismatch")
    config = audit.config(item["config"], item["config_sha256"])
    same_config(actual_base, config, ("save", "test_checkpoint"))
    require(config["save"] == item["save"] and config["test_checkpoint"] == item["checkpoint"] and
            item["test_csv"] == actual_base["test_csv"], "Old TEST full config mismatch")
    audit.read(item["test_csv"], item["test_csv_sha256"])
    predictions = prediction_path(item["save"], decision["selected_checkpoint"])
    hashes = receipt_artifacts(audit, folder, index, {"id": e["id"], "predictions": predictions})
    return predictions, hashes


def audit_selection_map(selection_path, *, required_ids, root=ROOT, verify_artifacts=False):
    """Return only explicitly requested rows with evidence; no outcome parsing.

    Schema identities are intentionally closed to these two known bundles. Tests
    replace their digest registries with synthetic fixture identities. Nothing
    infers provenance from a filename, a flip bound, or a map hash alone.
    """
    require(not isinstance(required_ids, str), "required_ids must be an explicit collection")
    requested = set(required_ids)
    require(requested and all(isinstance(r, str) and re.fullmatch(r"[A-Za-z0-9_]+__[a-z_]+__[A-Za-z0-9_]+", r) for r in requested), "Unknown/empty required IDs")
    audit = Audit(root)
    selection_path = audit.path(selection_path)
    folder = selection_path.parent
    require(folder.name in PHASES and selection_path == audit.root / "analysis" / folder.name / "selection.json", "Unknown legacy selection map")
    phase = PHASES[folder.name]
    manifest = audit.json(folder / "manifest.json", phase["manifest"])
    require(manifest["schema_version"] == 1 and "pinning_profile" not in manifest, "Expected legacy schema 1")
    entries = indexed(manifest["entries"])
    # Resolve the entire requested set before reading any per-run metadata or artifacts.
    require(requested <= entries.keys(), "Unknown required IDs")
    intent = audit.json(folder / "launch_intent.json")
    require(intent["manifest_sha256"] == phase["manifest"], "Validation prelaunch manifest differs")
    audit.read(folder / "runtime/rescore_validation_checkpoints.py", manifest["runner_sha256"])
    summary = audit.json(folder / "decisions.json", phase["decisions"])
    decisions = indexed(summary["decisions"])
    rows = indexed(audit.json(selection_path)["runs"])
    require(not summary["missing"] and set(entries) == set(decisions) == set(rows) and
            summary["runs_planned"] == summary["runs_scored"] == manifest["runs"] == len(entries), "Incomplete/extra selection identities")
    tasks = [rid for task in manifest["tasks"] for rid in task]
    require(len(tasks) == len(entries) and set(tasks) == set(entries), "Validation task coverage differs")
    results, artifacts = [], {}
    for rid in sorted(requested):
        e, d, row = entries[rid], decisions[rid], rows[rid]
        require(e["corpus"] in ("autsl", "gsl") and rid == f"{e['batch']}__{e['corpus']}__{e['name']}", "Run ID disagrees with lineage")
        require((folder.name == "val_rescore_hist_20261203_v1") == (e["batch"] == "stage2_hc"), "Wrong phase identity")
        for key in ("id", "batch", "corpus", "name", "save", "config", "runtime_src", "tested_checkpoint"):
            require(d[key] == e[key], f"Decision lineage differs: {key}")
        result_path = folder / "results" / f"{rid}.json"
        result = audit.json(result_path)
        task = next(i for i, ids in enumerate(manifest["tasks"]) if rid in ids)
        require(result["array_task"] == str(task), "Validation task identity differs")
        pick, tied, fidelity = scores_checked(e, result)
        changed = pick["checkpoint"] != e["tested_checkpoint"]
        require(d["selected_checkpoint"] == pick["checkpoint"] and d["selected_sha256"] == pick["sha256"] and
                d["changed"] is changed and d["ties_at_best"] == len(tied) and
                d["selected_per_example"] == pick["per_example"] and
                math.isclose(d["max_fidelity_error"], fidelity, abs_tol=1e-12, rel_tol=0), "Saved decision does not reproduce")
        _, base, evidence = lineage(audit, e)
        fidelity_evidence = {"status": "scalar_agreement", "tolerance": 2e-6}
        if fidelity > 2e-6 or rid in EXCEPTIONS:
            fidelity_evidence = repeat_evidence(audit, e, result, pick)
        tested_sha = next(s["sha256"] for s in result["scores"] if s["checkpoint"] == e["tested_checkpoint"])
        original, original_hashes = original_route(audit, e, base, tested_sha)
        predictions, hashes = (changed_route(audit, phase, folder, e, d, base, original, summary["decisions"])
                               if changed else (original, original_hashes))
        for key, expected in {"id": rid, "batch": e["batch"], "corpus": e["corpus"], "name": e["name"],
                              "checkpoint": pick["checkpoint"], "changed": changed, "predictions": predictions}.items():
            require(type(row[key]) is type(expected) and row[key] == expected, f"Selection row mismatch: {key}")
        metrics = predictions.removesuffix(".predictions.csv") + ".metrics.json"
        for score in result["scores"]:
            artifacts[str(Path(e["save"]) / "checkpoints" / score["checkpoint"])] = score["sha256"]
        for path in (predictions, metrics):
            artifacts[path] = hashes.get(path)
        binding = {"profile": PROFILE, "source_schema_version": 1, "strict_schema2_certified": False,
                   "selection_sha256": audit.sha(selection_path), "original_decisions_sha256": phase["decisions"],
                   "validation_manifest_sha256": phase["manifest"], "validation_result_sha256": audit.sha(result_path),
                   "validation_result_digest_recorded_at_dispatch": False,
                   "selected_checkpoint_sha256": pick["sha256"], "selection_scope": "best_retained_not_all_epochs",
                   "prediction_identity_established": False, "fidelity": fidelity_evidence,
                   "lineage": evidence, "artifact_hashes_verified": False,
                   "recorded_artifact_hashes": hashes,
                   "receipt_limit": "Old receipts lack schema2 manifest/config attestation; started/completed jobs agree. "
                                    "Scheduler array membership is not independently verified here.",
                   "original_artifacts_have_recorded_hashes": bool(original_hashes)}
        results.append(dict(row, binding=binding))
    # Intentionally deferred until all requested lineages/routes pass.
    if verify_artifacts:
        observed = {}
        for path, expected in artifacts.items():
            h = hashlib.sha256()
            with audit.path(path).open("rb") as stream:
                # Hash opaque bytes only: do not parse predictions or metrics.
                state = os.fstat(stream.fileno())
                for block in iter(lambda: stream.read(1 << 20), b""):
                    h.update(block)
                after = os.fstat(stream.fileno())
            require((state.st_size, state.st_mtime_ns) == (after.st_size, after.st_mtime_ns), "Artifact changed during hashing")
            actual = h.hexdigest()
            require(expected is None or actual == expected, f"Artifact hash mismatch: {path}")
            observed[path] = {"sha256": actual, "recorded_digest_verified": expected is not None}
        for row in results:
            row["binding"].update(artifact_hashes_verified=True, artifact_observations=observed)
    for row in results:
        row["binding"]["metadata_inputs"] = dict(audit.files)
    return results


def binder(selection_path, run_id, *, root=ROOT, verify_artifacts=False):
    """Single requested row callback for ``main(selection_binder=binder)``."""
    return audit_selection_map(selection_path, required_ids=[run_id], root=root,
                               verify_artifacts=verify_artifacts)[0]
