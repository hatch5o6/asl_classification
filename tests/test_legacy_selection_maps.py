"""Synthetic bundles only. Never discover, hash or parse production outcomes."""

import copy
from contextlib import ExitStack
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from unittest.mock import patch

import yaml


SOURCE = Path(__file__).resolve().parents[1] / "scripts/audit_legacy_selection_maps.py"
SPEC = importlib.util.spec_from_file_location("legacy_selection_bridge", SOURCE)
bridge = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bridge)


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Bundle:
    """Small schema-1 fixtures with opaque, deliberately unparsable artifacts."""

    def __init__(self, root, *, changed=False, historical=False, batch=None, name="top10_seed4200"):
        self.root = root
        self.changed = changed
        self.historical = historical
        self.batch = batch or ("stage2_hc" if historical else "tf_controls_20261203")
        self.name = name
        self.rid = f"{self.batch}__autsl__{name}"
        self.folder = root / "analysis" / ("val_rescore_hist_20261203_v1" if historical else "val_rescore_20261203_v1")
        self.test_folder = root / "analysis" / ("val_rescore_hist_test_20261203_v1" if historical else "val_rescore_test_20261203_v1")
        self.parent_name = "alloc_k10_20261202" if historical else self.batch
        self.parent_folder = root / "analysis" / self.parent_name
        self.runtime = self.make_runtime(self.parent_folder)
        self.save = str(root / "outputs" / self.batch / name)
        self.config_path = (f"configs/stage2_hc/autsl/{name}.yaml" if historical else f"configs/acl2027/{self.batch}/autsl/{name}.yaml")
        self.config = {"save": self.save, "train_csv": "data/train.csv", "val_csv": "data/val.csv",
                       "test_csv": "data/test.csv", "class_id_csv": "data/classes.csv",
                       "joint_indices_file": "data/subset.json", "seed": 4200,
                       "normalization_scope": "global", "effective_batch_size": 4}
        self.input_pins = {}
        for key in ("train_csv", "val_csv", "test_csv", "class_id_csv"):
            self.input_pins[self.config[key]] = self.write(self.config[key], "identity,label\nfixture,0\n")
        self.input_pins["data/subset.json"] = self.write_json("data/subset.json", [501, 502])
        config_sha = self.write_config(self.config_path, self.config)
        self.parent_run = {"name": name, "corpus": "autsl", "mode": "train_test", "save": self.save,
                           "config": self.config_path, "config_sha256": config_sha,
                           "joint_indices_file": "data/subset.json", "indices": [501, 502]}
        self.parent_manifest = {"schema_version": 1, "runtime_sha256": self.runtime,
                                "input_sha256": self.input_pins, "runs": [self.parent_run]}
        self.parent_pins = {}
        self.pin_parent()
        self.names = [f"epoch={i}-step={i * 10}-val_loss=1.000000-val_acc=0.500000.ckpt" for i in (1, 2, 3)]
        counts = [4, 5, 4] if changed else [5, 4, 4]
        self.scores = [self.score(n, c) for n, c in zip(self.names, counts)]
        self.entry = {"id": self.rid, "batch": self.batch, "corpus": "autsl", "name": name,
                      "runtime_src": str((self.parent_folder / "runtime/src").relative_to(root)),
                      "config": self.config_path, "save": self.save, "tested_checkpoint": self.names[0],
                      "candidates": self.names, "config_sha256": config_sha,
                      "runtime_sha256": {k.removeprefix("runtime/src/"): v for k, v in self.runtime.items()},
                      "val_csv": "data/val.csv", "val_csv_sha256": self.input_pins["data/val.csv"],
                      "joint_indices_sha256": self.input_pins["data/subset.json"], "metrics_csv": []}
        self.manifest = {"schema_version": 1, "runs": 1, "tasks": [[self.rid]], "entries": [self.entry],
                         "runner_sha256": self.write(self.folder / "runtime/rescore_validation_checkpoints.py", "# frozen numerical helper\n")}
        self.result = {"id": self.rid, "array_task": "0", "job": "1001", "test_data_read": False,
                       "examples_in_split": 8, "batch_size": 4, "scores": self.scores}
        self.result_path = self.folder / "results" / f"{self.rid}.json"
        self.write_json(self.result_path, self.result)
        self.decision = self.make_decision()
        self.summary = {"decisions": [self.decision], "missing": [], "fidelity_failures": [], "runs_planned": 1, "runs_scored": 1}
        self.predictions = bridge.prediction_path(self.save, self.decision["selected_checkpoint"])
        self.original = bridge.prediction_path(self.save, self.names[0])
        self.row = {k: self.entry[k] for k in ("id", "batch", "corpus", "name")}
        self.row.update(checkpoint=self.decision["selected_checkpoint"], changed=changed, predictions=self.predictions)
        self.map = {"rule": "per-example validation accuracy over retained checkpoints", "runs": [self.row]}
        self.selection_path = self.folder / "selection.json"
        self.phase = {"test": self.test_folder.name}
        self.refresh()
        if changed:
            self.make_changed()
        for n in self.names:
            self.write(Path(self.save) / "checkpoints" / n, ("checkpoint:" + n).encode())
        self.write_artifacts(self.row["predictions"])

    def write(self, path, data):
        path = self.root / path
        path.parent.mkdir(parents=True, exist_ok=True)
        data = data.encode() if isinstance(data, str) else data
        path.write_bytes(data)
        return sha(data)

    def write_json(self, path, value):
        return self.write(path, json.dumps(value, indent=2))

    def write_config(self, path, value):
        return self.write(path, yaml.safe_dump(value))

    def make_runtime(self, folder):
        return {"runtime/src/" + name: self.write(folder / "runtime/src" / name, "# frozen " + name)
                for name in ("train.py", "models/lightning_asl.py", "models/skeleton_encoders.py",
                             "models/joint_pruning.py", "data/asl_dataset.py", "models/__init__.py")}

    def pin_parent(self):
        self.parent_pins[self.parent_name] = self.write_json(self.parent_folder / "manifest.json", self.parent_manifest)

    def score(self, name, correct):
        match = bridge.CHECKPOINT.fullmatch(name)
        return {"checkpoint": name, "sha256": sha(("checkpoint:" + name).encode()), "epoch": int(match[1]),
                "step": int(match[2]), "legacy_logged": float(match[4]), "correct": correct,
                "examples": 8, "per_example": correct / 8, "legacy_batch_mean": correct / 8,
                "batches": 2, "last_batch": {"size": 4, "correct": min(4, correct)}}

    def make_decision(self):
        pick, tied, fidelity = bridge.scores_checked(self.entry, self.result)
        d = {k: self.entry[k] for k in ("id", "batch", "corpus", "name", "save", "config", "runtime_src", "tested_checkpoint")}
        d.update(selected_checkpoint=pick["checkpoint"], selected_sha256=pick["sha256"], changed=self.changed,
                 selected_per_example=pick["per_example"], ties_at_best=len(tied), max_fidelity_error=fidelity)
        return d

    def refresh(self):
        # These fixture pins deliberately stand in for the registered production
        # identities. Changing a file without refreshing the pin fails closed.
        self.phase["manifest"] = self.write_json(self.folder / "manifest.json", self.manifest)
        self.phase["decisions"] = self.write_json(self.folder / "decisions.json", self.summary)
        self.write_json(self.folder / "launch_intent.json", {"manifest_sha256": self.phase["manifest"]})
        self.write_json(self.selection_path, self.map)

    def write_artifacts(self, predictions):
        return {predictions: self.write(predictions, b"opaque fixture: not a CSV"),
                predictions.removesuffix(".predictions.csv") + ".metrics.json":
                self.write(predictions.removesuffix(".predictions.csv") + ".metrics.json", b"opaque fixture: not JSON")}

    def make_changed(self):
        out = str(self.root / "fresh-test")
        checkpoint = str(Path(self.save) / "checkpoints" / self.decision["selected_checkpoint"])
        save = str(Path(out) / self.batch / "autsl" / self.name)
        config_path = str((self.test_folder / "configs" / f"{self.rid}.yaml").relative_to(self.root))
        self.test_config = dict(self.config, save=save, test_checkpoint=checkpoint)
        self.item = {"id": self.rid, "base_config": self.config_path, "base_config_sha256": self.entry["config_sha256"],
                     "runtime_src": self.entry["runtime_src"], "save": save, "checkpoint": checkpoint,
                     "checkpoint_sha256": self.decision["selected_sha256"], "test_csv": self.config["test_csv"],
                     "test_csv_sha256": self.input_pins["data/test.csv"], "original_predictions": self.original,
                     "config": config_path, "config_sha256": self.write_config(config_path, self.test_config)}
        self.test_manifest = {"schema_version": 1, "items": [self.item], "rescore_decisions_sha256": self.phase["decisions"],
                              "rescore_dir": str(self.folder), "output_root": out,
                              "runner_sha256": self.write(self.test_folder / "runtime/rescore_validation_checkpoints.py", "# old TEST runner")}
        self.refresh_test()
        self.row["predictions"] = bridge.prediction_path(save, self.decision["selected_checkpoint"])
        self.receipt(self.test_folder, 0, self.row["predictions"], rid=self.rid)
        self.refresh()

    def refresh_test(self):
        self.phase["test_manifest"] = self.write_json(self.test_folder / "manifest.json", self.test_manifest)
        self.write_json(self.test_folder / "launch_intent.json", {"manifest_sha256": self.phase["test_manifest"],
                                                                "rescore_decisions_sha256": self.phase["decisions"]})

    def receipt(self, folder, index, predictions, rid=None, recovery=None):
        hashes = self.write_artifacts(predictions)
        metrics = predictions.removesuffix(".predictions.csv") + ".metrics.json"
        if recovery:
            started = {"job_id": "2001", "manifest_sha256": self.recovery_pin,
                       "original_job_id": recovery["original_job_id"], "command": recovery["command"]}
            done = {"job_id": "2001", "original_job_id": recovery["original_job_id"], "mode": "TEST", "trained": False}
        else:
            started = {"job": "2001"}
            done = {"job": "2001", "id": rid, "scores_inspected": False}
        done.update(rows=3, predictions=predictions, predictions_sha256=hashes[predictions],
                    metrics=metrics, metrics_sha256=hashes[metrics])
        self.write_json(folder / f"state/{index}.started.json", started)
        self.write_json(folder / f"state/{index}.completed.json", done)

    def bind(self, **kwargs):
        with ExitStack() as stack:
            stack.enter_context(patch.object(bridge, "PHASES", {self.folder.name: self.phase}))
            stack.enter_context(patch.object(bridge, "PARENTS", self.parent_pins))
            for name, attr in (("RECOVERY_PIN", "recovery_pin"), ("REPEAT_PIN", "repeat_pin"), ("REPEAT_AUDIT_PIN", "repeat_audit_pin")):
                if hasattr(self, attr):
                    stack.enter_context(patch.object(bridge, name, getattr(self, attr)))
            return bridge.binder(self.selection_path, self.rid, root=self.root, **kwargs)

    def make_full_reference(self):
        pilot = "gru_autsl_pilot_20261202_seed" + self.name.removeprefix("full_seed")
        folder = self.root / "analysis" / pilot
        runtime = self.make_runtime(folder)
        # A difference outside the original five legacy pins is still compared
        # to the correct frozen parent, and the dispatch difference is reported.
        runtime["runtime/src/models/__init__.py"] = self.write(folder / "runtime/src/models/__init__.py", "# pilot version")
        config_path = str((folder / "configs/train_baseline.yaml").relative_to(self.root))
        training_config = {k: v for k, v in self.config.items() if k != "test_csv"}
        config_sha = self.write_config(config_path, training_config)
        pins = dict(runtime)
        pins["configs/train_baseline.yaml"] = config_sha
        pins.update({str(self.root / k): v for k, v in self.input_pins.items() if k != "data/test.csv"})
        m = {"source_and_input_sha256": pins, "configs": {"train": {"baseline": "configs/train_baseline.yaml"}}}
        self.parent_pins[pilot] = self.write_json(folder / "manifest.json", m)
        self.parent_run.update(mode="test", source=config_path)
        self.pin_parent()
        self.entry.update(config=config_path, config_sha256=config_sha,
                          runtime_src=str((folder / "runtime/src").relative_to(self.root)),
                          runtime_sha256={k.removeprefix("runtime/src/"): v for k, v in runtime.items()})
        self.decision.update(self.make_decision())
        self.refresh()

    def make_recovery(self):
        folder = self.root / "analysis" / bridge.RECOVERY
        checkpoint = str(Path(self.save) / "checkpoints" / self.names[0])
        save = str(self.root / "recovered-test" / self.name)
        config_path = str(folder / "configs" / (self.name + ".yaml"))
        c = dict(self.config, save=save, test_checkpoint=checkpoint)
        config_sha = self.write_config(config_path, c)
        row = {"name": self.name, "mode": "TEST", "original_save": self.save,
               "original_config": str(self.root / self.config_path), "save": save, "config": config_path,
               "checkpoint": checkpoint, "original_job_id": "999_0",
               "input_sha256": {str(self.root / self.config_path): self.entry["config_sha256"],
                                checkpoint: self.scores[0]["sha256"]}, "command": ["python", "-m", "TEST"]}
        self.recovery_manifest = {"runs": [row], "original_runtime": str(self.root / self.entry["runtime_src"] / "train.py"),
                                  "frozen_sha256": {"configs/" + self.name + ".yaml": config_sha}}
        self.recovery_pin = self.write_json(folder / "manifest.json", self.recovery_manifest)
        self.row["predictions"] = bridge.prediction_path(save, self.names[0])
        self.receipt(folder, 0, self.row["predictions"], recovery=row)
        self.refresh()

    def make_repeat(self):
        folder = self.root / "analysis" / bridge.REPEAT
        other_id = next(iter(bridge.EXCEPTIONS - {self.rid}))
        other = dict(self.entry, id=other_id)
        entries = sorted([copy.deepcopy(self.entry), other], key=lambda r: r["id"])
        index = [e["id"] for e in entries].index(self.rid)
        # Bind only inference inputs/runtime and metadata; the fixture checker
        # also has checkpoint pins but metadata mode must not open those bytes.
        pins = {str(self.root / self.entry["config"]): self.entry["config_sha256"],
                str(self.result_path): sha(self.result_path.read_bytes())}
        for p in (self.root / self.entry["runtime_src"]).rglob("*"):
            if p.is_file():
                pins[str(p)] = sha(p.read_bytes())
        pins.update({str(self.root / k): v for k, v in self.input_pins.items()})
        for s in self.scores:
            pins[str(Path(self.save) / "checkpoints" / s["checkpoint"])] = s["sha256"]
        self.repeat_manifest = {"entries": entries, "tasks": [[e["id"]] for e in entries],
                                "additional_input_sha256": pins,
                                "runner_sha256": self.write(folder / "runtime/rescore_validation_checkpoints.py", "# frozen validation helper")}
        self.repeat_pin = self.write_json(folder / "manifest.json", self.repeat_manifest)
        result = dict(self.result, array_task=str(index), job="3001")
        result_sha = self.write_json(folder / "results" / f"{self.rid}.json", result)
        self.write_json(folder / f"state/{index}.started.json", {"job": "3001", "manifest_sha256": self.repeat_pin})
        self.write_json(folder / f"state/{index}.completed.json", {"job": "3001", "ids": [self.rid],
                        "TRAIN": False, "TEST": False, "result_sha256": {self.rid: result_sha}})
        comparison = {"id": self.rid, "first_result_sha256": sha(self.result_path.read_bytes()),
                      "repeat_result_sha256": result_sha, "first_pick": self.decision["selected_checkpoint"],
                      "repeat_pick": self.decision["selected_checkpoint"], "same_retained_pick": True,
                      "all_per_example_counts_identical": True,
                      "candidates": [{"checkpoint": s["checkpoint"], "checkpoint_sha256": s["sha256"],
                                      "first_correct": s["correct"], "repeat_correct": s["correct"],
                                      "repeat_minus_first_correct": 0, "first_last_batch": s["last_batch"],
                                      "repeat_last_batch": s["last_batch"]} for s in self.scores]}
        self.repeat_report = {"manifest_sha256": self.repeat_pin, "selection_maps_changed": False,
                              "training_or_TEST_performed": False, "states": {f"16029654_{i}": ["COMPLETED", "0:0"] for i in (0, 1)},
                              "runs": [comparison, {"id": other_id}]}
        self.repeat_audit_pin = self.write_json(bridge.REPEAT_AUDIT, self.repeat_report)

    def make_scalar_agreement(self):
        # Fixture checkpoint filenames must reflect each saved scalar too.
        previous_names = list(self.names)
        self.names[:] = [n.replace("val_acc=0.500000", f"val_acc={s['per_example']:.6f}") for n, s in zip(self.names, self.scores)]
        for old, name, score in zip(previous_names, self.names, self.scores):
            score.update(checkpoint=name, legacy_logged=score["per_example"], sha256=sha(("checkpoint:" + name).encode()))
            self.write(Path(self.save) / "checkpoints" / name, "checkpoint:" + name)
        self.entry["tested_checkpoint"] = self.names[0]
        self.decision.update(self.make_decision())
        self.row["checkpoint"] = self.decision["selected_checkpoint"]
        self.original = bridge.prediction_path(self.save, self.names[0])
        self.row["predictions"] = bridge.prediction_path(self.save, self.row["checkpoint"])
        self.write_json(self.result_path, self.result)
        self.refresh()
        if self.changed:
            self.make_changed()
        self.write_artifacts(self.row["predictions"])


class LegacySelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def bundle(self, **kwargs):
        b = Bundle(self.root, **kwargs)
        b.make_scalar_agreement()
        return b

    def mutate_json(self, path, update):
        obj = json.loads(path.read_text())
        update(obj)
        path.write_text(json.dumps(obj))

    def test_unchanged_metadata_does_not_open_artifacts(self):
        b = self.bundle()
        opened = []
        actual = Path.open
        def guard(path, *args, **kwargs):
            self.assertNotIn("outputs", path.parts)
            opened.append(path)
            return actual(path, *args, **kwargs)
        with patch.object(Path, "open", guard):
            row = b.bind()
        self.assertEqual(row["predictions"], b.original)
        self.assertEqual(row["binding"]["profile"], bridge.PROFILE)
        self.assertFalse(row["binding"]["artifact_hashes_verified"])
        self.assertFalse(row["binding"]["prediction_identity_established"])
        self.assertFalse(row["binding"]["strict_schema2_certified"])
        self.assertTrue(opened)

    def test_changed_map_requires_exact_receipted_path(self):
        b = self.bundle(changed=True)
        self.assertTrue(b.bind()["changed"])
        b.row["predictions"] = str(self.root / "arbitrary.predictions.csv")
        b.refresh()
        with self.assertRaisesRegex(ValueError, "Selection row mismatch"):
            b.bind()

    def test_artifact_verification_is_opt_in_and_hashes_opaque_bytes(self):
        b = self.bundle(changed=True)
        row = b.bind(verify_artifacts=True)
        self.assertTrue(row["binding"]["artifact_hashes_verified"])
        Path(b.row["predictions"]).write_bytes(b"changed")
        b.bind()  # no outcome file access or artifact hash assertion in metadata mode
        with self.assertRaisesRegex(ValueError, "Artifact hash mismatch"):
            b.bind(verify_artifacts=True)

    def test_original_artifact_hash_is_observation_not_historical_attestation(self):
        b = self.bundle()
        row = b.bind(verify_artifacts=True)
        self.assertFalse(row["binding"]["artifact_observations"][b.original]["recorded_digest_verified"])

    def test_unknown_requested_set_rejected_before_per_run_read(self):
        b = self.bundle()
        b.result_path.unlink()
        with patch.object(bridge, "PHASES", {b.folder.name: b.phase}), self.assertRaisesRegex(ValueError, "Unknown required IDs"):
            bridge.audit_selection_map(b.selection_path, root=self.root, required_ids=[b.rid, "missing__autsl__id"])

    def test_unknown_map_and_empty_or_string_requests_fail(self):
        b = self.bundle()
        for ids in ([], b.rid):
            with self.assertRaises(ValueError):
                bridge.audit_selection_map(b.selection_path, root=self.root, required_ids=ids)
        with self.assertRaisesRegex(ValueError, "Unknown legacy"):
            bridge.binder(self.root / "unregistered/selection.json", b.rid, root=self.root)

    def test_manifest_and_original_decision_digests_are_enforced(self):
        b = self.bundle()
        for path in (b.folder / "manifest.json", b.folder / "decisions.json", b.parent_folder / "manifest.json"):
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.assertRaisesRegex(ValueError, "Input hash mismatch"):
                b.bind()
            path.write_bytes(original)

    def test_full_runtime_drift_including_init_and_extra_file(self):
        b = self.bundle()
        init = b.parent_folder / "runtime/src/models/__init__.py"
        original = init.read_bytes()
        init.write_bytes(b"drift")
        with self.assertRaisesRegex(ValueError, "Full frozen runtime"):
            b.bind()
        init.write_bytes(original)
        b.write(b.parent_folder / "runtime/src/unrecorded.py", "# extra")
        with self.assertRaisesRegex(ValueError, "Full frozen runtime"):
            b.bind()

    def test_input_and_subset_drift_fail_closed(self):
        b = self.bundle()
        for path in [b.config[k] for k in ("train_csv", "val_csv", "class_id_csv", "test_csv", "joint_indices_file")]:
            p = self.root / path
            original = p.read_bytes()
            p.write_bytes(b"drift")
            with self.assertRaises(ValueError):
                b.bind()
            p.write_bytes(original)

    def test_generated_subset_without_parent_byte_pin_requires_exact_ids(self):
        b = self.bundle()
        del b.parent_manifest["input_sha256"]["data/subset.json"]
        b.pin_parent()
        row = b.bind()
        self.assertEqual(row["binding"]["lineage"]["subset_parent_binding"],
                         "training_parent_indices_plus_legacy_validation_byte_pin")
        b.parent_run["indices"] = [501, 503]
        b.pin_parent()
        with self.assertRaisesRegex(ValueError, "landmark identities"):
            b.bind()

    def test_reused_subset_null_indices_requires_training_parent_byte_pin(self):
        b = self.bundle()
        b.parent_run["indices"] = None
        b.pin_parent()
        row = b.bind()
        self.assertEqual(row["binding"]["lineage"]["subset_parent_binding"], "training_parent_byte_pin")
        # An equally shaped, different subset cannot inherit the recorded pin.
        b.write_json("data/subset.json", [501, 503])
        with self.assertRaisesRegex(ValueError, "Input hash mismatch"):
            b.bind()

    def test_reused_subset_null_indices_without_parent_byte_pin_fails(self):
        b = self.bundle()
        b.parent_run["indices"] = None
        del b.parent_manifest["input_sha256"]["data/subset.json"]
        b.pin_parent()
        with self.assertRaisesRegex(ValueError, "lacks both indices and byte pin"):
            b.bind()

    def test_bad_counts_and_candidate_identity_fail(self):
        b = self.bundle()
        for mutate in (lambda r: r["scores"][0].update(correct=9),
                       lambda r: r["scores"].reverse(), lambda r: r.update(id="other"),
                       lambda r: r.update(test_data_read=True), lambda r: r.update(array_task="1"),
                       lambda r: r["scores"][0].update(step=900),
                       lambda r: r["scores"][0].update(legacy_batch_mean=0.99)):
            with self.subTest(mutate=mutate):
                obj = copy.deepcopy(b.result)
                mutate(obj)
                b.write_json(b.result_path, obj)
                with self.assertRaises(ValueError):
                    b.bind()
        b.write_json(b.result_path, b.result)

    def test_unapproved_mismatch_ignores_old_flip_certificate(self):
        b = Bundle(self.root)
        b.decision.update(fidelity_ok=True, prediction_flips_vs_training_validation={b.names[0]: 1},
                          certificate={"certified_best_of_all_logged": True})
        b.refresh()
        with self.assertRaisesRegex(ValueError, "Unapproved scalar"):
            b.bind()

    def test_ties_prefer_original_then_earliest_step(self):
        b = self.bundle()
        e = copy.deepcopy(b.entry)
        r = copy.deepcopy(b.result)
        r["scores"][1] = b.score(b.names[1], 5)
        r["scores"][1]["legacy_batch_mean"] = 5 / 8
        pick, ties, _ = bridge.scores_checked(e, r)
        self.assertEqual(pick["checkpoint"], e["tested_checkpoint"])
        self.assertEqual(len(ties), 2)
        e["tested_checkpoint"] = b.names[2]
        pick, _, _ = bridge.scores_checked(e, r)
        self.assertEqual(pick["step"], 10)

    def test_historical_reports_training_parent_unavailable(self):
        b = self.bundle(historical=True)
        row = b.bind()
        self.assertIsNone(row["binding"]["lineage"]["training_parent"])
        self.assertFalse(row["binding"]["lineage"]["training_parent_available"])
        self.assertEqual(row["binding"]["selection_scope"], "best_retained_not_all_epochs")

    def test_changed_receipt_identity_job_path_and_digest_format(self):
        b = self.bundle(changed=True)
        path = b.test_folder / "state/0.completed.json"
        original = path.read_bytes()
        for key, value in (("id", "other"), ("job", "999"), ("predictions", "arbitrary"),
                           ("metrics", "arbitrary"), ("predictions_sha256", "bad")):
            with self.subTest(key=key):
                self.mutate_json(path, lambda r: r.update({key: value}))
                with self.assertRaises(ValueError):
                    b.bind()
                path.write_bytes(original)

    def test_changed_config_allows_only_save_checkpoint(self):
        b = self.bundle(changed=True)
        b.test_config["seed"] = 999
        b.item["config_sha256"] = b.write_config(b.item["config"], b.test_config)
        b.refresh_test()
        with self.assertRaisesRegex(ValueError, "Unexpected full config"):
            b.bind()

    def test_changed_manifest_decisions_candidate_and_runtime_binding(self):
        b = self.bundle(changed=True)
        for key, value in (("checkpoint_sha256", "0" * 64), ("runtime_src", "other/runtime"),
                           ("original_predictions", "arbitrary"), ("base_config", "other.yaml")):
            with self.subTest(key=key):
                original = b.item[key]
                b.item[key] = value
                b.refresh_test()
                with self.assertRaises(ValueError):
                    b.bind()
                b.item[key] = original
        b.test_manifest["rescore_decisions_sha256"] = "0" * 64
        b.refresh_test()
        with self.assertRaisesRegex(ValueError, "decision/manifest"):
            b.bind()

    def test_duplicate_map_rows_and_duplicate_json_keys_rejected(self):
        b = self.bundle()
        b.map["runs"].append(b.row.copy())
        b.refresh()
        with self.assertRaisesRegex(ValueError, "Duplicate id"):
            b.bind()
        b.selection_path.write_text('{"runs": [], "runs": []}')
        with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
            b.bind()

    def test_full_reference_uses_original_dispatch_and_training_parent(self):
        b = self.bundle(batch="gru_stage2_v2_20261203", name="full_seed4200")
        b.make_full_reference()
        row = b.bind()
        lineage = row["binding"]["lineage"]
        self.assertIn("gru_autsl_pilot_20261202_seed4200", lineage["training_parent"])
        self.assertIn("gru_stage2_v2_20261203/runtime/src", lineage["original_test_runtime_src"])
        self.assertFalse(lineage["original_test_runtime_equals_training"])
        self.assertEqual(row["predictions"], b.original)
        b.row["predictions"] = str(self.root / "plausible-other-full" / Path(b.original).name)
        b.refresh()
        with self.assertRaisesRegex(ValueError, "Selection row mismatch"):
            b.bind()

    def test_full_reference_rejects_dispatch_config_drift(self):
        b = self.bundle(batch="gru_stage2_v2_20261203", name="full_seed4200")
        b.make_full_reference()
        b.config["seed"] = 1
        b.parent_run["config_sha256"] = b.write_config(b.config_path, b.config)
        b.pin_parent()
        with self.assertRaisesRegex(ValueError, "Unexpected full config"):
            b.bind()

    def test_all_six_recovery_names_have_exact_original_route(self):
        for k in (10, 24):
            for seed in (4200, 4201, 4202):
                with self.subTest(k=k, seed=seed):
                    root = self.root / f"fixture-{k}-{seed}"
                    b = Bundle(root, batch="gru_stage2_20261203", name=f"top{k}_seed{seed}")
                    b.make_scalar_agreement()
                    b.make_recovery()
                    row = b.bind(verify_artifacts=True)
                    self.assertIn("recovered-test", row["predictions"])
                    self.assertTrue(row["binding"]["original_artifacts_have_recorded_hashes"])
                    self.assertTrue(row["binding"]["artifact_observations"][row["predictions"]]["recorded_digest_verified"])

    def test_recovery_rejects_standard_run_prediction_route(self):
        b = self.bundle(batch="gru_stage2_20261203")
        b.make_recovery()
        b.row["predictions"] = b.original
        b.refresh()
        with self.assertRaisesRegex(ValueError, "Selection row mismatch"):
            b.bind()

    def test_recovery_checkpoint_hash_and_receipt_manifest_are_enforced(self):
        b = self.bundle(batch="gru_stage2_20261203")
        b.make_recovery()
        folder = self.root / "analysis" / bridge.RECOVERY
        self.mutate_json(folder / "state/0.started.json", lambda r: r.update(manifest_sha256="0" * 64))
        with self.assertRaisesRegex(ValueError, "Recovery receipt"):
            b.bind()
        b.make_recovery()
        row = b.recovery_manifest["runs"][0]
        row["input_sha256"][row["checkpoint"]] = "0" * 64
        b.recovery_pin = b.write_json(folder / "manifest.json", b.recovery_manifest)
        with self.assertRaisesRegex(ValueError, "Recovery checkpoint hash"):
            b.bind()

    def test_two_explicit_exceptions_require_repeat_counts_and_pick(self):
        for name in ("full_seed4201", "top270_seed4200"):
            with self.subTest(name=name):
                b = Bundle(self.root / name, batch="gru_stage2_v2_20261203", name=name)
                if name.startswith("full"):
                    b.make_full_reference()
                b.make_repeat()
                row = b.bind()
                self.assertEqual(row["binding"]["fidelity"]["status"], "explicit_validation_repeat_counts_and_pick_agree")
                self.assertFalse(row["binding"]["fidelity"]["historical_scalar_mismatch_resolved"])
                self.assertFalse(row["binding"]["prediction_identity_established"])

    def test_exception_without_explicit_repeat_audit_fails_closed(self):
        b = Bundle(self.root, batch="gru_stage2_v2_20261203", name="top270_seed4200")
        with self.assertRaises(FileNotFoundError):
            b.bind()

    def test_repeat_rejects_count_pick_candidate_or_receipt_drift(self):
        b = Bundle(self.root, batch="gru_stage2_v2_20261203", name="top270_seed4200")
        b.make_repeat()
        comparison = b.repeat_report["runs"][0]
        for key, value in (("repeat_pick", "wrong.ckpt"), ("all_per_example_counts_identical", False),
                           ("first_result_sha256", "0" * 64)):
            with self.subTest(key=key):
                original = comparison[key]
                comparison[key] = value
                b.repeat_audit_pin = b.write_json(bridge.REPEAT_AUDIT, b.repeat_report)
                with self.assertRaises(ValueError):
                    b.bind()
                comparison[key] = original
        comparison["candidates"][0]["repeat_correct"] += 1
        b.repeat_audit_pin = b.write_json(bridge.REPEAT_AUDIT, b.repeat_report)
        with self.assertRaisesRegex(ValueError, "Repeat counts"):
            b.bind()
        b.make_repeat()
        folder = self.root / "analysis" / bridge.REPEAT
        self.mutate_json(folder / "state/1.completed.json", lambda r: r.update(TEST=True))
        with self.assertRaisesRegex(ValueError, "Repeat receipt"):
            b.bind()

    def test_restrict_requested_ids_before_unrelated_outcomes_or_metadata(self):
        b = self.bundle(changed=True)
        other = "alloc_k10_20261202__autsl__sealed_fixture"
        # Keep this unrequested row's per-run metadata absent. It must never be
        # opened by a request for the existing control, even in byte-hash mode.
        e = dict(b.entry, id=other, batch="alloc_k10_20261202", name="sealed_fixture")
        b.manifest["entries"].append(e)
        b.manifest["tasks"].append([other])
        b.manifest["runs"] = 2
        b.summary["decisions"].append(dict(b.decision, id=other, changed=False))
        b.summary["runs_planned"] = b.summary["runs_scored"] = 2
        b.map["runs"].append(dict(b.row, id=other, predictions="sealed-fixture-never-open"))
        b.refresh()
        b.test_manifest["rescore_decisions_sha256"] = b.phase["decisions"]
        b.refresh_test()
        self.assertEqual(b.bind(verify_artifacts=True)["id"], b.rid)

    def test_artifact_access_waits_until_every_requested_lineage_passes(self):
        b = self.bundle()
        other = "tf_controls_20261203__autsl__unavailable"
        b.manifest["entries"].append(dict(b.entry, id=other, name="unavailable"))
        b.manifest["tasks"].append([other])
        b.manifest["runs"] = 2
        b.summary["decisions"].append(dict(b.decision, id=other, name="unavailable"))
        b.summary["runs_planned"] = b.summary["runs_scored"] = 2
        b.map["runs"].append(dict(b.row, id=other, name="unavailable"))
        b.refresh()
        actual = Path.open
        def guard(path, *args, **kwargs):
            self.assertNotIn("outputs", path.parts)
            return actual(path, *args, **kwargs)
        with patch.object(bridge, "PHASES", {b.folder.name: b.phase}), patch.object(bridge, "PARENTS", b.parent_pins), patch.object(Path, "open", guard):
            with self.assertRaises(FileNotFoundError):
                bridge.audit_selection_map(b.selection_path, root=self.root, required_ids=[b.rid, other], verify_artifacts=True)


ROOT = SOURCE.parents[1]


class UnpinnedRankingExceptionTests(unittest.TestCase):
    """tf_controls reused paper ranking files without a parent byte pin; only a cross-checked historical pin binds them."""

    RUN = "tf_controls_20261203__gsl__learned48_seed4000"
    MAP = "analysis/val_rescore_20261203_v1/selection.json"

    def setUp(self):
        spec = importlib.util.spec_from_file_location("legacy_real", ROOT / "scripts/audit_legacy_selection_maps.py")
        self.legacy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.legacy)
        if not (ROOT / self.MAP).exists():
            self.skipTest("Real selection map unavailable")

    def test_crosschecked_paper_ranking_file_binds_with_explicit_label(self):
        row = self.legacy.binder(ROOT / self.MAP, self.RUN)
        self.assertEqual(row["binding"]["lineage"]["subset_parent_binding"],
                         "legacy_validation_byte_pin_crosschecked_with_historical_plan_parent_unpinned")

    def test_refused_when_historical_pin_disagrees(self):
        with mock.patch.object(self.legacy, "historical_ranking_pins", return_value={}):
            with self.assertRaisesRegex(ValueError, "no matching historical pin"):
                self.legacy.binder(ROOT / self.MAP, self.RUN)

    def test_refused_for_batches_outside_the_named_exception(self):
        with mock.patch.object(self.legacy, "UNPINNED_RANKING_PARENTS", set()):
            with self.assertRaisesRegex(ValueError, "Parent subset lacks both indices and byte pin"):
                self.legacy.binder(ROOT / self.MAP, self.RUN)


if __name__ == "__main__":
    unittest.main()
