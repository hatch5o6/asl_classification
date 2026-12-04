"""CPU checks for scripts/rescore_validation_checkpoints.py (no GPU, no real checkpoints)."""

import importlib.util
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("rescore", ROOT / "scripts/rescore_validation_checkpoints.py")
rescore = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rescore)


def split(examples, batch):
    sizes = [batch] * (examples // batch)
    if examples % batch:
        sizes.append(examples % batch)
    return sizes


class RescoreTests(unittest.TestCase):
    def test_exact_relation_between_legacy_and_per_example_accuracy(self):
        generator = random.Random(20261203)
        for examples, batch in ((2330, 64), (4418, 64), (10304, 64), (37, 8)):
            sizes = split(examples, batch)
            factor = rescore.correction_factor(examples, batch)
            for _ in range(200):
                results = [(generator.randint(0, n), n) for n in sizes]
                scores = rescore.batch_scores(results)
                last = results[-1][0] / results[-1][1]
                legacy = scores["legacy_batch_mean"]
                self.assertAlmostEqual(scores["per_example"] - legacy, factor * (legacy - last), places=12)
                self.assertLessEqual(scores["per_example"], min(1.0, legacy * (1 + factor)) + 1e-12)
        self.assertEqual(rescore.correction_factor(10304, 64), 0.0)
        self.assertAlmostEqual(rescore.correction_factor(2330, 64), 38 / 2330)
        self.assertAlmostEqual(rescore.correction_factor(4418, 64), 62 / 4418)

    def test_checkpoint_names_and_the_original_strict_order_rule(self):
        names = ["epoch=3-step=40-val_loss=1.0-val_acc=0.500000.ckpt",
                 "epoch=5-step=60-val_loss=1.0-val_acc=0.600000.ckpt",
                 "epoch=4-step=50-val_loss=1.0-val_acc=0.600000.ckpt"]
        self.assertEqual(rescore.parse_checkpoint(names[1]), (5, 60, 0.6))
        self.assertEqual(rescore.legacy_pick(names), names[1])  # first of the tie in this order
        self.assertEqual(rescore.legacy_pick(names[::-1]), names[2])

    def entry_and_result(self, scores, tested, metrics_rows=()):
        directory = Path(self.temporary.name)
        metrics = directory / "metrics.csv"
        metrics.write_text("epoch,step,val_acc_epoch\n" + "".join(f"0,{s},{v}\n" for s, v in metrics_rows))
        entry = {"id": "b__gsl__r", "batch": "b", "corpus": "gsl", "name": "r", "save": "/s", "config": "c",
                 "runtime_src": "rt", "tested_checkpoint": tested, "metrics_csv": [str(metrics)]}
        result = {"examples_in_split": 2330, "batch_size": 64, "scores": scores}
        return entry, result

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)

    @staticmethod
    def score(step, logged, correct, recomputed=None):
        return {"checkpoint": f"epoch=1-step={step}-val_loss=1-val_acc={logged:.6f}.ckpt", "sha256": "x",
                "step": step, "legacy_logged": logged, "correct": correct, "examples": 2330,
                "per_example": correct / 2330,
                "batches": 37, "legacy_batch_mean": logged if recomputed is None else recomputed}

    def test_pick_changes_only_on_strictly_higher_per_example_accuracy(self):
        a, b = self.score(100, 0.600000, 1390), self.score(200, 0.599000, 1400)
        entry, result = self.entry_and_result([a, b], a["checkpoint"], [(99, 0.6), (199, 0.599)])
        decision = rescore.decide(entry, result)
        self.assertTrue(decision["changed"])
        self.assertEqual(decision["selected_checkpoint"], b["checkpoint"])
        self.assertTrue(decision["fidelity_ok"])

    def test_ties_keep_the_tested_checkpoint_else_the_earliest(self):
        a, b, c = self.score(100, 0.6, 1400), self.score(200, 0.61, 1400), self.score(300, 0.59, 1300)
        entry, result = self.entry_and_result([a, b, c], b["checkpoint"])
        self.assertFalse(rescore.decide(entry, result)["changed"])
        entry, result = self.entry_and_result([a, b, c], c["checkpoint"])
        decision = rescore.decide(entry, result)
        self.assertEqual(decision["selected_checkpoint"], a["checkpoint"])
        self.assertEqual(decision["ties_at_best"], 2)

    def test_fidelity_failure_is_reported(self):
        a = self.score(100, 0.6, 1400, recomputed=0.6004)
        entry, result = self.entry_and_result([a], a["checkpoint"])
        self.assertFalse(rescore.decide(entry, result)["fidelity_ok"])

    def test_minimum_consistent_flip_is_diagnostic_and_never_certifies_acceptance(self):
        def score(step, correct, error):
            return {"checkpoint": f"epoch=1-step={step}-val_loss=1-val_acc=0.5.ckpt", "sha256": "x", "step": step,
                    "legacy_logged": .5, "legacy_batch_mean": .5 + error, "correct": correct,
                    "per_example": correct / 2330, "batches": 37}
        one_flip = 1 / (64 * 37)
        safe = [score(10, 1400, one_flip), score(20, 1398, 0.0)]
        entry, result = self.entry_and_result(safe, safe[0]["checkpoint"])
        decision = rescore.decide(entry, result)
        self.assertFalse(decision["fidelity_ok"])
        self.assertFalse(decision["scalar_fidelity_exact"])
        self.assertEqual(decision["decision_status"], "unresolved_fidelity")
        self.assertEqual(decision["selected_checkpoint"], safe[0]["checkpoint"])
        self.assertEqual(decision["minimum_consistent_flips"][safe[0]["checkpoint"]], 1)
        self.assertFalse(decision["certificate"]["certified_best_of_all_logged"])
        fragile = [score(10, 1400, one_flip), score(20, 1400, 0.0)]
        entry, result = self.entry_and_result(fragile, fragile[1]["checkpoint"])
        self.assertFalse(rescore.decide(entry, result)["fidelity_ok"])
        two = [score(10, 1400, 2 * one_flip), score(20, 1390, 0.0)]
        entry, result = self.entry_and_result(two, two[0]["checkpoint"])
        self.assertFalse(rescore.decide(entry, result)["fidelity_ok"])

    def test_scalar_agreement_does_not_establish_prediction_identity(self):
        before = rescore.batch_scores([(32, 64)] * 69 + [(1, 2)])
        after = rescore.batch_scores([(64, 64)] + [(32, 64)] * 68 + [(0, 2)])
        self.assertEqual(before["legacy_batch_mean"], after["legacy_batch_mean"])
        self.assertEqual(after["correct"] - before["correct"], 31)
        score = self.score(100, .6, 1400)
        entry, result = self.entry_and_result([score], score["checkpoint"])
        decision = rescore.decide(entry, result)
        self.assertTrue(decision["scalar_fidelity_exact"])
        self.assertFalse(decision["prediction_identity_established"])

    def test_one_flip_minimum_is_compatible_with_many_actual_changes(self):
        before = rescore.batch_scores([(32, 64)] * 69 + [(1, 2)])
        after = rescore.batch_scores([(64, 64), (33, 64)] + [(32, 64)] * 67 + [(0, 2)])
        score = {"legacy_batch_mean": after["legacy_batch_mean"],
                 "legacy_logged": before["legacy_batch_mean"], "batches": 70}
        self.assertEqual(rescore.implied_flips(score, 64, 4418), 1)
        self.assertEqual(after["correct"] - before["correct"], 32)

    def test_minimum_flip_search_is_not_truncated_at_ten_full_batch_flips(self):
        score = {"legacy_batch_mean": .5 + 50 / (64 * 70), "legacy_logged": .5, "batches": 70}
        self.assertEqual(rescore.implied_flips(score, 64, 4418), 16)

    def test_certificate_uses_non_retained_logged_validations_only(self):
        a = self.score(100, 0.600000, 1400)
        # Retained row (step 99) is excluded; a non-retained 0.59 could reach 0.59*(1+38/2330) < 1400/2330.
        entry, result = self.entry_and_result([a], a["checkpoint"], [(99, 0.6), (49, 0.59)])
        certificate = rescore.decide(entry, result)["certificate"]
        self.assertTrue(certificate["logged_bound_below_fresh_pick"])
        self.assertFalse(certificate["certified_best_of_all_logged"])
        entry, result = self.entry_and_result([a], a["checkpoint"], [(99, 0.6), (49, 0.5995)])
        self.assertFalse(rescore.decide(entry, result)["certificate"]["logged_bound_below_fresh_pick"])

    def fake_rescore(self, changed=True):
        base = Path(tempfile.mkdtemp(dir=self.temporary.name))
        root = base / "project"
        (root / "configs").mkdir(parents=True)
        (root / "data").mkdir()
        for name in ("test", "train", "val"):
            (root / f"data/{name}.csv").write_text("rgb_path,depth_path,skel_path,label\na,,,0\nb,,,1\n")
        (root / "data/classes.csv").write_text("ClassId,TR,EN\n0,a,a\n1,b,b\n")
        (root / "data/subset.json").write_text("[1,2]")
        runtime = root / "rt"
        runtime.mkdir()
        (runtime / "train.py").write_text("# synthetic frozen runtime\n")
        (runtime / "helper.py").write_text("# transitive source input\n")
        save = root / "old/run"
        (save / "checkpoints").mkdir(parents=True)
        config = {"save": str(save), "test_csv": "data/test.csv", "val_csv": "data/val.csv",
                  "train_csv": "data/train.csv", "class_id_csv": "data/classes.csv",
                  "joint_indices_file": "data/subset.json", "test_checkpoint": None, "seed": 4000}
        import yaml
        (root / "configs/run.yaml").write_text(yaml.safe_dump(config))
        a, b = self.score(10, .6, 1390), self.score(20, .599, 1400 if changed else 1380)
        for score in (a, b):
            checkpoint = save / "checkpoints" / score["checkpoint"]
            checkpoint.write_bytes(score["checkpoint"].encode())
            score["sha256"] = rescore.sha256(checkpoint)
        entry = {"id": "alloc__gsl__run", "batch": "alloc", "corpus": "gsl", "name": "run",
                 "save": str(save), "config": "configs/run.yaml", "runtime_src": "rt",
                 "tested_checkpoint": a["checkpoint"], "candidates": [a["checkpoint"], b["checkpoint"]],
                 "metrics_csv": [], "config_sha256": rescore.sha256(root / "configs/run.yaml"),
                 "runtime_sha256": rescore.runtime_hashes(runtime),
                 "joint_indices_sha256": rescore.sha256(root / "data/subset.json")}
        rescore_dir = root / "analysis/rescore"
        (rescore_dir / "results").mkdir(parents=True)
        (rescore_dir / "manifest.json").write_text(json.dumps({"schema_version": 1, "entries": [entry]}))
        result = {"id": entry["id"], "examples_in_split": 2330, "batch_size": 64, "scores": [a, b]}
        (rescore_dir / "results" / f"{entry['id']}.json").write_text(json.dumps(result))
        rescore.summarize(rescore_dir)
        return root, rescore_dir

    @staticmethod
    def alter_json(path, update):
        data = json.loads(path.read_text())
        update(data)
        path.write_text(json.dumps(data))

    def fake_test_plan(self):
        root, rd = self.fake_rescore()
        td = root / "analysis/test"
        manifest = rescore.test_plan(rd, td, root / "fresh", root=root)
        return root, rd, td, manifest["items"][0]

    def finish_fixture(self, root, td, item):
        with redirect_stdout(io.StringIO()):
            rescore.test_prepare(td, 0, root=root)
        predictions = Path(item["save"]) / "predictions" / (Path(item["checkpoint"]).name + ".predictions.csv")
        predictions.parent.mkdir()
        predictions.write_text("test_video,label,prediction\na,0,0\nb,1,0\n")
        predictions.with_name(predictions.name.replace(".predictions.csv", ".metrics.json")).write_text("{}")
        rescore.test_finish(td, 0, root=root)
        return predictions

    def original_registry(self, root, rd):
        decision = json.loads((rd / "decisions.json").read_text())["decisions"][0]
        predictions = Path(rescore.original_predictions(decision, root))
        predictions.parent.mkdir(parents=True)
        predictions.write_text("test_video,label,prediction\na,0,0\nb,1,0\n")
        metrics = predictions.with_name(predictions.name.replace(".predictions.csv", ".metrics.json"))
        metrics.write_text("{}")
        receipt = {"schema_version": 2, "id": decision["id"], "config": decision["config"],
                   "config_sha256": rescore.sha256(root / decision["config"]),
                   "checkpoint": str(Path(decision["save"]) / "checkpoints" / decision["selected_checkpoint"]),
                   "checkpoint_sha256": decision["selected_sha256"], "predictions": str(predictions),
                   "predictions_sha256": rescore.sha256(predictions), "metrics": str(metrics),
                   "metrics_sha256": rescore.sha256(metrics)}
        registry = rd / "original_artifacts.json"
        registry.write_text(json.dumps({"schema_version": 2, "provenance_profile": "legacy-original-artifacts-audited",
                                       "rescore_decisions_sha256": rescore.sha256(rd / "decisions.json"),
                                       "receipts": [receipt]}))
        return registry

    def test_test_plan_changes_only_save_and_test_checkpoint(self):
        import yaml
        root, rescore_dir = self.fake_rescore()
        output = root / "outputs"
        manifest = rescore.test_plan(rescore_dir, root / "analysis/test", output, root=root)
        self.assertEqual(len(manifest["items"]), 1)
        item = manifest["items"][0]
        config = yaml.safe_load((root / item["config"]).read_text())
        self.assertEqual(config["save"], str(output / "alloc/gsl/run"))
        self.assertEqual(config["test_checkpoint"], item["checkpoint"])
        base = yaml.safe_load((root / "configs/run.yaml").read_text())
        self.assertEqual({k: v for k, v in config.items() if k not in ("save", "test_checkpoint")},
                         {k: v for k, v in base.items() if k not in ("save", "test_checkpoint")})
        self.assertEqual(manifest["schema_version"], 2)
        self.assertEqual(manifest["source_pinning_profile"], rescore.LEGACY_PINS)
        self.assertEqual(item["input_sha256"], rescore.inference_hashes(base, root, testing=True))
        self.assertIn("helper.py", item["runtime_sha256"])
        self.assertFalse(output.exists())  # fresh outputs are created only by the GPU task
        with self.assertRaises(FileExistsError):
            rescore.test_plan(rescore_dir, root / "analysis/test", output, root=root)

    def test_selection_keeps_unchanged_predictions_and_requires_tests_for_changes(self):
        root, rescore_dir = self.fake_rescore(changed=False)
        with self.assertRaisesRegex(ValueError, "original artifact receipts"):
            rescore.selection(rescore_dir, root=root)
        registry = self.original_registry(root, rescore_dir)
        rows = rescore.selection(rescore_dir, root=root, original_receipts=registry)["runs"]
        self.assertFalse(rows[0]["changed"])
        self.assertEqual(rows[0]["provenance_profile"], "legacy-original-artifacts-audited")
        root, rescore_dir = self.fake_rescore(changed=True)
        with self.assertRaisesRegex(ValueError, "No TEST for changed pick"):
            rescore.selection(rescore_dir, root=root)

    def test_incomplete_or_unfaithful_rescoring_cannot_plan_tests(self):
        root, rescore_dir = self.fake_rescore()
        data = json.loads((rescore_dir / "decisions.json").read_text())
        data["fidelity_failures"] = ["alloc__gsl__run"]
        (rescore_dir / "decisions.json").write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "fidelity"):
            rescore.test_plan(rescore_dir, root / "analysis/test", Path(self.temporary.name) / "o", root=root)

    def test_strict_selection_and_metadata_positive_fixture(self):
        root, rd, td, item = self.fake_test_plan()
        self.finish_fixture(root, td, item)
        audit = rescore.selection_metadata(rd, td, root=root)
        self.assertEqual(audit["status"], "metadata_only_not_accepted")
        self.assertFalse(audit["outcome_hashes_verified"])
        accepted = rescore.selection(rd, td, root=root)
        self.assertTrue(accepted["outcome_hashes_verified"])
        self.assertEqual(accepted["runs"][0]["checkpoint"], Path(item["checkpoint"]).name)

    def test_incomplete_bad_fidelity_or_unresolved_decision_cannot_select(self):
        changes = [lambda x: x.update(missing=["unscored"]),
                   lambda x: x.update(fidelity_failures=["alloc__gsl__run"]),
                   lambda x: x["decisions"][0].update(decision_status="unresolved_fidelity"),
                   lambda x: x.update(runs_scored=0),
                   lambda x: x["decisions"].append(dict(x["decisions"][0]))]
        for update in changes:
            with self.subTest(update=update):
                root, rd = self.fake_rescore(changed=False)
                self.alter_json(rd / "decisions.json", update)
                with self.assertRaises(ValueError):
                    rescore.selection_metadata(rd, root=root)

    def test_legacy_decisions_and_test_plans_are_audit_only(self):
        root, rd = self.fake_rescore()
        self.alter_json(rd / "decisions.json", lambda x: x.pop("schema_version"))
        with self.assertRaisesRegex(ValueError, "audit-only"):
            rescore.selection(rd, root=root)
        audit = rescore.validation_metadata(rd, required_ids=["alloc__gsl__run"])
        self.assertEqual(audit["source_pinning_profile"], rescore.LEGACY_PINS)
        self.assertEqual(audit["status"], "validation_metadata_only_not_accepted")
        self.assertFalse(audit["test_data_read"])
        root, rd, td, item = self.fake_test_plan()
        self.alter_json(td / "manifest.json", lambda x: x.update(schema_version=1))
        with self.assertRaisesRegex(ValueError, "audit-only"):
            rescore.test_prepare(td, 0, root=root)

    def test_wrong_decision_digest_cannot_select(self):
        root, rd, td, item = self.fake_test_plan()
        self.finish_fixture(root, td, item)
        self.alter_json(td / "manifest.json", lambda x: x.update(rescore_decisions_sha256="0" * 64))
        with self.assertRaisesRegex(ValueError, "decision digest"):
            rescore.selection_metadata(rd, td, root=root)

    def test_receipt_identity_config_checkpoint_and_hash_bindings(self):
        changes = {"id": "other__autsl__run", "config": "other.yaml", "config_sha256": "0" * 64,
                   "checkpoint": "/other.ckpt", "checkpoint_sha256": "0" * 64,
                   "manifest_sha256": "0" * 64, "item_sha256": "0" * 64,
                   "predictions": "/unrelated.predictions.csv", "predictions_sha256": None}
        for key, value in changes.items():
            with self.subTest(key=key):
                root, rd, td, item = self.fake_test_plan()
                self.finish_fixture(root, td, item)
                self.alter_json(td / "state/0.completed.json", lambda x: x.update({key: value}))
                with self.assertRaises(ValueError):
                    rescore.selection_metadata(rd, td, root=root)

    def test_artifact_hashes_are_enforced_but_metadata_does_not_open_outcomes(self):
        root, rd, td, item = self.fake_test_plan()
        predictions = self.finish_fixture(root, td, item)
        predictions.write_text("changed bytes")
        self.assertFalse(rescore.selection_metadata(rd, td, root=root)["outcome_hashes_verified"])
        with self.assertRaisesRegex(ValueError, "artifact hash"):
            rescore.selection(rd, td, root=root)
        predictions.unlink()
        self.assertEqual(rescore.selection_metadata(rd, td, root=root)["status"], "metadata_only_not_accepted")

    def test_validation_audit_does_not_accept_old_minimum_flip_certificate(self):
        root, rd = self.fake_rescore()
        entry = json.loads((rd / "manifest.json").read_text())["entries"][0]
        result_path = rd / "results" / f"{entry['id']}.json"
        self.alter_json(result_path, lambda x: x["scores"][0].update(legacy_batch_mean=.6 + 1 / (64 * 37)))
        audit = rescore.validation_metadata(rd)
        decision = audit["decisions"][0]
        self.assertEqual(decision["decision_status"], "unresolved_fidelity")
        self.assertEqual(decision["minimum_consistent_flips"], {entry["tested_checkpoint"]: 1})
        self.assertNotIn("certificate", decision)
        self.assertFalse(decision["prediction_identity_established"])

    def test_future_dispatch_pins_all_requested_inference_inputs(self):
        paths = ["data/train.csv", "data/classes.csv", "data/test.csv", "data/subset.json", "rt/helper.py"]
        for path in paths:
            with self.subTest(path=path):
                root, rd, td, item = self.fake_test_plan()
                (root / path).write_text("changed bytes")
                with self.assertRaises(ValueError):
                    rescore.test_prepare(td, 0, root=root)
                self.assertFalse(Path(item["save"]).exists())

    def test_checkpoint_and_runtime_inventory_changes_are_rejected(self):
        root, rd, td, item = self.fake_test_plan()
        Path(item["checkpoint"]).write_bytes(b"changed checkpoint")
        with self.assertRaisesRegex(ValueError, "Checkpoint changed"):
            rescore.test_prepare(td, 0, root=root)
        root, rd, td, item = self.fake_test_plan()
        (root / "rt/new_helper.py").write_text("# added code")
        with self.assertRaisesRegex(ValueError, "runtime changed"):
            rescore.test_prepare(td, 0, root=root)

    def test_dispatch_completion_and_summary_never_overwrite(self):
        root, rd, td, item = self.fake_test_plan()
        self.finish_fixture(root, td, item)
        with self.assertRaises(FileExistsError), redirect_stdout(io.StringIO()):
            rescore.test_prepare(td, 0, root=root)
        with self.assertRaises(FileExistsError):
            rescore.test_finish(td, 0, root=root)
        with self.assertRaises(FileExistsError):
            rescore.summarize(rd)

    def test_finish_requires_exact_checkpoint_filename(self):
        root, rd, td, item = self.fake_test_plan()
        with redirect_stdout(io.StringIO()):
            rescore.test_prepare(td, 0, root=root)
        folder = Path(item["save"]) / "predictions"
        folder.mkdir()
        (folder / (Path(item["checkpoint"]).name + ".unrelated.predictions.csv")).write_text("header\n")
        with self.assertRaisesRegex(ValueError, "Expected one predictions"):
            rescore.test_finish(td, 0, root=root)

    def test_required_ids_do_not_read_unrequested_receipts_or_outcome_artifacts(self):
        root, rd, td, item = self.fake_test_plan()
        self.finish_fixture(root, td, item)
        sealed_id = "allocation__autsl__sealed"
        manifest_path = rd / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        extra_entry = dict(manifest["entries"][0], id=sealed_id, name="sealed")
        manifest["entries"].append(extra_entry)
        manifest_path.write_text(json.dumps(manifest))
        summary_path = rd / "decisions.json"
        summary = json.loads(summary_path.read_text())
        extra_decision = dict(summary["decisions"][0], id=sealed_id, name="sealed",
                              fidelity_ok=False, decision_status="unresolved_fidelity")
        summary["decisions"].append(extra_decision)
        summary.update(source_manifest_sha256=rescore.sha256(manifest_path), runs_planned=2, runs_scored=2,
                       fidelity_failures=[sealed_id], unresolved_fidelity=[sealed_id])
        summary_path.write_text(json.dumps(summary))
        test_manifest_path = td / "manifest.json"
        test_manifest = json.loads(test_manifest_path.read_text())
        sealed_root = root / "sealed"
        test_manifest["items"].append(dict(item, id=sealed_id, save=str(sealed_root),
                                           checkpoint=str(sealed_root / "weights.ckpt")))
        test_manifest["rescore_decisions_sha256"] = rescore.sha256(summary_path)
        test_manifest_path.write_text(json.dumps(test_manifest))
        self.alter_json(td / "state/0.completed.json", lambda x: x.update(rescore.receipt_binding(td, item)))
        original_sha, original_read = rescore.sha256, Path.read_text

        def check_path(path):
            path = Path(path)
            self.assertFalse(path.is_relative_to(sealed_root))
            self.assertNotEqual(path, td / "state/1.completed.json")
            self.assertNotEqual(path, rd / "results" / f"{sealed_id}.json")

        def guarded_sha(path):
            check_path(path)
            return original_sha(path)

        def guarded_read(path, *args, **kwargs):
            check_path(path)
            return original_read(path, *args, **kwargs)

        with patch.object(rescore, "sha256", side_effect=guarded_sha), patch.object(Path, "read_text", guarded_read):
            audit = rescore.selection_metadata(rd, td, root=root, required_ids=[item["id"]])
            self.assertEqual([r["id"] for r in audit["runs"]], [item["id"]])
            self.assertTrue(rescore.selection(rd, td, root=root, required_ids=[item["id"]])["outcome_hashes_verified"])
        with self.assertRaisesRegex(ValueError, "fidelity"):
            rescore.selection_metadata(rd, td, root=root)
        with self.assertRaisesRegex(ValueError, "required_ids"):
            rescore.selection_metadata(rd, td, root=root, required_ids=["unknown"])
        # A consumer's completeness check is scoped as well: unrelated pending
        # allocation validation evidence must not block a complete requested run.
        summary["decisions"].pop()
        summary.update(runs_scored=1, missing=[sealed_id], fidelity_failures=[], unresolved_fidelity=[])
        summary_path.write_text(json.dumps(summary))
        test_manifest["items"].pop()
        test_manifest["rescore_decisions_sha256"] = rescore.sha256(summary_path)
        test_manifest_path.write_text(json.dumps(test_manifest))
        self.alter_json(td / "state/0.completed.json", lambda x: x.update(rescore.receipt_binding(td, item)))
        with patch.object(rescore, "sha256", side_effect=guarded_sha), patch.object(Path, "read_text", guarded_read):
            self.assertEqual(rescore.selection_metadata(rd, td, root=root, required_ids=[item["id"]])["required_ids"],
                             [item["id"]])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            rescore.selection_metadata(rd, td, root=root)

    def test_plan_refuses_an_existing_output(self):
        with self.assertRaises(FileExistsError):
            rescore.plan(Path(self.temporary.name), root=ROOT)


if __name__ == "__main__":
    unittest.main()
