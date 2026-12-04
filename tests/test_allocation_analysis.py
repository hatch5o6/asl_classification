"""Synthetic and independent-oracle checks for the locked allocation analysis."""

from copy import deepcopy
import csv
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scipy import stats
import yaml


ROOT = Path(__file__).resolve().parents[1]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


analysis = load("allocation_result_analysis", "scripts/analyze_allocation_batch.py")
preparation = load("allocation_analysis_fixture_preparer", "scripts/prepare_allocation_batch.py")


class StatisticalOracles(unittest.TestCase):
    def test_pairing_and_interval_match_scipy_not_insertion_order(self):
        first = {4000 + i: 60 + (i * 7 % 13) for i in range(15)}
        second = {4000 + i: 56 + (i * 3 % 7) for i in reversed(range(15))}
        actual = analysis.paired(first, second, 15)
        expected = stats.ttest_rel([first[s] for s in sorted(first)], [second[s] for s in sorted(first)])
        self.assertAlmostEqual(actual["t_statistic"], expected.statistic, places=12)
        self.assertAlmostEqual(actual["p_unadjusted"], expected.pvalue, places=12)
        interval = expected.confidence_interval()
        self.assertAlmostEqual(actual["marginal_ci95_pp"][0], interval.low, places=12)
        self.assertAlmostEqual(actual["marginal_ci95_pp"][1], interval.high, places=12)
        self.assertEqual(actual["df"], 14)

    def test_shared_seed_offset_does_not_create_extra_replicates(self):
        a = {4000 + i: i + .1 * i * i for i in range(15)}
        b = {4000 + i: i for i in range(15)}
        offset = {s: 20 * (s % 3) for s in a}
        before = analysis.paired(a, b, 15)
        after = analysis.paired({s: a[s] + offset[s] for s in a}, {s: b[s] + offset[s] for s in b}, 15)
        self.assertAlmostEqual(before["sample_sd_pp"], after["sample_sd_pp"])
        self.assertEqual(after["n_paired_blocks"], 15)
        with self.assertRaises(ValueError):
            analysis.paired(a, {s: b[s] for s in list(b)[:-1]}, 15)

    def test_holm_matches_hand_computed_tied_stepdown_values(self):
        self.assertEqual(analysis.holm([.01, .04, .03, .002]), [.03, .06, .06, .008])
        self.assertEqual(analysis.holm([1., 1., 1.]), [1., 1., 1.])
        with self.assertRaises(ValueError):
            analysis.holm([float("nan")])

    def test_zero_variance_conventions_are_explicit_and_json_finite(self):
        zero = analysis.paired({i: 2 for i in range(3)}, {i: 2 for i in range(3)}, 3)
        constant = analysis.paired({i: 3 for i in range(3)}, {i: 2 for i in range(3)}, 3)
        self.assertEqual((zero["p_unadjusted"], zero["marginal_ci95_pp"]), (1., [0., 0.]))
        self.assertIsNone(constant["t_statistic"])
        self.assertTrue(constant["zero_sample_variance"])
        json.dumps([zero, constant], allow_nan=False)

    def test_scheduler_prefers_live_state_and_does_not_require_live_completed_arrays(self):
        replies = [subprocess.CompletedProcess([], 0, "100_0|COMPLETED|0:0\n100_1|RUNNING|0:0\n", ""),
                   subprocess.CompletedProcess([], 0, "100_1|RUNNING\n999_0|RUNNING\n", "")]
        with patch.object(analysis.subprocess, "run", side_effect=replies) as run:
            actual = analysis.scheduler_snapshot({"autsl": "100"})
        self.assertEqual(actual["100_0"], {"state": "COMPLETED", "exit_code": "0:0"})
        self.assertIsNone(actual["100_1"]["exit_code"])
        self.assertNotIn("999_0", actual)
        self.assertNotIn("-j", run.call_args_list[1].args[0])
        with patch.object(analysis.subprocess, "run", side_effect=subprocess.TimeoutExpired("sacct", 45)):
            with self.assertRaises(subprocess.TimeoutExpired):
                analysis.scheduler_snapshot({"autsl": "100"})


class AllocationArtifactTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="asl_allocation_analysis_")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name) / "project"
        (self.root / "src").mkdir(parents=True)
        (self.root / "src/train.py").write_text("# Synthetic runtime; never executed.\n")
        for corpus, source in preparation.SOURCES.items():
            data = self.root / "data" / corpus
            data.mkdir(parents=True)
            for name in ("train", "val", "test"):
                with (data / f"{name}.csv").open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["rgb_path", "depth_path", "skel_path", "label"])
                    writer.writerows(["", "", f"{corpus}/{name}_{i}.npy", i % 2] for i in range(20))
            with (data / "classes.csv").open("w", newline="") as stream:
                csv.writer(stream).writerows([["ClassId", "TR", "EN"], [0, "a", "a"], [1, "b", "b"]])
            (data / "top10.json").write_text(json.dumps(list(range(501, 506)) + list(range(522, 527))))
            base = {"seed": 4000, "save": str(self.root / "history" / corpus / "4000"),
                    "num_pose_points": 10, "num_coords": 2, "num_frames": 16,
                    "joint_pruning": False, "normalization_scope": "global", "test_checkpoint": None,
                    "joint_indices_file": f"data/{corpus}/top10.json",
                    **{f"{name}_csv": f"data/{corpus}/{name}.csv" for name in ("train", "val", "test")},
                    "class_id_csv": f"data/{corpus}/classes.csv"}
            for seed in (4000, 4001, 4002):
                path = self.root / source.replace("seed4000", f"seed{seed}")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(yaml.safe_dump(dict(base, seed=seed, save=str(self.root / "history" / corpus / str(seed)))))
        hands = self.root / preparation.HAND_CHOICE
        hands.parent.mkdir(parents=True)
        hands.write_text(json.dumps({"hand_choice": {c: {"hand": "right"} for c in preparation.SOURCES}}))
        self.batch = self.root / "analysis/batch"
        self.manifest = preparation.prepare(self.batch, self.root / "output", 15, root=self.root)
        self.plan = self.root / "plan.md"
        self.plan.write_text("Synthetic analysis-plan fixture, not study data.\n")
        self.manifest_sha, self.plan_sha = analysis.sha256(self.batch / "manifest.json"), analysis.sha256(self.plan)
        self.arrays = {"autsl": "100", "asl_citizen": "200", "gsl": "300"}
        (self.batch / "submission.tsv").write_text("".join(f"{c}\t{j}\tfixture\tfixture\t01:00:00\n" for c, j in self.arrays.items()))
        self.design = self.verify()
        self.snapshot = {run["task_id"]: {"state": "COMPLETED", "exit_code": "0:0"} for run in self.design["runs"]}

    def verify(self):
        return analysis.verify_design(self.batch, self.root, self.plan,
                                      manifest_sha=self.manifest_sha, plan_sha=self.plan_sha)

    def correct(self, run):
        i = run["seed"] - 4000
        return {"learned": 8 + i % 5, "bilateral": 10 + i * 2 % 4,
                "onehand": 5 + i % 6, "learned_subset": 11 + i}[run["allocation"]]

    def output(self, config, correct):
        save = Path(config["save"])
        for name in ("checkpoints", "predictions"):
            (save / name).mkdir(parents=True, exist_ok=True)
        checkpoint = "epoch=1-step=20-val_loss=1.0-val_acc=0.800000.ckpt"
        (save / "checkpoints" / checkpoint).write_bytes(b"synthetic checkpoint, never deserialized")
        with (self.root / config["test_csv"]).open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        prediction = save / "predictions" / (checkpoint + ".predictions.csv")
        with prediction.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["test_video", "label", "prediction"])
            for i, row in enumerate(rows):
                label = int(row["label"])
                video = "::::".join(row[k] for k in ("rgb_path", "depth_path", "skel_path"))
                writer.writerow([video, label, label if i < correct else 1 - label])
        metrics = save / "predictions" / (checkpoint + ".metrics.json")
        metrics.write_text(json.dumps({"accuracy": correct / 20, "my_accuracy": correct / 20}))
        return prediction, metrics

    def outputs(self, secondary=True, historical=True):
        for run in self.design["runs"]:
            if run["allocation"] == "learned_subset" and not secondary:
                continue
            self.output(run["settings"], self.correct(run))
            if run["allocation"] == "learned_subset" and historical:
                path = self.root / run["source"].replace("seed4000", f"seed{run['seed']}")
                self.output(yaml.safe_load(path.read_text()), self.correct(run))

    def test_status_only_never_opens_prediction_artifacts_even_if_all_jobs_complete(self):
        with patch.object(analysis.Predictions, "read", side_effect=AssertionError("no outcome inspection")):
            result = analysis.collect(self.design, self.snapshot)
        self.assertEqual(result["completed_successfully"], 144)
        self.assertFalse(result["results_inspected"])
        self.assertNotIn("statistics", result)

    def test_incomplete_primary_does_not_silently_reduce_the_family(self):
        self.snapshot[self.design["runs"][0]["task_id"]] = {"state": "RUNNING", "exit_code": None}
        with patch.object(analysis.Predictions, "read", side_effect=AssertionError("no peeking")):
            result = analysis.collect(self.design, self.snapshot, results=True)
        self.assertFalse(result["primary_ready"])
        self.assertFalse(result["results_inspected"])
        self.assertNotIn("statistics", result)

    def test_complete_end_to_end_report_uses_nine_paired_comparisons_and_n3_secondary(self):
        self.outputs()
        result = analysis.collect(self.design, self.snapshot, results=True)
        self.assertEqual(result["status"], "complete")
        primary = result["statistics"]["primary"]
        self.assertEqual(len(primary), 9)
        self.assertTrue(all(r["n_paired_blocks"] == 15 and r["df"] == 14 for r in primary))
        self.assertTrue(all(r["n_paired_blocks"] == 3 and r["df"] == 2
                            for r in result["statistics"]["secondary_learned_identities"].values()))
        self.assertTrue(all(r["prediction_disagreements"] == 0 for r in result["reproduction"]))
        self.assertTrue(all(len(r["checkpoint_sha256"]) == 64 for r in result["runs"]))
        json.dumps(result, allow_nan=False)

    def test_missing_secondary_or_historical_data_does_not_block_primary_results(self):
        self.outputs(secondary=False)
        for run in self.design["runs"]:
            if run["allocation"] == "learned_subset":
                self.snapshot[run["task_id"]] = {"state": "FAILED", "exit_code": "1:0"}
        result = analysis.collect(self.design, self.snapshot, results=True)
        self.assertEqual(result["status"], "complete_primary_secondary_incomplete")
        self.assertEqual(len(result["statistics"]["primary"]), 9)
        self.assertTrue(all(x["status"] == "incomplete"
                            for x in result["statistics"]["secondary_learned_identities"].values()))
        for run in self.design["runs"]:
            if run["allocation"] == "learned_subset":
                self.output(run["settings"], self.correct(run))
                self.snapshot[run["task_id"]] = {"state": "COMPLETED", "exit_code": "0:0"}
        result = analysis.collect(self.design, self.snapshot, results=True)
        self.assertEqual(len(result["statistics"]["primary"]), 9)
        self.assertTrue(all(r["status"] == "unavailable_or_not_comparable" for r in result["reproduction"]))

    def test_prediction_membership_label_and_accuracy_mismatches_are_rejected(self):
        run = self.design["runs"][0]
        prediction, metrics = self.output(run["settings"], self.correct(run))
        metrics.write_text(json.dumps({"accuracy": 1., "my_accuracy": 1.}))
        with self.assertRaisesRegex(ValueError, "Saved accuracy"):
            analysis.Predictions(self.root).read(run["settings"])
        self.output(run["settings"], self.correct(run))
        with prediction.open("a") as stream:
            stream.write("unexpected,0,0\n")
        with self.assertRaisesRegex(ValueError, "Invalid, duplicated"):
            analysis.Predictions(self.root).read(run["settings"])

    def test_duplicate_missing_and_mislabeled_examples_are_rejected(self):
        run = self.design["runs"][0]
        for kind in ("duplicate", "missing", "wrong_label"):
            prediction, _ = self.output(run["settings"], self.correct(run))
            with prediction.open(newline="") as stream:
                rows = list(csv.reader(stream))
            if kind == "duplicate":
                rows[-1] = rows[1]
            elif kind == "missing":
                rows.pop()
            else:
                rows[1][1] = str(1 - int(rows[1][1]))
            with prediction.open("w", newline="") as stream:
                csv.writer(stream).writerows(rows)
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                analysis.Predictions(self.root).read(run["settings"])

    def test_repeated_draw_identities_are_reported_not_rerolled_or_counted_as_unique(self):
        rows = [dict(r, accuracy_percent=5 * self.correct(r)) for r in self.design["runs"]]
        subset = next(r["indices"] for r in rows if r["corpus"] == "autsl" and r["allocation"] == "learned")
        for row in rows:
            if row["corpus"] == "autsl" and row["allocation"] == "learned":
                row["indices"] = subset
        result = analysis.analyze_accuracies(rows)
        summary = result["allocation_summaries"]["autsl"]["learned"]
        self.assertEqual((summary["n_runs"], summary["n_distinct_subsets"]), (15, 1))
        self.assertEqual(result["primary"][0]["n_paired_blocks"], 15)

    def test_unknown_or_nonzero_exit_task_does_not_unlock_primary(self):
        first = self.design["runs"][0]["task_id"]
        for state in ({"state": "COMPLETED", "exit_code": "1:0"},
                      {"state": "COMPLETED", "exit_code": None},
                      {"state": "UNOBSERVED", "exit_code": None}):
            changed = dict(self.snapshot, **{first: state})
            with patch.object(analysis.Predictions, "read", side_effect=AssertionError("no peeking")):
                result = analysis.collect(self.design, changed, results=True)
            self.assertFalse(result["results_inspected"])

    def test_suboptimal_or_ambiguous_checkpoint_artifacts_are_rejected(self):
        run = self.design["runs"][0]
        prediction, metrics = self.output(run["settings"], self.correct(run))
        higher = Path(run["save"]) / "checkpoints/epoch=2-val_acc=0.900000.ckpt"
        higher.write_bytes(b"synthetic better-validation checkpoint")
        with self.assertRaisesRegex(ValueError, "maximum-validation"):
            analysis.Predictions(self.root).read(run["settings"])
        higher.unlink()
        (metrics.parent / "other.metrics.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            analysis.Predictions(self.root).read(run["settings"])

    def test_old_artifact_dates_are_not_accepted_as_current_revision_outputs(self):
        run = self.design["runs"][0]
        prediction, _ = self.output(run["settings"], self.correct(run))
        os.utime(prediction, (0, 0))
        with self.assertRaisesRegex(ValueError, "predates the frozen batch"):
            analysis.Predictions(self.root).read(run["settings"], not_before=10)

    def test_hash_or_plan_changes_cannot_be_silently_accepted(self):
        self.plan.write_text("changed")
        with self.assertRaisesRegex(ValueError, "plan changed"):
            self.verify()
        self.plan.write_text("Synthetic analysis-plan fixture, not study data.\n")
        path = self.batch / "runtime/src/train.py"
        path.write_text("# changed\n")
        with self.assertRaisesRegex(ValueError, "runtime changed"):
            self.verify()

    def test_receipt_handles_escaped_delimiters_and_writer_refuses_overwrite(self):
        path = self.root / "escaped.tsv"
        path.write_text("".join(f"{c}\\t{j}\\tfixture\\tfixture\\t01:00:00\\n" for c, j in self.arrays.items()))
        self.assertEqual(analysis.read_receipt(path), self.arrays)
        out = self.root / "summary.json"
        analysis.write_new(out, {"preserve": True})
        with self.assertRaises(FileExistsError):
            analysis.write_new(out, {"preserve": False})
        self.assertEqual(json.loads(out.read_text()), {"preserve": True})


if __name__ == "__main__":
    unittest.main()
