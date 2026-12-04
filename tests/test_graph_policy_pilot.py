"""Audit compiled graph policies and validation-only launch inputs without training."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import random
import shutil
import sys
import tempfile
import unittest

import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import prepare_graph_policy_pilot as pilot
import prepare_frozen_batch as frozen
from models.stgcnpp_encoder import load_graph_spec, STGCNPPSkeletonEncoder


def path_oracle(nodes, edges, selected):
    """Independent per-source search stopping whenever a retained node is met."""
    selected, result = set(selected), set()
    for start in selected:
        seen, frontier = {start}, [start]
        while frontier:
            node = frontier.pop()
            adjacent = {b if a == node else a for a, b in edges if a == node or b == node}
            for other in adjacent - seen:
                seen.add(other)
                if other in selected:
                    result.add(tuple(sorted((start, other))))
                else:
                    frontier.append(other)
    return result


class GraphPolicyMathTests(unittest.TestCase):
    def test_boundary_clique_matches_independent_path_search(self):
        generator = random.Random(8152)
        for _ in range(120):
            edges = {(a, b) for a in range(7) for b in range(a + 1, 7) if generator.random() < .3}
            selected = generator.sample(range(7), generator.randint(1, 7))
            self.assertEqual(pilot.topology.through_removed_edges(7, edges, selected),
                             path_oracle(7, edges, selected))

    def test_paths_do_not_traverse_retained_intermediate_nodes(self):
        edges = {(0, 1), (1, 2), (2, 3), (3, 4)}
        self.assertEqual(pilot.topology.through_removed_edges(5, edges, [4, 0, 2]), {(0, 2), (2, 4)})
        self.assertEqual(pilot.topology.induced_edges(edges, [4, 0, 2]), set())

    def test_removed_branch_center_creates_expected_boundary_clique(self):
        edges = {(0, 1), (0, 2), (0, 3)}
        self.assertEqual(pilot.topology.through_removed_edges(4, edges, [1, 2, 3]),
                         {(1, 2), (1, 3), (2, 3)})

    def test_pinned_full_candidate_and_undirected_bridge_insensitivity(self):
        edges, depth, variants = pilot.audit_candidate()
        self.assertEqual(len(edges), 1410)
        self.assertEqual(depth[468], 0)
        self.assertEqual(len(variants[10]["induced"]), 0)
        self.assertEqual(len(variants[10]["through_removed"]), 15)
        self.assertEqual(variants[48]["induced"], variants[48]["through_removed"])
        self.assertEqual(len(variants[48]["induced"]), 53)
        for k, selected in pilot.anatomical_subsets().items():
            self.assertEqual(variants[k]["through_removed"], path_oracle(543, edges, selected))
        self.assertEqual(pilot.topology.describe(pilot.anatomical_subsets()[10],
                         variants[10]["induced"])["component_sizes"], [1] * 10)
        self.assertEqual(pilot.topology.describe(pilot.anatomical_subsets()[10],
                         variants[10]["through_removed"])["component_sizes"], [10])

    def test_orientation_can_depend_on_bridges_even_when_undirected_edges_do_not(self):
        edges, depth, variants = pilot.audit_candidate()
        reduced = edges - {(475, 479)}
        reduced_depth = pilot.distances(list(range(543)), reduced, 468)
        for k, pair in ((10, (522, 501)), (48, (480, 479))):
            selected = pilot.anatomical_subsets()[k]
            original_edges = variants[k]["through_removed"]
            reduced_edges = pilot.topology.through_removed_edges(543, reduced, selected)
            self.assertEqual(original_edges, reduced_edges)
            before = {frozenset(e): tuple(e) for e in pilot.orient(original_edges, depth)}
            after = {frozenset(e): tuple(e) for e in pilot.orient(reduced_edges, reduced_depth)}
            self.assertEqual(before[frozenset(pair)], after[frozenset(pair)][::-1])

    def test_direction_is_based_on_full_graph_depth_not_subset_order(self):
        depth = {9: 0, 2: 1, 5: 1, 4: 2}
        self.assertEqual(pilot.orient({(2, 9), (2, 5), (4, 5)}, depth), [[2, 9], [4, 5], [5, 2]])


LOCAL_INPUTS = [ROOT / pilot.TEMPLATE] + [ROOT / f"{pilot.REFERENCE}/{relative}" for relative in (
    "LICENSE", "mmaction/models/backbones/stgcn.py", "mmaction/models/utils/gcn_utils.py",
    "mmaction/models/utils/graph.py")]


@unittest.skipUnless(all(path.exists() for path in LOCAL_INPUTS),
                     "Needs the local smoke config and audited native source, which are not kept in the repository")
class GraphPolicyPreparationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="asl_graph_policy_")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "project"
        required = [pilot.BASE_GRAPH, pilot.CANDIDATE_GRAPH, pilot.TEMPLATE,
                    "scripts/audit_graph_topology.py", "scripts/prepare_graph_policy_pilot.py",
                    "sbatch/run_frozen_batch.sh"]
        required += [f"{pilot.REFERENCE}/{relative}" for relative in ("LICENSE",
                     "mmaction/models/backbones/stgcn.py", "mmaction/models/utils/gcn_utils.py",
                     "mmaction/models/utils/graph.py")]
        for relative in required:
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, target)
        for relative in ("src/train.py", "data/gsl/train.csv", "data/gsl/val.csv", "data/gsl/class_ids.csv"):
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("synthetic fixture\n")
        self.design = self.root / "analysis/design"
        self.batch = self.root / "analysis/batch"
        self.outputs = Path(temporary.name) / "outputs"

    def prepare(self):
        report = pilot.prepare(self.design, root=self.root, batch_name="graph_policy_unit")
        manifest = frozen.prepare(self.design / "spec.json", self.batch, self.outputs, root=self.root)
        return report, manifest

    def test_four_logical_conditions_use_three_runs_without_test_access(self):
        report, manifest = self.prepare()
        self.assertEqual(report["logical_conditions"], 4)
        self.assertEqual(report["distinct_training_runs"], 3)
        self.assertEqual(report["maximum_gpu_hours"], 6)
        self.assertEqual(len(manifest["runs"]), 3)
        mapping = report["condition_mapping"]["48"]
        self.assertEqual(mapping["induced"], mapping["through_removed"])
        for run in manifest["runs"]:
            config = yaml.safe_load((self.root / run["config"]).read_text())
            self.assertEqual(run["mode"], "train")
            self.assertNotIn("test_csv", config)
            self.assertNotIn("test_checkpoint", config)
            self.assertFalse(config["joint_pruning"])
            self.assertEqual(config["seed"], 4300)
            self.assertEqual(config["max_steps"], 10000)
            self.assertEqual(config["num_frames"], 16)
            self.assertEqual(config["val_interval"], 1.0)
            frozen.verify(self.batch, run["config"], root=self.root)
        self.assertFalse(self.outputs.exists())

    def test_pair_settings_differ_only_in_graph_path_and_output_identity(self):
        _, manifest = self.prepare()
        configs = [yaml.safe_load((self.root / run["config"]).read_text()) for run in manifest["runs"][:2]]
        changed = {key for key in set(configs[0]) | set(configs[1]) if configs[0].get(key) != configs[1].get(key)}
        self.assertEqual(changed, {"save", "joint_indices_file", "stgcnpp_graph_file"})
        self.assertEqual(manifest["runs"][0]["indices"], manifest["runs"][1]["indices"])

    def test_orientation_provenance_is_explicit_and_bound_by_graph_hash(self):
        report, manifest = self.prepare()
        self.assertEqual(report["orientation"], pilot.orientation_provenance())
        self.assertTrue(report["orientation"]["uses_project_proposed_bridges"])
        self.assertIn("Undirected", report["orientation"]["bridge_independence_scope"])
        _, depth, variants = pilot.audit_candidate(self.root)
        for run in manifest["runs"]:
            config = yaml.safe_load((self.root / run["config"]).read_text())
            graph_path = self.root / config["stgcnpp_graph_file"]
            graph = json.loads(graph_path.read_text())
            self.assertEqual(graph["orientation"], report["orientation"])
            self.assertEqual(manifest["input_sha256"][config["stgcnpp_graph_file"]], frozen.sha256(graph_path))
            policy = "through_removed" if run["name"] == "k10_reconnect" else "induced"
            self.assertEqual(graph["inward"], pilot.orient(variants[len(run["indices"])][policy], depth))
            self.assertIn("Directions can depend on those bridges", graph["provenance"])

    def test_compiled_policy_metadata_matches_actual_native_graph(self):
        _, manifest = self.prepare()
        for run in manifest["runs"]:
            config = yaml.safe_load((self.root / run["config"]).read_text())
            config["stgcnpp_graph_file"] = str(self.root / config["stgcnpp_graph_file"])
            config["joint_indices_file"] = str(self.root / config["joint_indices_file"])
            graph, metadata = load_graph_spec(config, config["num_pose_points"])
            expected = {"k10_induced": 0, "k10_reconnect": 15, "k48_shared": 53}[run["name"]]
            self.assertEqual(len(graph["layout"]["inward"]), expected)
            self.assertEqual(metadata["input_global_indices"], run["indices"])
            artifact = json.loads(Path(config["stgcnpp_graph_file"]).read_text())
            self.assertIn("construction_policy", artifact)
            self.assertEqual(metadata["graph_sha256"], pilot.topology.sha256(config["stgcnpp_graph_file"]))

    def test_production_backbones_differ_only_in_anatomical_adjacency_initialization(self):
        _, manifest = self.prepare()
        states = []
        for run in manifest["runs"][:2]:
            config = yaml.safe_load((self.root / run["config"]).read_text())
            for key in ("stgcnpp_reference_dir", "stgcnpp_graph_file", "joint_indices_file"):
                config[key] = str(self.root / config[key])
            with torch.random.fork_rng(devices=[]), redirect_stdout(io.StringIO()):
                torch.manual_seed(4300)
                model = STGCNPPSkeletonEncoder(10, 2, config["fusion_dim"], config).eval()
                result = model(torch.zeros(2, 16, 10, 2))
            self.assertEqual(result.shape, (2, config["fusion_dim"]))
            self.assertTrue(torch.isfinite(result).all())
            states.append(model.state_dict())
        changed = [name for name in states[0] if not torch.equal(states[0][name], states[1][name])]
        self.assertEqual(len(changed), 10)
        self.assertTrue(all(name.endswith(".A") for name in changed), changed)

    def test_hash_guard_rejects_graph_reference_or_design_changes(self):
        _, manifest = self.prepare()
        run = manifest["runs"][0]
        config = yaml.safe_load((self.root / run["config"]).read_text())
        for relative in (config["stgcnpp_graph_file"], f"{pilot.REFERENCE}/mmaction/models/utils/graph.py",
                         str((self.design / "design.json").relative_to(self.root))):
            target = self.root / relative
            original = target.read_bytes()
            target.write_bytes(original + b"\nchanged")
            with self.subTest(relative=relative), self.assertRaisesRegex(ValueError, "Input changed"):
                frozen.verify(self.batch, run["config"], root=self.root)
            target.write_bytes(original)

    def test_candidate_tampering_and_output_reuse_are_rejected(self):
        candidate = self.root / pilot.CANDIDATE_GRAPH
        original = candidate.read_text()
        candidate.write_text(original + "\n")
        with self.assertRaisesRegex(ValueError, "Candidate/base graph changed"):
            pilot.prepare(self.design, root=self.root)
        self.assertFalse(self.design.exists())
        candidate.write_text(original)
        self.prepare()
        with self.assertRaisesRegex(ValueError, "new path"):
            pilot.prepare(self.design, root=self.root)
        self.assertFalse(self.outputs.exists())


if __name__ == "__main__":
    unittest.main()
