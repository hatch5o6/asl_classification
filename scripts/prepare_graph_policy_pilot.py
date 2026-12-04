"""Prepare, never launch, the approved GSL connectivity-policy screen.

Compile anatomical graph variants before model construction. The unchanged
ST-GCN++ adapter induces each already-reduced graph in the explicit input order.
The construction policy is recorded in each graph and in the design receipt;
the adapter's checkpoint metadata binds the actual compiled graph by SHA-256.
K=48 is mechanically identical under both policies and is trained only once.
Bridge independence below concerns undirected compact edges only. Orientation
deliberately retains the pinned candidate's full-graph distances, which can
depend on project-proposed bridges. This provisional convention is shared by
the two policies, not validation of the full-skeleton topology.
"""

import argparse
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path

import yaml

import audit_graph_topology as topology


ROOT = Path(__file__).resolve().parents[1]
BASE_GRAPH = "data/mediapipe_edges.json"
CANDIDATE_GRAPH = "configs/acl2027/graphs/mediapipe_holistic_543_connected_v1.json"
BASE_SHA256 = "3e1179a1146d835d7cd284c52e0bff6ffaf20efb4d1df9d5b67e905dcbed15c9"
CANDIDATE_SHA256 = "d3e048a1b873029227080b38744f9b22fca7e6e41e93cdd7e1f523f30194b77f"
BRIDGES = {(1, 468), (475, 479), (476, 480), (468, 477), (468, 478)}
REFERENCE = "analysis/stgcnpp_reference_20261202_v2"
TEMPLATE = "configs/acl2027/stgcnpp_routeb_smoke/stgcnpp_gsl_full_smoke.yaml"
SEED = 4300


def anatomical_subsets():
    return {10: sorted([501 + j for j in (0, 4, 8, 12, 20)]
                       + [522 + j for j in (0, 4, 8, 12, 20)]),
            48: list(range(479, 485)) + list(range(501, 543))}


def distances(nodes, edges, center):
    adjacent = topology.adjacency(nodes, edges)
    depth, queue = {center: 0}, deque([center])
    while queue:
        node = queue.popleft()
        for other in sorted(adjacent[node]):
            if other not in depth:
                depth[other] = depth[node] + 1
                queue.append(other)
    if len(depth) != len(nodes):
        raise ValueError("Candidate full graph must be connected")
    return depth


def orient(edges, depth):
    """Use full-graph root distance for both policies; tie by global ID."""
    return sorted([a, b] if (depth[a], a) > (depth[b], b) else [b, a] for a, b in edges)


def orientation_provenance():
    return {"rule": "Full-graph distance toward pose nose; equal depths by global ID",
            "root_global_index": 468, "source_graph": CANDIDATE_GRAPH,
            "source_graph_sha256": CANDIDATE_SHA256,
            "uses_project_proposed_bridges": True,
            "bridge_independence_scope": "Undirected compact edge sets only, not edge orientation",
            "interpretation": "Provisional shared development convention, not acceptance of full topology"}


def audit_candidate(root=ROOT):
    root = Path(root)
    base_path, candidate_path = root / BASE_GRAPH, root / CANDIDATE_GRAPH
    if topology.sha256(base_path) != BASE_SHA256 or topology.sha256(candidate_path) != CANDIDATE_SHA256:
        raise ValueError("Candidate/base graph changed; review the new version before preparing a pilot")
    base, _ = topology.validate_edges(json.loads(base_path.read_text()), 543)
    candidate = json.loads(candidate_path.read_text())
    if (candidate.get("schema_version") != 1
            or candidate.get("landmark_space") != "mediapipe_holistic_543"
            or candidate.get("node_indices") != list(range(543))):
        raise ValueError("Candidate landmark identities are not the reviewed 543-space order")
    edges, inventory = topology.validate_edges(candidate["inward"], 543)
    if len(base) != 1405 or edges - base != BRIDGES or base - edges:
        raise ValueError("Unexpected added/removed anatomical connections")
    if inventory["raw_rows"] != len(edges) or inventory["self_link_rows"]:
        raise ValueError("Candidate has duplicate, bidirectional or self-linked inward rows")
    depth = distances(list(range(543)), edges, 468)
    if sorted(candidate["inward"]) != orient(edges, depth):
        raise ValueError("Candidate direction differs from its stated root-distance convention")
    variants = {}
    for k, selected in anatomical_subsets().items():
        variants[k] = {"induced": topology.induced_edges(edges, selected),
                       "through_removed": topology.through_removed_edges(543, edges, selected)}
        # Only UNDIRECTED compact edges are bridge-independent. Full-graph
        # root distances, and consequently directions, can still depend on them.
        if (variants[k]["induced"] != topology.induced_edges(base, selected)
                or variants[k]["through_removed"] != topology.through_removed_edges(543, base, selected)):
            raise ValueError("Undirected compact edges unexpectedly depend on the proposed bridges")
    return edges, depth, variants


def prepare(design, root=ROOT, batch_name="graph_policy_20261203"):
    root, design = Path(root).resolve(), Path(design).resolve()
    if not design.is_relative_to(root) or design.exists():
        raise ValueError("Design directory must be a new path inside the project")
    _, depth, variants = audit_candidate(root)
    if variants[48]["induced"] != variants[48]["through_removed"]:
        raise ValueError("K=48 no longer shares a graph; review run count before launch")
    if len(variants[10]["induced"]) != 0 or len(variants[10]["through_removed"]) != 15:
        raise ValueError("K=10 connectivity differs from the inspected design")
    template = yaml.safe_load((root / TEMPLATE).read_text())
    if (template.get("skeleton_encoder") != "stgcnpp" or template.get("joint_pruning") is not False
            or template.get("num_frames") != 16 or template.get("stgcnpp_adaptive") != "init"
            or template.get("normalization_scope") != "global"):
        raise ValueError("Unexpected tested baseline template")
    planned = []
    for name, k, policy in (("k10_induced", 10, "induced"),
                            ("k10_reconnect", 10, "through_removed"),
                            ("k48_shared", 48, "induced")):
        selected = anatomical_subsets()[k]
        graph_path = design / "graphs" / f"{name}.json"
        source_path = design / "sources" / f"{name}.yaml"
        graph = {"schema_version": 1, "landmark_space": "mediapipe_holistic_543",
                 "node_indices": selected, "inward": orient(variants[k][policy], depth),
                 "construction_policy": "induced_equals_through_removed" if k == 48 else policy,
                 "source_graph_sha256": CANDIDATE_SHA256,
                 "orientation": orientation_provenance(),
                 "provenance": "GSL validation-only fixed anatomical subset. "
                 "Edges are compiled before the unchanged adapter induces this compact graph. "
                 "Through-removed paths have no retained internal vertices. "
                 "Direction uses full-graph distance toward pose nose 468, ties by higher global ID. "
                 "Removing the five project-proposed bridges leaves UNDIRECTED compact edges unchanged. "
                 "Directions can depend on those bridges through the pinned full-graph distances. "
                 "This is a provisional shared orientation convention, not acceptance of full topology. "
                 "The candidate's COCO-style ear-shoulder attribution is not an exact native-COCO edge claim."}
        config = dict(template, seed=SEED, max_steps=10000, val_interval=1.0,
                      stgcnpp_reference_dir=REFERENCE,
                      stgcnpp_graph_file=str(graph_path.relative_to(root)))
        config.pop("test_csv", None)
        config.pop("test_checkpoint", None)
        for key in list(config):
            if key.startswith("gru_"):
                config.pop(key)
        run = {"name": name, "corpus": "gsl", "source": str(source_path.relative_to(root)),
               "overrides": {}, "subset": selected, "subset_source": None, "mode": "train"}
        planned.append((graph_path, graph, source_path, config, run))
    reference_files = ("LICENSE", "mmaction/models/backbones/stgcn.py",
                       "mmaction/models/utils/gcn_utils.py", "mmaction/models/utils/graph.py")
    extras = [BASE_GRAPH, CANDIDATE_GRAPH, TEMPLATE, "scripts/audit_graph_topology.py",
              "scripts/prepare_graph_policy_pilot.py", "sbatch/run_frozen_batch.sh"]
    extras += [f"{REFERENCE}/{relative}" for relative in reference_files]
    extras += [str(path.relative_to(root)) for path, _, _, _, _ in planned]
    for path in extras:
        if path not in {str(item[0].relative_to(root)) for item in planned} and not (root / path).is_file():
            raise FileNotFoundError(root / path)
    summary = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
               "purpose": "Development topology screen, not final recognition evidence",
               "seed": SEED, "max_steps": 10000, "frames": 16, "test_evaluation": False,
               "logical_conditions": 4, "distinct_training_runs": 3,
               "maximum_gpu_hours": 6, "maximum_hours_per_run": 2,
               "source_graph_sha256": CANDIDATE_SHA256, "base_graph_sha256": BASE_SHA256,
               "orientation": orientation_provenance(),
               "candidate_bridge_review": "Project-proposed connectors, not exact published COCO wiring; "
               "removing all five bridges leaves each compact policy's undirected edges unchanged. "
               "Directions use the pinned full candidate and can depend on its bridges. "
               "No endorsement of this full graph for the later 543-node study is implied.",
               "condition_mapping": {"10": {"induced": "k10_induced", "through_removed": "k10_reconnect"},
                                     "48": {"induced": "k48_shared", "through_removed": "k48_shared"}},
               "selection_rule": "Compare validation curves at the fixed budget; no automatic winner. "
               "If learning is inadequate or evidence inconclusive, revisit the recipe before selecting a policy.",
               "conditions": {run["name"]: {"K": len(run["subset"]),
                                "construction_policy": graph["construction_policy"],
                                **topology.describe(run["subset"], {tuple(sorted(e)) for e in graph["inward"]})}
                              for _, graph, _, _, run in planned}}
    spec = {"batch_name": batch_name, "purpose": "Approved GSL validation-only graph-policy screen, "
            "10000 steps, 16 frames, seed 4300. Three unique runs cover four logical conditions; "
            "K=48 has the same graph under both policies. No benchmark TEST step. Max six A100-hours.",
            "extra_inputs": extras + [str((design / "design.json").relative_to(root))],
            "runs": [run for _, _, _, _, run in planned]}
    design.mkdir(parents=True, exist_ok=False)
    for graph_path, graph, source_path, config, _ in planned:
        graph_path.parent.mkdir(parents=True, exist_ok=True)
        source_path.parent.mkdir(parents=True, exist_ok=True)
        with graph_path.open("x") as stream:
            json.dump(graph, stream, indent=2)
            stream.write("\n")
        with source_path.open("x") as stream:
            yaml.safe_dump(config, stream, sort_keys=False)
    for filename, value in (("design.json", summary), ("spec.json", spec)):
        with (design / filename).open("x") as stream:
            json.dump(value, stream, indent=2)
            stream.write("\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--batch-name", default="graph_policy_20261203")
    args = parser.parse_args()
    report = prepare(args.design, batch_name=args.batch_name)
    print(json.dumps({key: report[key] for key in ("logical_conditions", "distinct_training_runs", "maximum_gpu_hours")}))


if __name__ == "__main__":
    main()
