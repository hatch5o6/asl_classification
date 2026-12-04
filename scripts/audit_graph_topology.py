"""Describe graph/subset connectivity without building or training a recognizer.

The two subset policies are diagnostics, not a choice of production topology.
Induced keeps only existing edges. Through-removed connects endpoints when a
path's internal vertices were removed, as in the project's legacy ST-GCN.
Self links are excluded from neighbor-degree and isolation counts. Native
ST-GCN++ adds self links, and learned adaptive adjacency may add connections.

This command never fetches source/weights, installs packages or loads results.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib import metadata, util
from itertools import combinations
import json
from pathlib import Path


REGIONS = (("face", 0, 468), ("body", 468, 501),
           ("left_hand", 501, 522), ("right_hand", 522, 543))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def indices(values, nodes):
    if (not isinstance(values, list) or not values
            or any(type(value) is not int or not 0 <= value < nodes for value in values)
            or len(values) != len(set(values))):
        raise ValueError("Subset must contain unique, in-range integer landmark IDs")
    return values


def validate_edges(rows, nodes):
    if type(nodes) is not int or nodes < 1 or not isinstance(rows, list):
        raise ValueError("Expected a positive node count and an edge list")
    for edge in rows:
        if (not isinstance(edge, list) or len(edge) != 2
                or any(type(node) is not int or not 0 <= node < nodes for node in edge)):
            raise ValueError("Edges must be pairs of in-range integer landmark IDs")
    canonical = {(min(a, b), max(a, b)) for a, b in rows if a != b}
    return canonical, {"raw_rows": len(rows), "unique_undirected_nonself_edges": len(canonical),
                       "self_link_rows": sum(a == b for a, b in rows),
                       "repeated_directed_rows": len(rows) - len({tuple(edge) for edge in rows}),
                       "rows_low_to_high": sum(a < b for a, b in rows),
                       "rows_high_to_low": sum(a > b for a, b in rows),
                       "direction_semantics": "Input order inspected only; integer order does not establish anatomical inward/outward"}


def adjacency(nodes, edges):
    result = {node: set() for node in nodes}
    for a, b in edges:
        if a != b and a in result and b in result:
            result[a].add(b)
            result[b].add(a)
    return result


def components(neighbors):
    unseen, result = set(neighbors), []
    while unseen:
        reached, frontier = set(), [min(unseen)]
        while frontier:
            node = frontier.pop()
            if node in reached:
                continue
            reached.add(node)
            frontier.extend(neighbors[node] - reached)
        unseen -= reached
        result.append(sorted(reached))
    return sorted(result, key=lambda group: (-len(group), group))


def induced_edges(edges, selected):
    selected = set(selected)
    return {(a, b) for a, b in edges if a in selected and b in selected}


def through_removed_edges(nodes, edges, selected):
    """Independent boundary-clique algorithm, not the legacy per-source BFS."""
    selected = set(selected)
    neighbors = adjacency(range(nodes), edges)
    removed = set(range(nodes)) - selected
    result = induced_edges(edges, selected)
    for group in components(adjacency(removed, edges)):
        boundary = set().union(*(neighbors[node] & selected for node in group))
        result.update(combinations(sorted(boundary), 2))
    return result


def composition(selected):
    return {name: sum(start <= node < end for node in selected) for name, start, end in REGIONS}


def describe(selected, edges):
    neighbors = adjacency(selected, edges)
    groups = components(neighbors)
    degrees = Counter(len(adjacent) for adjacent in neighbors.values())
    count = len(selected)
    result = {"nodes": count, "undirected_nonself_edges": len(edges),
              "connected_components": groups, "component_sizes": [len(group) for group in groups],
              "isolated_global_indices": sorted(node for node, adjacent in neighbors.items() if not adjacent),
              "neighbor_degree_histogram": {str(key): value for key, value in sorted(degrees.items())},
              "undirected_density": 2 * len(edges) / (count * (count - 1)) if count > 1 else 0}
    return result


def runtime_inventory():
    names = ("torch", "torchvision", "lightning", "mmcv-lite", "mmcv", "mmengine", "mmaction2", "mmpose", "mmdet")
    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {"distribution_versions": versions, "mmaction_importable_top_level": util.find_spec("mmaction") is not None,
            "native_backbone_import_tested": False, "cuda_tested": False,
            "scope": "Package metadata and top-level module discovery only; not a working production-runtime assertion"}


def audit(edge_file, subset_files, nodes=543):
    edge_file = Path(edge_file)
    rows = json.loads(edge_file.read_text())
    edges, raw = validate_edges(rows, nodes)
    labels = [label for label, _ in subset_files]
    if any(not label.strip() or label == "full" for label in labels) or len(labels) != len(set(labels)):
        raise ValueError("Subset labels must be distinct, nonempty and not 'full'")
    result = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
              "audit_source_sha256": sha256(__file__), "edge_file": str(edge_file.resolve()),
              "edge_file_sha256": sha256(edge_file), "raw_edge_inventory": raw,
              "full": describe(list(range(nodes)), edges), "subsets": {},
              "runtime": runtime_inventory(), "training_approved": False,
              "interpretation": "Initial anatomical connectivity only. Self links remain available; adaptive adjacency can learn cross-component edges. No accuracy effect is identified."}
    if nodes == 543:
        def region(node):
            return next(name for name, start, end in REGIONS if start <= node < end)
        groups = Counter("--".join(sorted((region(a), region(b)))) for a, b in edges)
        result["edges_by_region_pair"] = dict(sorted(groups.items()))
    for label, path in subset_files:
        path = Path(path)
        values = json.loads(path.read_text())
        selected = indices(values.get("indices") if isinstance(values, dict) else values, nodes)
        induced = induced_edges(edges, selected)
        contracted = through_removed_edges(nodes, edges, selected)
        added = sorted(contracted - induced)
        entry = {"indices_file": str(path.resolve()), "indices_sha256": sha256(path),
                 "input_axis_order": selected, "induced": describe(selected, induced),
                 "through_removed": describe(selected, contracted),
                 "extra_edges_through_removed": len(added), "extra_edge_examples": added[:20]}
        if nodes == 543:
            entry["composition"] = composition(selected)
        result["subsets"][label] = entry
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edges", type=Path, required=True)
    parser.add_argument("--nodes", type=int, default=543)
    parser.add_argument("--subset", nargs=2, action="append", default=[], metavar=("LABEL", "INDICES_JSON"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output must be new")
    report = audit(args.edges, args.subset, args.nodes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"report": str(args.out), "full_components": report["full"]["component_sizes"],
                      "subsets": {label: {"induced_components": value["induced"]["component_sizes"],
                                          "isolated_nodes": len(value["induced"]["isolated_global_indices"]),
                                          "extra_edges_through_removed": value["extra_edges_through_removed"]}
                                  for label, value in report["subsets"].items()}}))


if __name__ == "__main__":
    main()
