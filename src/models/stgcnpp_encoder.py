"""Project feature adapter for the audited MMAction2 ST-GCN++ backbone.

MMAction2 is not installed or imported. Only the three audited upstream files
(backbone, graph-convolution operators, graph utility) are executed, from an
explicit capture directory (`stgcnpp_reference_dir`, made by
scripts/audit_stgcnpp_reference.py fetch), and only after each matches its
audited SHA-256. They run inside a short-lived isolated `mmaction` namespace
that is removed again, so nothing leaks into other code. The graph is an
explicit input artifact; this adapter does not invent MediaPipe connections.
This is not the upstream recognizer, preprocessing or training recipe.
"""

from contextlib import contextmanager
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import types

import torch
from torch import nn

from .skeleton_encoders import SkeletonEncoder


UPSTREAM_COMMIT = "a5a167dff2399e2d182a60332325f9c0d4663517"
SOURCE_HASHES = {
    "backbone": "ba41dadfe46e49438491d5591a00bc37b2574b6be2d2865b49436b1125ea1167",
    "operators": "7cad526f9cf1e96bbb00210263c985f189ad3d096880ad49f420f91cf4543e2a",
    "graph": "e85731bc50480570c1ffa2473a3221eec4ac040f03e1ed7bec8acda221333d93",
}


def verify_native_source(backbone_class):
    """Verify the actual classes bound by the backbone, not a package label."""
    module = sys.modules[backbone_class.__module__]
    classes = {"backbone": backbone_class, "operators": module.unit_gcn,
               "graph": module.Graph}
    actual = {}
    for name, cls in classes.items():
        source = inspect.getsourcefile(cls)
        if source is None:
            raise RuntimeError(f"Cannot verify ST-GCN++ {name} source")
        actual[name] = hashlib.sha256(Path(source).read_bytes()).hexdigest()
        if actual[name] != SOURCE_HASHES[name]:
            raise RuntimeError(f"ST-GCN++ {name} differs from audited commit {UPSTREAM_COMMIT}")
    # All temporal operators used by the backbone must come from the same file.
    for cls in (module.mstcn, module.unit_tcn):
        if hashlib.sha256(Path(inspect.getsourcefile(cls)).read_bytes()).hexdigest() != actual["operators"]:
            raise RuntimeError("ST-GCN++ temporal operators differ from the audited source")
    return actual


REFERENCE_FILES = {
    "backbone": "mmaction/models/backbones/stgcn.py",
    "operators": "mmaction/models/utils/gcn_utils.py",
    "graph": "mmaction/models/utils/graph.py",
}


def _mmaction_loaded():
    return [name for name in sys.modules if name == "mmaction" or name.startswith("mmaction.")]


@contextmanager
def pinned_backbone_class(reference_dir):
    """Yield (STGCN class, verified hashes) from the three audited files only.

    Each file must match its audited hash before it runs. A temporary `mmaction`
    namespace with a private registry exists only inside the block; build the
    backbone there. Its methods keep working afterwards through their globals.
    """
    if not reference_dir:
        raise ValueError("Set stgcnpp_reference_dir to the audited ST-GCN++ capture directory")
    directory = Path(reference_dir).resolve()
    for name, relative in REFERENCE_FILES.items():
        path = directory / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_HASHES[name]:
            raise RuntimeError(f"ST-GCN++ {name} file differs from audited commit {UPSTREAM_COMMIT}: {path}")
    if _mmaction_loaded():
        raise RuntimeError("An mmaction package is already loaded; refusing to mix it with the audited files")
    from mmengine.registry import Registry

    def load(name, relative):
        spec = importlib.util.spec_from_file_location(name, directory / relative)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    try:
        for name in ("mmaction", "mmaction.models", "mmaction.models.utils", "mmaction.models.backbones"):
            package = types.ModuleType(name)
            package.__path__ = [str(directory / name.replace(".", "/"))]
            sys.modules[name] = package
        registry = types.ModuleType("mmaction.registry")
        registry.MODELS = Registry("asl_stgcnpp_pinned")
        sys.modules[registry.__name__] = registry
        operators = load("mmaction.models.utils.gcn_utils", REFERENCE_FILES["operators"])
        graph = load("mmaction.models.utils.graph", REFERENCE_FILES["graph"])
        utilities = sys.modules["mmaction.models.utils"]
        utilities.Graph = graph.Graph
        for name in ("mstcn", "unit_gcn", "unit_tcn"):
            setattr(utilities, name, getattr(operators, name))
        backbone = load("mmaction.models.backbones.stgcn", REFERENCE_FILES["backbone"])
        yield backbone.STGCN, verify_native_source(backbone.STGCN)
    finally:
        for name in _mmaction_loaded():
            del sys.modules[name]


def _indices(value, name):
    if (not isinstance(value, list) or not value
            or any(type(i) is not int or not 0 <= i < 543 for i in value)
            or len(set(value)) != len(value)):
        raise ValueError(f"{name} must be unique MediaPipe 543-space integer indices")
    return value


def load_graph_spec(config, num_joints):
    """Induce the graph in the exact input-axis order, with no silent rewiring.

    JSON fields: schema_version=1, landmark_space='mediapipe_holistic_543',
    node_indices (global IDs), inward (directed pairs of global IDs), provenance
    (nonempty source/choice description). The required subset policy is induced.
    Native spatial mode adds self-links and reverses inward edges for outward.
    """
    if config.get("stgcnpp_subset_policy") != "induced":
        raise ValueError("Explicit stgcnpp_subset_policy='induced' is required; no implicit rewiring")
    path = config.get("stgcnpp_graph_file")
    if not path:
        raise ValueError("An explicit stgcnpp_graph_file is required")
    raw = Path(path).read_bytes()
    graph = json.loads(raw)
    if graph.get("schema_version") != 1 or graph.get("landmark_space") != "mediapipe_holistic_543":
        raise ValueError("Expected a versioned MediaPipe Holistic 543-space graph")
    if not isinstance(graph.get("provenance"), str) or not graph["provenance"].strip():
        raise ValueError("Graph source and construction choices need explicit provenance")
    nodes = _indices(graph.get("node_indices"), "Graph nodes")
    node_set = set(nodes)
    edges = graph.get("inward")
    if not isinstance(edges, list):
        raise ValueError("Graph inward edges must be a list")
    seen = set()
    for edge in edges:
        if (not isinstance(edge, list) or len(edge) != 2
                or any(type(i) is not int or i not in node_set for i in edge)
                or edge[0] == edge[1] or tuple(edge) in seen):
            raise ValueError("Invalid, repeated or self-linked inward edge")
        seen.add(tuple(edge))
    subset_path = config.get("joint_indices_file")
    if subset_path is None:
        if num_joints != 543:
            raise ValueError("Compact ST-GCN++ inputs need an explicit joint_indices_file")
        selected = list(range(543))
    else:
        selected = json.loads(Path(subset_path).read_bytes())
        if isinstance(selected, dict):
            selected = selected.get("indices")
        selected = _indices(selected, "Input nodes")
    if len(selected) != num_joints or not set(selected) <= node_set:
        raise ValueError("Graph nodes and selected input-axis identities disagree")
    local = {index: position for position, index in enumerate(selected)}
    inward = [(local[a], local[b]) for a, b in edges if a in local and b in local]
    neighbors = [set() for _ in selected]
    for a, b in inward:
        neighbors[a].add(b)
        neighbors[b].add(a)
    unseen, components = set(range(num_joints)), []
    while unseen:
        component, frontier = set(), [min(unseen)]
        while frontier:
            node = frontier.pop()
            if node not in component:
                component.add(node)
                frontier.extend(neighbors[node] - component)
        unseen -= component
        components.append(sorted(selected[i] for i in component))
    metadata = {
        "graph_sha256": hashlib.sha256(raw).hexdigest(),
        "landmark_space": graph["landmark_space"], "subset_policy": "induced",
        "input_global_indices": selected, "directed_inward_edges": len(inward),
        "connected_components": components,
        "isolated_global_indices": [selected[i] for i, adjacent in enumerate(neighbors) if not adjacent],
    }
    # center is unused by native mode='spatial', which partitions self/in/out.
    return {"layout": {"num_node": num_joints, "inward": inward, "center": 0},
            "mode": "spatial"}, metadata


class STGCNPPSkeletonEncoder(SkeletonEncoder):
    """Native backbone, VC normalization, global pooling and project fusion head.

    Only x/y, one person and explicit induced graph specifications are supported.
    Ungated inference removes the pruning hook entirely. Stage-1 gates suppress
    observations after input BatchNorm; they do not delete hidden graph nodes.
    """

    def __init__(self, num_joints, num_coords, fusion_dim, config):
        super().__init__(num_joints, num_coords, fusion_dim, config)
        if num_coords != 2:
            raise ValueError("The audited ST-GCN++ adapter currently supports x/y only")
        frames = config.get("num_frames")
        if type(frames) is not int or frames < 1:
            raise ValueError("ST-GCN++ requires an explicit positive integer num_frames")
        self.num_frames = frames
        if "stgcnpp_adaptive" not in config or config["stgcnpp_adaptive"] not in (None, "init"):
            raise ValueError("Choose stgcnpp_adaptive explicitly: 'init' or null for a fixed-adjacency control")
        graph, metadata = load_graph_spec(config, num_joints)
        if not config.get("stgcnpp_reference_dir"):
            raise ValueError("Set stgcnpp_reference_dir to the audited ST-GCN++ capture directory")
        width = config.get("stgcnpp_base_channels", 64)
        stages = config.get("stgcnpp_num_stages", 10)
        if type(width) is not int or width < 6 or type(stages) is not int or not 2 <= stages <= 10:
            raise ValueError("Invalid ST-GCN++ width or stage count")
        with pinned_backbone_class(config.get("stgcnpp_reference_dir")) as (backbone_class, hashes):
            self.backbone = backbone_class(
                graph_cfg=graph, in_channels=2, num_person=1, data_bn_type="VC",
                base_channels=width, num_stages=stages,
                gcn_adaptive=config["stgcnpp_adaptive"], gcn_with_res=True, tcn_type="mstcn")
            self.backbone.init_weights()
        features = width * 2 ** sum(stage <= stages for stage in (5, 8))
        self.head = nn.Linear(features, fusion_dim)
        self.input_bn_layout = "native_joint_coordinate_VC"
        self.graph_protocol = dict(
            metadata, upstream_commit=UPSTREAM_COMMIT, upstream_source_sha256=hashes,
            adaptive=config["stgcnpp_adaptive"], base_channels=width, num_stages=stages,
            coordinates=2, persons=1, frames=frames, pooling="mean_person_time_joint",
            native_runtime={"torch": str(torch.__version__),
                            "mmcv": sys.modules["mmcv"].__version__,
                            "mmengine": sys.modules["mmengine"].__version__},
            recognition_head="project_fusion_head_not_upstream_recognizer")
        self._gated_forward_active = False

    def _native_input(self, values):
        if (values.ndim != 4 or values.shape[1] != self.num_frames
                or values.shape[2:] != (self.num_joints, 2)):
            raise ValueError("ST-GCN++ input must match (batch, configured frames, configured joints, xy)")
        return values.unsqueeze(1)

    def _pool(self, values):
        return self.head(values.mean(dim=(1, 3, 4)))

    def forward(self, skeleton_keypoints):
        return self._pool(self.backbone(self._native_input(skeleton_keypoints)))

    def forward_with_joint_pruning(self, skeleton_keypoints, pruning_layer, *, location="input"):
        if location != "post_input_normalization":
            raise ValueError("ST-GCN++ selectors require post_input_normalization gates")
        if pruning_layer.num_joints != self.num_joints or pruning_layer.gate_type != "hard_concrete":
            raise ValueError("ST-GCN++ requires its own correctly sized hard-concrete gate")
        values = self._native_input(skeleton_keypoints)
        if self._gated_forward_active:
            raise RuntimeError("Overlapping gated forwards on one ST-GCN++ instance are unsupported")

        def gate(_module, _inputs, output):
            batch, channels, frames = output.shape
            if channels != self.num_joints * 2:
                raise RuntimeError("Native VC channel layout changed")
            grouped = output.reshape(batch, self.num_joints, 2, frames).permute(0, 3, 1, 2)
            return pruning_layer(grouped).permute(0, 2, 3, 1).reshape_as(output)

        self._gated_forward_active = True
        handle = self.backbone.data_bn.register_forward_hook(gate)
        try:
            return self._pool(self.backbone(values))
        finally:
            handle.remove()
            self._gated_forward_active = False
