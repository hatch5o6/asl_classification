"""Inspect a pinned upstream ST-GCN++ reference without installing or training it.

Downloaded files stay in a caller-selected local audit directory, including their
original copyright and license. They are not vendored into the project runtime.
"""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
COMMIT = "a5a167dff2399e2d182a60332325f9c0d4663517"
REPOSITORY = "https://github.com/open-mmlab/mmaction2"
REFERENCE_FILES = (
    "LICENSE", "mmaction/__init__.py", "requirements.txt", "requirements/mminstall.txt",
    "mmaction/models/backbones/stgcn.py", "mmaction/models/utils/gcn_utils.py",
    "mmaction/models/utils/graph.py", "configs/skeleton/stgcnpp/README.md",
    "configs/skeleton/stgcnpp/stgcnpp_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d.py",
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def fetch_reference(directory):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    files = {}
    for relative in REFERENCE_FILES:
        print(f"Capturing {relative}", flush=True)
        url = f"https://raw.githubusercontent.com/open-mmlab/mmaction2/{COMMIT}/{relative}"
        with urlopen(url, timeout=30) as response:
            content = response.read(2 * 1024 * 1024 + 1)
        if len(content) > 2 * 1024 * 1024:
            raise ValueError("Unexpectedly large reference source file")
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(content)
        files[relative] = {"url": url, "sha256": sha256(path), "bytes": len(content)}
    manifest = {
        "status": "source_capture_only", "repository": REPOSITORY, "commit": COMMIT,
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "training_approved": False, "files": files,
    }
    write_new(directory / "reference_manifest.json", manifest)
    return manifest


def verify_reference(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "reference_manifest.json").read_text())
    if (manifest["repository"] != REPOSITORY or manifest["commit"] != COMMIT
            or set(manifest["files"]) != set(REFERENCE_FILES)):
        raise ValueError("Unexpected reference identity or source inventory")
    for relative, metadata in manifest["files"].items():
        if sha256(directory / relative) != metadata["sha256"]:
            raise ValueError(f"Reference source changed: {relative}")
    return manifest


@contextmanager
def reference_classes(directory):
    """Load unmodified model math with isolated package/registry namespaces.

    This deliberately does NOT test an installed MMAction runner, recognizer,
    preprocessing pipeline, checkpoint, or optimizer. Real MMCV and MMEngine
    operators are used; only MMAction's package initialization is bypassed.
    """
    directory = Path(directory).resolve()
    verify_reference(directory)
    if any(name == "mmaction" or name.startswith("mmaction.") for name in sys.modules):
        raise RuntimeError("Run reference diagnostics in a process without MMAction already loaded")
    from mmengine.registry import Registry

    def load(name, relative):
        spec = importlib.util.spec_from_file_location(name, directory / relative)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    try:
        for name in ("mmaction", "mmaction.models", "mmaction.models.utils", "mmaction.models.backbones"):
            module = types.ModuleType(name)
            module.__path__ = [str(directory / name.replace(".", "/"))]
            sys.modules[name] = module
        registry = types.ModuleType("mmaction.registry")
        registry.MODELS = Registry("isolated_stgcnpp_reference")
        sys.modules[registry.__name__] = registry
        operators = load("mmaction.models.utils.gcn_utils", "mmaction/models/utils/gcn_utils.py")
        graph = load("mmaction.models.utils.graph", "mmaction/models/utils/graph.py")
        utilities = sys.modules["mmaction.models.utils"]
        utilities.Graph = graph.Graph
        for name in ("mstcn", "unit_gcn", "unit_tcn"):
            setattr(utilities, name, getattr(operators, name))
        backbone = load("mmaction.models.backbones.stgcn", "mmaction/models/backbones/stgcn.py")
        yield backbone.STGCN, graph.Graph
    finally:
        for name in list(sys.modules):
            if name == "mmaction" or name.startswith("mmaction."):
                del sys.modules[name]


def gate_normalized_vc(values, pruner):
    """Diagnostic post-BN hook for VC layout (batch*person, joint*xy, time)."""
    if values.ndim != 3 or values.shape[1] != 2 * pruner.num_joints:
        raise ValueError("Expected native VC BatchNorm output with exactly two channels per joint")
    batch, _, frames = values.shape
    grouped = values.reshape(batch, pruner.num_joints, 2, frames).permute(0, 3, 1, 2)
    return pruner(grouped).permute(0, 2, 3, 1).reshape_as(values)


def gated_forward(backbone, values, pruner=None, *, location="input"):
    if values.ndim != 5 or values.shape[1] != 1 or values.shape[-1] != 2:
        raise ValueError("Gated diagnostic expects (batch, one person, time, joint, xy)")
    if location not in ("input", "post_input_normalization"):
        raise ValueError("Unknown diagnostic gate location")
    if pruner is None:
        return backbone(values)
    if location == "input":
        return backbone(pruner(values[:, 0]).unsqueeze(1))
    if backbone.data_bn_type != "VC":
        raise ValueError("Only the audited native VC normalization is supported by this hook")
    handle = backbone.data_bn.register_forward_hook(
        lambda _module, _inputs, output: gate_normalized_vc(output, pruner))
    try:
        return backbone(values)
    finally:
        handle.remove()


def diagnostic_config(coords=2):
    return dict(graph_cfg=dict(layout="coco", mode="spatial"), in_channels=coords,
                num_person=1, gcn_adaptive="init", gcn_with_res=True, tcn_type="mstcn")


def initialized_backbone(STGCN, coords=2):
    from mmengine.logging import MMLogger

    model = STGCN(**diagnostic_config(coords)).cpu()
    logger = MMLogger.get_current_instance()
    previous_level = logger.level
    try:
        logger.setLevel("ERROR")
        model.init_weights()
    finally:
        logger.setLevel(previous_level)
    return model


def gate_probe(STGCN, location):
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, str(ROOT / "src"))
    from models.joint_pruning import JointPruningModule

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(571)
        backbone = initialized_backbone(STGCN).train()
        head = torch.nn.Linear(256, 3)
        pruner = JointPruningModule(17, init_keep_prob=0.5, gate_type="hard_concrete").eval()
        values = torch.randn(4, 1, 16, 17, 2)
        targets = torch.tensor([0, 1, 2, 0])
        activations = []
        handle = backbone.gcn[0].register_forward_pre_hook(
            lambda _module, inputs: activations.append(inputs[0].detach().clone()))
        try:
            baseline = gated_forward(backbone, values)
            with torch.no_grad():
                pruner.joint_logits.fill_(20)
            all_open = gated_forward(backbone, values, pruner, location=location)
            with torch.no_grad():
                pruner.joint_logits.copy_(torch.linspace(-0.6, 0.6, 17))
            positive = gated_forward(backbone, values, pruner, location=location)
            logits = head(positive.mean(dim=(1, 3, 4)))
            loss = F.cross_entropy(logits, targets)
            gradient = torch.autograd.grad(loss, pruner.joint_logits)[0]
            with torch.no_grad():
                pruner.joint_logits.fill_(-20)
                closed = gated_forward(backbone, values, pruner, location=location)
                changed_closed = gated_forward(backbone, values * -17 + 42, pruner, location=location)
        finally:
            handle.remove()
    relative = lambda a, b: float(((a - b).norm() / a.norm().clamp_min(1e-12)).detach())
    return {
        "location": location,
        "checks": {
            "all_open_matches_ungated": bool(torch.equal(baseline, all_open)),
            "finite_features": bool(torch.isfinite(positive).all()),
            "finite_data_gradient": bool(torch.isfinite(gradient).all()),
            "nonzero_data_gradient": bool(gradient.norm() > 0),
            "all_closed_first_graph_input_is_zero": bool(torch.count_nonzero(activations[3]) == 0),
            "all_closed_output_ignores_raw_input": bool(torch.equal(closed, changed_closed)),
        },
        "measurements": {
            "first_graph_input_relative_change": relative(activations[0], activations[2]),
            "backbone_feature_relative_change": relative(baseline, positive),
            "data_gradient_l2": float(gradient.norm()),
        },
    }


def parameter_scaling(STGCN):
    """Count actual modules using toy chain graphs; do not time or forward them."""
    cases = []
    for joints in (10, 24, 48, 100, 270, 543):
        config = diagnostic_config()
        config["graph_cfg"] = dict(
            layout=dict(num_node=joints, inward=[(i, i - 1) for i in range(1, joints)], center=0),
            mode="spatial")
        model = STGCN(**config).cpu()
        adjacency = [p for name, p in model.named_parameters() if name.endswith(".A")]
        total = sum(p.numel() for p in model.parameters())
        adjacency_count = sum(p.numel() for p in adjacency)
        input_norm_count = sum(p.numel() for p in model.data_bn.parameters())
        cases.append({
            "joints": joints, "backbone_parameters": total,
            "learned_adjacency_tensors": len(adjacency), "adjacency_parameters": adjacency_count,
            "input_normalization_parameters": input_norm_count,
            "remaining_parameters": total - adjacency_count - input_norm_count,
            "adjacency_count_matches_native_stages": adjacency_count == model.num_stages * 3 * joints**2,
        })
    return {
        "scope": "constructor_parameter_counts_on_toy_chain_graphs_no_forward_or_timing",
        "anatomical_topology_proposal": False, "cases": cases,
        "non_joint_dependent_parameter_count_is_constant": len({case["remaining_parameters"] for case in cases}) == 1,
    }


def diagnose(directory):
    import mmcv
    import mmengine
    import torch

    manifest = verify_reference(directory)
    torch.set_num_threads(2)
    cases = []
    with reference_classes(directory) as (STGCN, Graph), torch.random.fork_rng(devices=[]):
        torch.manual_seed(311)
        for frames, coords, people in ((16, 2, 1), (64, 2, 1), (100, 2, 1), (100, 3, 2)):
            backbone = initialized_backbone(STGCN, coords).eval()
            values = torch.randn(2, people, frames, 17, coords)
            with torch.no_grad():
                output = backbone(values)
            expected = [2, people, 256, (frames + 3) // 4, 17]
            cases.append({"input_shape": list(values.shape), "output_shape": list(output.shape),
                          "shape_matches": list(output.shape) == expected,
                          "finite": bool(torch.isfinite(output).all()),
                          "upstream_initialization_called": backbone._is_init,
                          "backbone_parameters": sum(p.numel() for p in backbone.parameters())})
        graph = Graph(layout=dict(num_node=4, inward=[(1, 0), (2, 1), (3, 1)], center=0), mode="spatial")
        graph_checks = {
            "toy_custom_graph_has_three_partitions": list(graph.A.shape) == [3, 4, 4],
            "directed_edge_orientation_matches_definition": bool(graph.A[1, 0, 1] > 0 and graph.A[1, 1, 0] == 0),
        }
        probes = [gate_probe(STGCN, site) for site in ("input", "post_input_normalization")]
        capacity = parameter_scaling(STGCN)
    before, after = (probe["measurements"] for probe in probes)
    comparison_checks = {
        "input_gate_intervention_largely_canceled": before["first_graph_input_relative_change"] < .001,
        "post_bn_gate_intervention_retained": after["first_graph_input_relative_change"] > .1,
        "post_bn_data_gradient_over_100x_input_probe": after["data_gradient_l2"] > 100 * before["data_gradient_l2"],
    }
    return {
        "status": "isolated_upstream_backbone_cpu_diagnostics_only", "training_approved": False,
        "optimizer_steps": 0, "benchmark_data_used": False, "pretrained_weights_used": False,
        "reference_commit": manifest["commit"],
        "reference_manifest_sha256": sha256(Path(directory) / "reference_manifest.json"),
        "audit_source_sha256": sha256(__file__),
        "project_pruner_sha256": sha256(ROOT / "src/models/joint_pruning.py"),
        "environment": {"torch": torch.__version__, "mmcv": mmcv.__version__, "mmengine": mmengine.__version__},
        "harness": "Unmodified upstream operators with isolated package and registry namespaces; not an installed MMAction runner",
        "initialization": "Upstream backbone init_weights called; the three-class diagnostic head is randomly initialized",
        "gate_probe": "Deterministic interior hard-concrete gates with backbone BatchNorm in training mode",
        "forward_cases": cases, "graph_checks": graph_checks, "gate_probes": probes,
        "gate_placement_comparison_checks": comparison_checks,
        "parameter_scaling": capacity,
        "pending": [
            "Native training/recognizer/preprocessing/checkpoint reproduction",
            "Approved MediaPipe whole-body graph and subset-remapping/pooling policy",
            "Choice of controlled xy input versus native three-channel features",
            "Graph frame count and validation-only training recipe",
            "Account for joint-dependent learned-adjacency capacity in full-versus-compact comparisons",
            "Production integration of the independently trained selector and GPU checks",
            "Selector stability and benchmark accuracy; independent agent review",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fetch", "verify", "diagnose"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out is not None and args.out.exists():
        parser.error("Refusing to replace an existing audit report")
    if args.command == "fetch":
        result = fetch_reference(args.reference)
    elif args.command == "verify":
        result = verify_reference(args.reference)
    else:
        result = diagnose(args.reference)
    if args.out is not None:
        write_new(args.out, result)
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.command == "diagnose":
        checks = [case["shape_matches"] and case["finite"] and case["upstream_initialization_called"]
                  for case in result["forward_cases"]]
        checks.extend(result["graph_checks"].values())
        checks.extend(result["gate_placement_comparison_checks"].values())
        checks.append(result["parameter_scaling"]["non_joint_dependent_parameter_count_is_constant"])
        checks.extend(case["adjacency_count_matches_native_stages"]
                      for case in result["parameter_scaling"]["cases"])
        checks.extend(value for probe in result["gate_probes"] for value in probe["checks"].values())
        return 0 if all(checks) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
