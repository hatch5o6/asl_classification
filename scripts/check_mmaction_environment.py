"""Fingerprint an environment before and after adding MMAction2, on CPU only.

Run the same command in the current environment and in a candidate one, then
compare the JSON reports. Existing encoders (bert, gru, stgcn) must give
bit-identical outputs and gradients for fixed seeds and inputs. That shows the
installation changed nothing they depend on numerically. The ST-GCN++
fingerprint must also match between the installed library (--stgcnpp-source
installed) and the audited source capture (--stgcnpp-source audited). This
compares the code path, not a GPU training recipe.
"""

import argparse
from contextlib import redirect_stdout
import hashlib
import importlib
import importlib.util
import inspect
import io
import json
from pathlib import Path
import platform
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "analysis/stgcnpp_reference_20261202_v2"
GRAPH = ROOT / "data/mediapipe_edges.json"


def tensor_digest(value):
    array = value.detach().to(torch.float64).contiguous().numpy()
    return {"sha256": hashlib.sha256(array.tobytes()).hexdigest(), "sum": float(array.sum())}


def versions():
    report = {"python": platform.python_version(), "executable": sys.executable}
    for name in ("torch", "numpy", "mmcv", "mmengine", "mmaction", "cv2", "decord",
                 "lightning", "transformers", "scipy"):
        try:
            report[name] = getattr(importlib.import_module(name), "__version__", "present")
        except Exception as error:  # report, never hide, a broken import
            report[name] = f"unavailable: {type(error).__name__}: {error}"[:200]
    return report


def fingerprint(encoder, values):
    encoder.train()
    output = encoder(values)
    loss = output.square().mean()
    params = [p for p in encoder.parameters() if p.requires_grad]
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    return {"output": tensor_digest(output),
            "gradient_norm_sum": float(sum(g.norm() for g in grads if g is not None)),
            "unused_parameters": sum(g is None for g in grads),
            "parameters": sum(p.numel() for p in encoder.parameters())}


def existing_encoders():
    sys.path.insert(0, str(ROOT / "src"))
    from models.skeleton_encoders import build_skeleton_encoder
    results = {}
    base = {"num_pose_points": 543, "num_coords": 2, "fusion_dim": 64, "num_frames": 16,
            "gru_hidden_dim": 64, "gru_num_layers": 2, "gru_dropout": 0.0,
            "gru_bidirectional": True, "bert_hidden_layers": 1, "bert_hidden_dim": 64,
            "bert_att_heads": 4, "bert_intermediate_size": 128, "bert_dropout": 0.0}
    for name in ("bert", "gru", "stgcn"):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261203)
            values = torch.randn(2, 16, 543, 2)
            with redirect_stdout(io.StringIO()):
                encoder = build_skeleton_encoder(dict(base, skeleton_encoder=name))
            results[name] = fingerprint(encoder, values)
    return results


def stgcnpp(source, graph_file):
    sys.path.insert(0, str(ROOT / "src"))
    from models import stgcnpp_encoder as adapter
    from models.skeleton_encoders import build_skeleton_encoder
    context = None
    if source == "audited":
        spec = importlib.util.spec_from_file_location("audit", ROOT / "scripts/audit_stgcnpp_reference.py")
        audit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(audit)
        context = audit.reference_classes(REFERENCE)
        backbone, _ = context.__enter__()
        from contextlib import contextmanager

        @contextmanager
        def audited_loader(_directory):
            yield backbone, adapter.verify_native_source(backbone)
        adapter.pinned_backbone_class = audited_loader
    try:
        config = {"skeleton_encoder": "stgcnpp", "num_pose_points": 543, "num_coords": 2,
                  "fusion_dim": 64, "num_frames": 16, "stgcnpp_subset_policy": "induced",
                  "stgcnpp_graph_file": str(graph_file), "stgcnpp_adaptive": "init",
                  "stgcnpp_base_channels": 16, "stgcnpp_num_stages": 4,
                  "stgcnpp_reference_dir": str(REFERENCE)}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261203)
            values = torch.randn(2, 16, 543, 2)
            with redirect_stdout(io.StringIO()):
                encoder = build_skeleton_encoder(config)
            result = fingerprint(encoder, values)
        result["source_sha256"] = encoder.graph_protocol["upstream_source_sha256"]
        result["module_file"] = type(encoder.backbone).__init__.__code__.co_filename
        return result
    finally:
        if context is not None:
            context.__exit__(None, None, None)


def write_trial_graph(path):
    """Smoke-test graph from the raw MediaPipe edge list; not an approved topology."""
    edges = json.loads(GRAPH.read_text())
    graph = {"schema_version": 1, "landmark_space": "mediapipe_holistic_543",
             "node_indices": list(range(543)), "inward": [[int(a), int(b)] for a, b in edges],
             "provenance": ("Environment check only: raw data/mediapipe_edges.json rows "
                            f"(sha256 {hashlib.sha256(GRAPH.read_bytes()).hexdigest()}), "
                            "four components, not an approved ST-GCN++ topology")}
    Path(path).write_text(json.dumps(graph) + "\n")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stgcnpp-source", choices=("none", "production", "audited"), default="none")
    parser.add_argument("--graph", type=Path, default=Path("/tmp/stgcnpp_trial_graph.json"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    report = {"versions": versions(), "existing_encoders": existing_encoders()}
    if args.stgcnpp_source != "none":
        report["stgcnpp"] = stgcnpp(args.stgcnpp_source, write_trial_graph(args.graph))
        report["stgcnpp"]["source"] = args.stgcnpp_source
    text = json.dumps(report, indent=2)
    if args.out:
        with args.out.open("x") as stream:
            stream.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
