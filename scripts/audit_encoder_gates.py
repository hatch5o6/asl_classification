"""Audit existing encoder/gate interactions on small synthetic CPU inputs.

This is not a published-model reproduction, accuracy experiment, or speed test.
No datasets, checkpoints, optimizer steps, or GPU devices are used. The report
explicitly leaves every encoder unapproved for the next experimental batch.
"""

import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import platform
import sys

import torch
import torch.nn.functional as F
import transformers


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from models.joint_pruning import JointPruningModule
from models.skeleton_encoders import build_skeleton_encoder


ENCODERS = ("bert", "gru", "stgcn", "spoter")


def small_config(encoder):
    """Small diagnostic dimensions, deliberately not any paper configuration."""
    return {
        "skeleton_encoder": encoder, "num_pose_points": 6, "num_coords": 2,
        "num_frames": 8, "fusion_dim": 8,
        "bert_hidden_dim": 16, "bert_hidden_layers": 1, "bert_att_heads": 2,
        "bert_intermediate_size": 32, "bert_dropout": 0.0,
        "gru_hidden_dim": 16, "gru_num_layers": 2, "gru_dropout": 0.0,
        "stgcn_channels": [8], "stgcn_kernel_size": 3,
        "stgcn_input_bn_layout": "joint_coordinate",
        "spoter_hidden_dim": 16, "spoter_hidden_layers": 2, "spoter_att_heads": 2,
    }


def relative_change(reference, changed):
    return ((reference - changed).norm() / reference.norm().clamp_min(1e-12)).item()


def controlled_forward(encoder, value, pruning_layer=None, *, location="input"):
    # Keep dropout draws identical between interventions without disabling the
    # encoder's training-mode normalization, which is what we need to inspect.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1234)
        if pruning_layer is None:
            return encoder(value)
        return encoder.forward_with_joint_pruning(value, pruning_layer, location=location)


def audit_encoder(name, *, gate_location="input"):
    config = small_config(name)
    with torch.random.fork_rng(devices=[]), redirect_stdout(io.StringIO()):
        torch.manual_seed(571)
        encoder = build_skeleton_encoder(config).cpu().train()
        head = torch.nn.Linear(config["fusion_dim"], 3)
        pruner = JointPruningModule(
            num_joints=config["num_pose_points"], init_keep_prob=0.5,
            gate_type="hard_concrete").cpu().eval()
        # eval() here selects the differentiable deterministic gate, not an
        # optimizer run. Encoder BatchNorm remains in training mode.
        value = torch.randn(4, config["num_frames"], config["num_pose_points"], 2)
        targets = torch.tensor([0, 1, 2, 0])

        normalized_inputs = []
        handle = None
        if name == "stgcn":
            handle = encoder.st_layers[0].register_forward_pre_hook(
                lambda _module, args: normalized_inputs.append(args[0].detach().clone()))
        try:
            with torch.no_grad():
                baseline = controlled_forward(encoder, value)
                pruner.joint_logits.fill_(20.0)
                all_open = controlled_forward(encoder, value, pruner, location=gate_location)
            with torch.no_grad():
                pruner.joint_logits.copy_(torch.linspace(-0.6, 0.6, config["num_pose_points"]))
            masked = pruner(value)
            features = controlled_forward(encoder, value, pruner, location=gate_location)
            loss = F.cross_entropy(head(features), targets)
            data_gradient = torch.autograd.grad(loss, pruner.joint_logits)[0]
            penalty_gradient = torch.autograd.grad(pruner.expected_l0(), pruner.joint_logits)[0]
            with torch.no_grad():
                pruner.joint_logits.fill_(-20.0)
                closed_input = pruner(value)
                closed_output = controlled_forward(encoder, value, pruner, location=gate_location)
        finally:
            if handle is not None:
                handle.remove()

    checks = {
        "feature_shape": list(features.shape) == [4, config["fusion_dim"]],
        "finite_features": bool(torch.isfinite(features).all()),
        "all_open_matches_ungated": bool(torch.equal(baseline, all_open)),
        "all_closed_input_is_zero": bool(torch.count_nonzero(closed_input) == 0),
        "finite_all_closed_output": bool(torch.isfinite(closed_output).all()),
        "finite_data_gradient_to_gates": bool(torch.isfinite(data_gradient).all()),
        "nonzero_data_gradient_to_gates": bool(data_gradient.abs().max() > 0),
        "finite_positive_l0_gradient": bool(torch.isfinite(penalty_gradient).all()
                                            and (penalty_gradient > 0).all()),
    }
    warnings = ["Published architecture fidelity and benchmark performance remain unverified."]
    measurements = {
        "coordinate_scale_reference_relative_change": relative_change(value, masked.detach()),
        "positive_gate_input_relative_change": relative_change(value, masked.detach())
        if gate_location == "input" else 0.0,
        "positive_gate_feature_relative_change": relative_change(baseline, features.detach()),
        "data_gradient_abs_max": data_gradient.abs().max().item(),
        "data_gradient_l2": data_gradient.norm().item(),
        "l0_gradient_l2": penalty_gradient.norm().item(),
    }
    if name == "stgcn":
        measurements["positive_gate_post_bn_relative_change"] = relative_change(
            normalized_inputs[0], normalized_inputs[2])
        measurements["graph_activation_measurement_site"] = "first_graph_block_input_after_any_gate"
        if gate_location == "post_input_normalization":
            checks["all_closed_first_graph_block_input_is_zero"] = bool(
                torch.count_nonzero(normalized_inputs[3]) == 0)
        if gate_location == "input":
            warnings.append(
                "Joint-coordinate BatchNorm largely removes positive, batch-shared input "
                "gate scaling. Gate placement needs validation before selection training. "
                "Hard-zero gates and evaluation-mode statistics behave differently.")
        else:
            warnings.append(
                "Post-normalization gating is an opt-in methodological change. "
                "Its benchmark accuracy and selector stability remain untested.")
    if name == "spoter":
        warnings.append(
            "This is the project's spatial/temporal BERT variant, not a faithful "
            "reproduction of published SPOTER's class-query encoder-decoder.")
    if name == "bert":
        measurements["effective_attention_dropout"] = encoder.encoder.config.attention_probs_dropout_prob
        measurements["unused_attention_dropout_attribute"] = getattr(
            encoder.encoder.config, "attention_dropout", None)
        if measurements["unused_attention_dropout_attribute"] is not None:
            warnings.append(
                "BERT does not use the attention_dropout attribute; inspect "
                "attention_probs_dropout_prob and the instantiated attention modules.")
    return {
        "encoder": name, "config": config, "gate_location": gate_location, "checks": checks,
        "measurements": measurements, "warnings": warnings,
        "ready_for_training": False,
    }


def audit(encoders=ENCODERS, *, stgcn_gate_location="input"):
    unknown = set(encoders) - set(ENCODERS)
    if unknown:
        raise ValueError(f"Unknown encoders: {sorted(unknown)}")
    if stgcn_gate_location not in ("input", "post_input_normalization"):
        raise ValueError("Invalid ST-GCN joint_pruning_location")
    return {
        "status": "synthetic_diagnostics_only", "device": "cpu",
        "gate_probe": "deterministic_interior_hard_concrete_with_encoder_in_train_mode",
        "optimizer_steps": 0, "benchmark_data_used": False,
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "transformers": transformers.__version__},
        "source_sha256": {
            relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
            for relative in (
                "src/models/skeleton_encoders.py", "src/models/joint_pruning.py",
                "src/models/lightning_asl.py", "src/train.py",
                "scripts/audit_encoder_gates.py")
        },
        "results": [audit_encoder(name, gate_location=stgcn_gate_location if name == "stgcn" else "input")
                    for name in encoders],
    }


def write_new(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoders", nargs="+", choices=ENCODERS, default=list(ENCODERS))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--stgcn-gate-location", choices=("input", "post_input_normalization"),
                        default="input")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.out is not None and args.out.exists():
        parser.error(f"Refusing to replace an existing audit: {args.out}")
    torch.set_num_threads(args.threads)
    report = audit(args.encoders, stgcn_gate_location=args.stgcn_gate_location)
    if args.out is not None:
        write_new(args.out, report)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if all(all(result["checks"].values()) for result in report["results"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
