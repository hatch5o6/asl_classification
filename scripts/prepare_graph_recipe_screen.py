"""Specify a small validation-only K48 graph recipe/frame screen; never launch.

Retains the independently accepted compact anatomy/graph, one development seed
and no gates or TEST split. Candidate recipes are not a factorial attribution
study or reproductions of native action-recognition scores. No automatic winner
or scientific selector launch follows this screen.
"""

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
PILOT_SHA = "6758a65cb59d7b4470e05ca6240cf5dbaf32bbc87c60e00309af3eda20493f38"
RATES = ("pretrained_learning_rate", "new_learning_rate", "skel_learning_rate", "class_learning_rate")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def typed_difference_keys(before, after):
    """Numeric equality alone misses Lightning's int/float cadence semantics."""
    def typed(value):
        if isinstance(value, dict):
            return (type(value).__name__, {key: typed(item) for key, item in value.items()})
        if isinstance(value, (list, tuple)):
            return (type(value).__name__, [typed(item) for item in value])
        return (type(value).__name__, value)
    return {key for key in set(before) | set(after)
            if key not in before or key not in after or typed(before[key]) != typed(after[key])}


def variants(base):
    if (base.get("skeleton_encoder") != "stgcnpp" or base.get("seed") != 4300
            or base.get("max_steps") != 10000 or base.get("num_frames") != 16
            or base.get("joint_pruning") is not False or base.get("use_gating") is not False
            or base.get("test_csv") is not None or base.get("num_coords") != 2
            or base.get("use_adam_optimizer", False) or base.get("use_reduce_lr_on_plateau", False)):
        raise ValueError("Unexpected compact development source/protocol")
    result = {}
    for name, lr, frames, optimizer in (("adamw1e4_t16", .0001, 16, "adamw"),
                                         ("adamw3e4_t16", .0003, 16, "adamw"),
                                         ("adamw1e3_t16", .001, 16, "adamw"),
                                         ("adamw3e4_t64", .0003, 64, "adamw"),
                                         ("sgd5e2_t64", .05, 64, "sgd")):
        config = copy.deepcopy(base)
        config.update({key: lr for key in RATES})
        config.update(optimizer_name=optimizer, lr_schedule="linear" if optimizer == "adamw" else "cosine",
                      warmup_steps=500, num_frames=frames, weight_decay=.01 if optimizer == "adamw" else .0005)
        if optimizer == "sgd":
            config.update(sgd_momentum=.9, sgd_nesterov=True, cosine_min_lr_ratio=0.)
        result[name] = config
    return result


def generate(design, pilot, root=ROOT):
    root, design, pilot = [Path(p).resolve() for p in (root, design, pilot)]
    if design.exists() or not design.is_relative_to(root / "analysis"):
        raise FileExistsError("Use a fresh graph-recipe design under analysis/")
    if sha256(pilot / "manifest.json") != PILOT_SHA:
        raise ValueError("Use the independently accepted frozen graph-policy v2 pilot")
    parent = json.loads((pilot / "manifest.json").read_text())
    reference = next(r for r in parent["runs"] if r["name"] == "k48_shared")
    source = root / reference["source"]
    if sha256(source) != parent["input_sha256"][reference["source"]]:
        raise ValueError("Accepted graph recipe source changed")
    configs = variants(yaml.safe_load(source.read_text()))
    if len(reference["indices"]) != 48 or reference["mode"] != "train":
        raise ValueError("Reference is not validation-only K48")
    design.mkdir(parents=True, exist_ok=False)
    sources, runs = {}, []
    for name, config in configs.items():
        path = design / "sources" / f"{name}.yaml"
        path.parent.mkdir(exist_ok=True)
        with path.open("x") as stream:
            yaml.safe_dump(config, stream, sort_keys=False)
        sources[str(path.relative_to(root))] = sha256(path)
        runs.append({"name": name, "corpus": "gsl", "source": str(path.relative_to(root)), "overrides": {},
                     "subset": reference["indices"], "subset_source": None, "mode": "train"})
    report = {"created_utc": datetime.now(timezone.utc).isoformat(),
              "accepted_pilot": str(pilot), "accepted_manifest_sha256": PILOT_SHA,
              "seed": 4300, "K": 48, "max_steps": 10000, "test_evaluation": False,
              "sources_sha256": sources,
              "reference": "Existing k48_shared low-LR pilot15982354_2; not a matched single-LR sweep member",
              "rationale": ["Three uniform-group AdamW rates at16frames, keeping linear decay andWD.01 fixed",
                            "One64frame run at AdamW3e-4 changes only temporal coverage relative to its16frame counterpart",
                            "SGD.05,momentum.9,Nesterov,cosine,WD.0005 at64frames is a native-recipe-motivated adaptation, not a factorial optimizer effect or published-score reproduction"],
              "decision": "Review every completed validation curve, stability and cost. An undertrained10k screen need not select a winner or establish convergence. Do not tune perK or use TEST. Fix a sufficient scientific budget after development.",
              "launch_gate": "Independent review and GPU readiness first, particularly new64frame/SGD conditions. No launch by this generator. Planned bound2A100hours perdevelopment run,no requeue.",
              "selector_gate": "Before any SGD selector, directly validate data/L0 gate gradients, optimizer membership and meaningful gate movement. No separate gate optimizer is silently introduced."}
    with (design / "design.json").open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    # Only immutable inputs are inherited, never a working-tree launcher/preparer.
    extra = [p for p in parent["input_sha256"] if p not in {r["source"] for r in parent["runs"]}
             and p not in ("data/gsl/train.csv", "data/gsl/val.csv", "data/gsl/class_ids.csv")]
    spec = {"batch_name": "graph_recipe_20261203_v1",
            "purpose": "Approved small GSL validation-only compact graph recipe/frame development screen;five10k runs,seed4300,no gates or TEST. Candidates and caveats are frozen in design.json;not final recipe approval.",
            "extra_inputs": [*extra, str((pilot / "manifest.json").relative_to(root)),
                             str((design / "design.json").relative_to(root))], "runs": runs}
    with (design / "spec.json").open("x") as stream:
        json.dump(spec, stream, indent=2)
        stream.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    args = parser.parse_args()
    report = generate(args.design, args.pilot)
    print(json.dumps({"candidate_runs": len(report["sources_sha256"]), "test_evaluation": False,
                      "design_sha256": sha256(args.design / "design.json")}))


if __name__ == "__main__":
    main()
