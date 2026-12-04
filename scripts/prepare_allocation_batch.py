"""Prepare and verify the K=10 allocation-versus-identity batch for the Transformer.

Three allocations per corpus, each a number of landmarks per anatomical region:
  learned   - the region counts of that corpus's learned top-10 (stage-2 config)
  bilateral - five landmarks on each hand
  onehand   - ten landmarks on the hand chosen without labels from training-split
              wrist motion in the November 28 preregistration
Within an allocation, each draw samples identities uniformly without replacement
inside every region, as the existing composition-matched controls did. Each
(corpus, allocation) has its own generator, so the first D draws are the same
however many draws are prepared.

Draw i of every allocation trains with recognizer seed 4000 + i, allowing paired
contrasts without assuming identical seed effects across allocations. The learned
top-10 subset is also rerun at seeds 4000-4002 as a runtime-reproduction diagnostic,
not a statistical equivalence test against the historical runs.
Every config is cloned from the corpus's topk10_seed4000.yaml and differs only in
seed, save and joint_indices_file. The runtime source is frozen into the batch.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
REGIONS = {"face": (0, 468), "body": (468, 501), "left": (501, 522), "right": (522, 543)}
SOURCES = {"autsl": "configs/stage2_hc/autsl/topk10_seed4000.yaml",
           "asl_citizen": "configs/stage2_ext/asl_citizen/topk10_seed4000.yaml",
           "gsl": "configs/stage2_hc/gsl/topk10_seed4000.yaml"}
TAGS = {"autsl": "autsl", "asl_citizen": "aslc", "gsl": "gsl"}
HAND_CHOICE = "configs/rebuttal_rules_20261128/manifest.json"
ALLOCATIONS = ("learned", "bilateral", "onehand")
GENERATOR_SEED = 20261202
BASE_SEED = 4000
LEARNED_SEEDS = (4000, 4001, 4002)
CHANGED_KEYS = {"seed", "save", "joint_indices_file"}
SPLIT_KEYS = ("train_csv", "val_csv", "test_csv", "class_id_csv")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(text)


def counts_of(indices):
    return {region: sum(lo <= i < hi for i in indices) for region, (lo, hi) in REGIONS.items()}


def draw_subsets(counts, n, key):
    """n subsets matching counts per region; prefix-stable for a fixed key."""
    if sum(counts.values()) < 1 or any(k > hi - lo for region, k in counts.items()
                                       for lo, hi in [REGIONS[region]]):
        raise ValueError(f"Infeasible allocation: {counts}")
    rng = np.random.default_rng([GENERATOR_SEED, *key])
    subsets = []
    for _ in range(n):
        subset = []
        for region, (lo, hi) in REGIONS.items():
            k = counts.get(region, 0)
            if k:
                subset += rng.choice(np.arange(lo, hi), size=k, replace=False).tolist()
        subsets.append(sorted(int(i) for i in subset))
    return subsets


def read_indices(path):
    value = json.loads(Path(path).read_text())
    return value["indices"] if isinstance(value, dict) else value


def prepare(batch, output_root, draws, root=ROOT):
    root, batch, output_root = Path(root).resolve(), Path(batch).resolve(), Path(output_root)
    index_dir = root / "data/region_subsets/allocation_k10"
    config_dir = root / "configs/acl2027/alloc_k10"
    for path in (batch, index_dir, config_dir, output_root):
        if path.exists():
            raise FileExistsError(f"Refusing to reuse {path}")
    if draws < 2:
        raise ValueError("Need at least two draws per allocation")
    hands = json.loads((root / HAND_CHOICE).read_text())["hand_choice"]
    runs, allocation_counts, inputs = [], {}, {}
    for corpus_index, (corpus, source) in enumerate(SOURCES.items()):
        base = yaml.safe_load((root / source).read_text())
        learned = read_indices(root / base["joint_indices_file"])
        if len(learned) != 10 or base["num_pose_points"] != 10:
            raise ValueError(f"Expected a K=10 source config for {corpus}")
        hand = hands[corpus]["hand"]
        counts = {"learned": {r: k for r, k in counts_of(learned).items() if k},
                  "bilateral": {"left": 5, "right": 5}, "onehand": {hand: 10}}
        allocation_counts[corpus] = counts
        for key in SPLIT_KEYS:
            inputs[base[key]] = sha256(root / base[key])
        inputs[source] = sha256(root / source)
        inputs[base["joint_indices_file"]] = sha256(root / base["joint_indices_file"])
        planned = [(allocation, i, BASE_SEED + i, subset)
                   for allocation_index, allocation in enumerate(ALLOCATIONS)
                   for i, subset in enumerate(draw_subsets(counts[allocation], draws,
                                                           (corpus_index, allocation_index)))]
        planned += [("learned_subset", None, seed, sorted(learned)) for seed in LEARNED_SEEDS]
        for allocation, i, seed, subset in planned:
            name = f"{allocation}_draw{i:02d}" if i is not None else f"{allocation}_seed{seed}"
            index_path = index_dir / f"{corpus}_{name}.json"
            if i is not None:
                write_new(index_path, json.dumps(subset) + "\n")
                joint_file = str(index_path.relative_to(root))
            else:
                joint_file = base["joint_indices_file"]
            config = dict(base, seed=seed, save=str(output_root / corpus / name),
                          joint_indices_file=joint_file)
            changed = {k for k in set(config) | set(base) if config.get(k) != base.get(k)}
            if not changed <= CHANGED_KEYS:
                raise ValueError(f"Unexpected configuration change: {changed}")
            config_path = config_dir / corpus / f"{name}.yaml"
            write_new(config_path, yaml.safe_dump(config, sort_keys=False))
            runs.append({"corpus": corpus, "allocation": allocation, "draw": i, "seed": seed,
                         "indices": subset, "counts": counts_of(subset),
                         "config": str(config_path.relative_to(root)), "source": source,
                         "joint_indices_file": joint_file, "save": config["save"],
                         "job_name": f"alloc_{TAGS[corpus]}_{name}",
                         "config_sha256": sha256(config_path)})
    for path in sorted((root / "src").rglob("*.py")):
        target = batch / "runtime/src" / path.relative_to(root / "src")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    shutil.copy2(Path(__file__), batch / "runtime/prepare_allocation_batch.py")
    for corpus in SOURCES:
        lines = [f"{run['config']}\t{run['job_name']}" for run in runs if run["corpus"] == corpus]
        write_new(batch / f"configs_{corpus}.txt", "\n".join(lines) + "\n")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
    manifest = {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "K=10 allocation versus identity, Transformer stage 2 (train, then test best-val)",
        "base_commit": commit.stdout.strip() or None, "batch": str(batch),
        "output_root": str(output_root), "generator_seed": GENERATOR_SEED,
        "draws_per_allocation": draws, "allocation_counts": allocation_counts,
        "hand_choice_source": {"path": HAND_CHOICE, "sha256": sha256(root / HAND_CHOICE)},
        "input_sha256": inputs,
        "runtime_sha256": {str(p.relative_to(batch)): sha256(p)
                           for p in sorted((batch / "runtime").rglob("*")) if p.is_file()},
        "runs": runs,
    }
    write_new(batch / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    return manifest


def verify(batch, config, root=None):
    """Check the frozen runtime, inputs, this config and its subset before a run.

    The project root defaults to the working directory, because the frozen copy
    of this script lives inside the batch, not in the project's scripts folder.
    """
    root = Path.cwd() if root is None else Path(root)
    root, batch = root.resolve(), Path(batch).resolve()
    manifest = json.loads((batch / "manifest.json").read_text())
    if manifest["batch"] != str(batch):
        raise ValueError("Batch moved; prepare a new batch")
    for relative, digest in manifest["runtime_sha256"].items():
        if sha256(batch / relative) != digest:
            raise ValueError(f"Frozen runtime changed: {relative}")
    for relative, digest in manifest["input_sha256"].items():
        if sha256(root / relative) != digest:
            raise ValueError(f"Input changed: {relative}")
    matches = [run for run in manifest["runs"] if run["config"] == str(config)]
    if len(matches) != 1:
        raise ValueError(f"Config is not in this batch: {config}")
    run = matches[0]
    if sha256(root / run["config"]) != run["config_sha256"]:
        raise ValueError(f"Config changed: {config}")
    if read_indices(root / run["joint_indices_file"]) != run["indices"]:
        raise ValueError(f"Subset changed: {run['joint_indices_file']}")
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    child = commands.add_parser("prepare")
    child.add_argument("--batch", type=Path, required=True)
    child.add_argument("--output-root", type=Path, required=True)
    child.add_argument("--draws", type=int, required=True)
    child = commands.add_parser("verify")
    child.add_argument("--batch", type=Path, required=True)
    child.add_argument("--config", type=Path, required=True)
    child.add_argument("--root", type=Path, help="Project root; defaults to the working directory")
    args = parser.parse_args()
    if args.command == "prepare":
        manifest = prepare(args.batch, args.output_root, args.draws)
        print(json.dumps({"runs": len(manifest["runs"]),
                          "allocation_counts": manifest["allocation_counts"]}, indent=2))
    else:
        run = verify(args.batch, args.config, args.root)
        print(json.dumps({key: run[key] for key in ("corpus", "allocation", "draw", "seed", "save")}))


if __name__ == "__main__":
    main()
