"""Fail-closed dispatch for TEST-only reuse of audited, frozen checkpoints.

Never removes a lock, predictions, or checkpoints. A failed dispatch needs an
explicit reviewed recovery, not a retry in the original output directory.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def check_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Changed dispatch input: {path}")


def checkpoint_digest(path):
    """Hash one no-follow regular-file descriptor and recheck its path identity."""
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("Reference checkpoint must be a regular file")
        value = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
        after = os.fstat(stream.fileno())
        final_path = os.stat(path, follow_symlinks=False)
        identity = lambda item: (item.st_dev, item.st_ino, item.st_mode, item.st_size,
                                 item.st_mtime_ns, item.st_ctime_ns)
        if identity(before) != identity(after) or identity(after) != identity(final_path):
            raise ValueError("Reference checkpoint descriptor/path identity changed while hashing")
        return value.hexdigest()


def inspect_policy(policy_path, expected_hash, task):
    check_hash(policy_path, expected_hash)
    policy = json.loads(Path(policy_path).read_text())
    root, batch = Path(policy["root"]), Path(policy["batch"])
    check_hash(batch / "manifest.json", policy["manifest_sha256"])
    check_hash(batch / "configs_asl_citizen.txt", policy["list_sha256"])
    check_hash(batch / "runtime/prepare_frozen_batch.py", policy["verifier_sha256"])
    manifest = json.loads((batch / "manifest.json").read_text())
    if manifest["batch"] != str(batch):
        raise ValueError("Frozen batch identity changed")
    entries = [entry for entry in policy["references"] if entry["task"] == task]
    if len(entries) != 1:
        raise ValueError("Task is not one of the permitted TEST-only references")
    entry, = entries
    rows = (batch / "configs_asl_citizen.txt").read_text().splitlines()
    config, name, mode = rows[task].split("\t")
    if (config, name, mode) != (entry["config"], entry["job_name"], "test"):
        raise ValueError("Config-list reference changed")
    matches = [run for run in manifest["runs"] if run["config"] == config]
    if len(matches) != 1 or matches[0]["mode"] != "test" or matches[0]["save"] != entry["save"]:
        raise ValueError("Manifest does not bind the expected TEST-only reference")
    check_hash(root / config, entry["config_sha256"])
    # Parse the exact frozen config rather than trusting checkpoint filenames.
    import yaml
    config_values = yaml.safe_load((root / config).read_text())
    if config_values["save"] != entry["save"] or config_values["test_checkpoint"] != entry["checkpoint"]:
        raise ValueError("Config checkpoint/output differs from reviewed policy")
    return policy, entry


def claim_reference(policy, entry):
    """Persist an exclusive claim, then check bytes and output freshness."""
    batch, save = Path(policy["batch"]), Path(entry["save"])
    state = batch / "reference_dispatch"
    state.mkdir(exist_ok=True)
    claim = state / f"task{entry['task']}.started.json"
    with claim.open("x") as stream:
        json.dump({"started_utc": datetime.now(timezone.utc).isoformat(),
                   "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "reference": entry}, stream, indent=2)
    predictions = save / "predictions"
    if not save.is_dir() or str(save.resolve()) != entry["save_resolved"]:
        raise ValueError("Reference output directory identity changed")
    if os.path.lexists(predictions):
        raise FileExistsError(f"Refuse existing or dangling-symlink predictions: {predictions}")
    checkpoint = Path(entry["checkpoint"])
    if checkpoint.is_symlink() or checkpoint.parent != save / "checkpoints":
        raise ValueError("Reference checkpoint must be the reviewed regular file")
    if checkpoint_digest(checkpoint) != entry["checkpoint_sha256"]:
        raise ValueError(f"Changed dispatch input: {checkpoint}")
    if os.path.lexists(predictions):
        raise FileExistsError("Predictions appeared during dispatch verification")
    with (state / f"task{entry['task']}.verified.json").open("x") as stream:
        json.dump({"verified_utc": datetime.now(timezone.utc).isoformat(),
                   "checkpoint_sha256": entry["checkpoint_sha256"],
                   "prediction_path_absent": True}, stream, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--policy-sha256", required=True)
    parser.add_argument("--self-sha256", required=True)
    args = parser.parse_args()
    check_hash(__file__, args.self_sha256)
    task = int(os.environ["SLURM_ARRAY_TASK_ID"])
    policy, entry = inspect_policy(args.policy, args.policy_sha256, task)
    root, batch = Path(policy["root"]), Path(policy["batch"])
    os.chdir(root)
    subprocess.run([sys.executable, "-I", "-B", str(batch / "runtime/prepare_frozen_batch.py"),
                    "verify", "--batch", str(batch), "--config", entry["config"],
                    "--expected-mode", "test"], check=True)
    subprocess.run(["nvidia-smi", "-L"], check=True)
    claim_reference(policy, entry)
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env.update(TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HUB_OFFLINE="1",
               PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
               MKL_THREADING_LAYER="GNU", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    command = ["srun", sys.executable, "-B", str(batch / "runtime/src/train.py"),
               "-c", entry["config"], "-m", "TEST"]
    print(f"Verified reference task={task}; dispatching TEST only", flush=True)
    os.execvpe("srun", command, env)


if __name__ == "__main__":
    main()
