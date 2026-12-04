"""Freeze and run a diverse TRAIN/validation-only GSL extraction diagnostic.

Four clips per training signer and eight held-out validation-signer clips are
chosen by a fixed hash order, favoring distinct recordings and gloss labels.
This is a coverage sample, not a corpus-wide quality estimate. No TEST split,
recognizer training, output reuse, deletion or automatic retry is supported.
"""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODEL_HASHES = {"det": "3dea6513388889f0fff4b77bf7a26013600321b9eb9ceb0e9a400a82572f5f23",
                "pose": "bd033156e5104c4f5d2edfe0453e02661e30a2f3da453ec93c8764d561b83054"}
PACKAGE_FILES = ("__init__.py", "version.py", "tools/base.py", "tools/solution/wholebody.py",
                 "tools/object_detection/yolox.py", "tools/object_detection/post_processings.py",
                 "tools/pose_estimation/rtmpose.py", "tools/pose_estimation/pre_processings.py",
                 "tools/pose_estimation/post_processings.py", "visualization/skeleton/coco133.py")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(value)


def source_rows(root, split):
    with (root / f"data/gsl/{split}.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    seen = set()
    for row in rows:
        video = row["rgb_path"]
        match = re.fullmatch(r"(.+)_signer(\d+)_rep(\d+)_glosses_glosses(\d+)", Path(video).stem)
        if not match or video in seen or int(row["label"]) < 0 or not row.get("skel_path"):
            raise ValueError("Malformed or duplicated source-split clip")
        seen.add(video)
        row.update(split=split, signer=int(match[2]), recording=f"{match[1]}_signer{match[2]}_rep{match[3]}")
    return rows


def diverse_sample(rows, count, seed):
    if type(count) is not int or count <= 0 or count > len(rows):
        raise ValueError("Sample count must be positive and fit the source rows")
    ordered = sorted(rows, key=lambda r: hashlib.sha256(
        f"{seed}|{r['split']}|{r['rgb_path']}".encode()).digest())
    selected, videos, recordings, labels = [], set(), set(), set()
    for phase in range(3):
        for row in ordered:
            if row["rgb_path"] in videos:
                continue
            if phase < 2 and row["label"] in labels:
                continue
            if phase == 0 and row["recording"] in recordings:
                continue
            selected.append(row)
            videos.add(row["rgb_path"])
            recordings.add(row["recording"])
            labels.add(row["label"])
            if len(selected) == count:
                return selected
    raise ValueError("Could not fill the sample")


def prepare(batch, output_root, models_report, python, root=ROOT):
    root, batch, output_root, python = map(lambda p: Path(p).resolve(), (root, batch, output_root, python))
    if batch.exists() or output_root.exists() or not batch.is_relative_to(root / "analysis"):
        raise FileExistsError("Use new batch/output paths, with the batch under project analysis/")
    train, val = source_rows(root, "train"), source_rows(root, "val")
    if ({r["signer"] for r in train} != {1, 2, 4, 5, 6, 7}
            or {r["signer"] for r in val} != {3}
            or {r["rgb_path"] for r in train} & {r["rgb_path"] for r in val}):
        raise ValueError("Source splits are not the reviewed GSL signer-disjoint split")
    selected = []
    for signer in (1, 2, 4, 5, 6, 7):
        selected.extend(diverse_sample([r for r in train if r["signer"] == signer], 4, 20261203))
    selected.extend(diverse_sample(val, 8, 20261203))
    if len({Path(row["rgb_path"]).stem for row in selected}) != 32:
        raise ValueError("Selected clips collide in output filenames")
    metadata = json.loads(Path(models_report).read_text())
    inputs = {str(root / f"data/gsl/{split}.csv"): sha256(root / f"data/gsl/{split}.csv")
              for split in ("train", "val")}
    inputs[str(Path(models_report).resolve())] = sha256(models_report)
    models = {}
    for role in ("det", "pose"):
        info = metadata[f"{role}_onnx"]
        if info["sha256"] != MODEL_HASHES[role] or sha256(info["path"]) != MODEL_HASHES[role]:
            raise ValueError("Model report/weights do not match the reviewed RTMW pipeline")
        models[role] = info["path"]
        inputs[info["path"]] = MODEL_HASHES[role]
    inputs[str(python)] = sha256(python)
    package = python.parent.parent / "lib/python3.10/site-packages/rtmlib"
    for relative in PACKAGE_FILES:
        inputs[str(package / relative)] = sha256(package / relative)
    for row in selected:
        for key in ("rgb_path", "skel_path"):
            inputs[row[key]] = sha256(row[key])
        shape = np.load(row["skel_path"], mmap_mode="r", allow_pickle=False).shape
        if len(shape) != 3 or shape[0] <= 0 or shape[1:] != (543, 4):
            raise ValueError("Original MediaPipe array is not nonempty T-by-543-by-4")
        row["expected_frames"] = shape[0]
    # All reads/checks above happen before creating any batch/output file.
    csv_text = io.StringIO(newline="")
    writer = csv.DictWriter(csv_text, fieldnames=("split", "signer", "recording", "rgb_path", "skel_path", "label"),
                            extrasaction="ignore")
    writer.writeheader()
    writer.writerows(selected)
    write_new(batch / "videos.csv", csv_text.getvalue())
    for source, target in ((root / "scripts/extract_rtmw.py", batch / "runtime/extract_rtmw.py"),
                           (Path(__file__), batch / "runtime/prepare_rtmw_quality.py")):
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    command = [str(python), "-B", str(batch / "runtime/extract_rtmw.py"), "--videos", str(batch / "videos.csv"),
               "--out", str(output_root / "poses"), "--det", models["det"], "--pose", models["pose"],
               "--device", "cuda", "--ort-threads", "2", "--profile-warmup", "--write-xy",
               "--report", str(output_root / "report.json")]
    manifest = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                "purpose": "Diverse 32-clip GSL TRAIN/validation extraction readiness; no recognition or TEST",
                "root": str(root), "batch": str(batch), "output_root": str(output_root), "python": str(python),
                "test_evaluation": False, "command": command, "input_sha256": inputs,
                "sample": selected, "sampling_seed": 20261203,
                "split_signer_counts": dict(Counter(f"{r['split']}/signer{r['signer']}" for r in selected)),
                "frozen_sha256": {str(p.relative_to(batch)): sha256(p) for p in batch.rglob("*") if p.is_file()}}
    write_new(batch / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    return manifest


def verify(batch, expected_hash):
    batch = Path(batch).resolve()
    if sha256(batch / "manifest.json") != expected_hash:
        raise ValueError("Quality manifest changed")
    manifest = json.loads((batch / "manifest.json").read_text())
    if manifest["batch"] != str(batch) or manifest["test_evaluation"] is not False:
        raise ValueError("Wrong batch identity/scope")
    for relative, digest in manifest["frozen_sha256"].items():
        path = (batch / relative).resolve()
        if not path.is_relative_to(batch) or sha256(path) != digest:
            raise ValueError(f"Frozen quality file changed: {relative}")
    for path, digest in manifest["input_sha256"].items():
        if sha256(path) != digest:
            raise ValueError(f"Quality input changed: {path}")
    return manifest


def run(batch, expected_hash):
    manifest = verify(batch, expected_hash)
    if Path(sys.executable).resolve() != Path(manifest["python"]):
        raise ValueError("Use the frozen RTMW environment interpreter")
    state = Path(batch).resolve() / "state"
    write_new(state / "started.json", json.dumps({"started_utc": datetime.now(timezone.utc).isoformat(),
              "job_id": os.environ.get("SLURM_JOB_ID"), "manifest_sha256": expected_hash}) + "\n")
    environment = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2")
    subprocess.run(manifest["command"], cwd=manifest["root"], env=environment, check=True)
    report_path = Path(manifest["output_root"]) / "report.json"
    report = json.loads(report_path.read_text())
    if (report.get("schema_version") != 2 or report["videos"] != len(manifest["sample"])
            or [r["video"] for r in report["records"]] != [r["rgb_path"] for r in manifest["sample"]]):
        raise ValueError("Output report does not cover the frozen sample")
    for row, result in zip(manifest["sample"], report["records"]):
        if result["frames"] != row["expected_frames"]:
            raise ValueError("Extracted frame counts differ from MediaPipe inputs")
        for key, digest_key in (("output", "output_sha256"), ("recognizer_xy", "recognizer_xy_sha256")):
            if sha256(result[key]) != result[digest_key]:
                raise ValueError("Saved extraction output disagrees with its report")
    write_new(state / "completed.json", json.dumps({"completed_utc": datetime.now(timezone.utc).isoformat(),
              "report_sha256": sha256(report_path), "videos": report["videos"], "frames": report["frames"],
              "test_evaluation": False}) + "\n")
    print(json.dumps({"videos": report["videos"], "frames": report["frames"], "report": str(report_path)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--batch", required=True, type=Path)
    prep.add_argument("--output-root", required=True, type=Path)
    prep.add_argument("--models-report", required=True, type=Path)
    prep.add_argument("--python", required=True, type=Path)
    for name in ("verify", "run"):
        child = commands.add_parser(name)
        child.add_argument("--batch", required=True, type=Path)
        child.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        manifest = prepare(args.batch, args.output_root, args.models_report, args.python)
        print(json.dumps({"videos": len(manifest["sample"]), "batch": str(args.batch),
                          "manifest_sha256": sha256(args.batch / "manifest.json")}))
    elif args.command == "verify":
        manifest = verify(args.batch, args.manifest_sha256)
        print(json.dumps({"verified_videos": len(manifest["sample"]), "test_evaluation": False}))
    else:
        run(args.batch, args.manifest_sha256)


if __name__ == "__main__":
    main()
