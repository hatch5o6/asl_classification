"""Freeze, run and audit small GSL RTMW extraction chunks, never recognizers.

Uses the reviewed extractor unchanged. Each chunk owns a fresh directory and
one report; a failed chunk retains its partial outputs and cannot be rerun in
place. Recover only selected failed chunk IDs in a separately reviewed/frozen
replacement bundle after checking the original Slurm jobs are terminal. No
automatic retry, deletion, exclusion, report adoption or checkpoint selection.
TEST poses are extracted with the already-fixed pipeline, without input labels
or recognition scores. All per-video artifacts remain private.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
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
COUNTS = {"train": 34957, "val": 2330, "test": 3500}
DIAGNOSTIC_SHA = "8dcd1cb48fe206fd7f3652dc01d9c0f79d8d4a44a21849c89b8888dcf2a77d09"
EXTRACTOR_SHA = "63209f0ec578888cd06d449466b01739046a97fbe02579a84b1bbf750ac60304"
AUDITOR_SHA = "9f8bdf45c62807d8beee2f81f0e5c59968aad9dcf48ebcd27c5075efb7fc5552"
FIELDS = ("clip_id", "split", "signer", "rgb_path", "skel_path")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def checked(path, digest):
    if sha256(path) != digest:
        raise ValueError(f"Changed RTMW input/artifact: {path}")


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(value)


def dump_new(path, value):
    write_new(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def isolated_environment():
    # -I also ignores these, but remove them for every descendant/non-Python tool.
    environment = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
    environment.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2")
    return environment


def require_isolated_cli():
    if not sys.flags.isolated:
        raise RuntimeError("Invoke the extraction planner with python -I -B (isolated imports)")


def environment_record(python):
    code = ("import sys,json,importlib.metadata as m,cv2,numpy,rtmlib,onnxruntime; from pathlib import Path; "
            "print(json.dumps({'python':sys.version,'executable':sys.executable,"
            "'packages':{k:m.version(k) for k in ('rtmlib','onnxruntime-gpu','numpy')},"
            "'opencv':cv2.__version__,'isolated':sys.flags.isolated,"
            "'modules':{k:str(Path(v.__file__).resolve()) for k,v in "
            "{'cv2':cv2,'numpy':numpy,'rtmlib':rtmlib,'onnxruntime':onnxruntime}.items()}},sort_keys=True))")
    result = subprocess.run([str(python), "-I", "-B", "-c", code], check=True, capture_output=True,
                            text=True, env=isolated_environment())
    return json.loads(result.stdout)


def partition(clips, max_clips, max_frames):
    if any(type(n) is not int or n <= 0 for n in (max_clips, max_frames)):
        raise ValueError("Chunk bounds must be positive integers")
    chunks, start, frames = [], 0, 0
    for index, clip in enumerate(clips):
        count = clip["expected_frames"]
        if count <= 0 or count > max_frames:
            raise ValueError("A clip exceeds the positive per-chunk frame bound; review it explicitly")
        if index > start and (index - start >= max_clips or frames + count > max_frames
                              or clip["split"] != clips[start]["split"]):
            chunks.append({"id": len(chunks), "start": start, "stop": index,
                           "split": clips[start]["split"], "expected_frames": frames})
            start, frames = index, 0
        frames += count
    if clips:
        chunks.append({"id": len(chunks), "start": start, "stop": len(clips),
                       "split": clips[start]["split"], "expected_frames": frames})
    return chunks


def diagnostic_inputs(batch, inspection, python):
    checked(batch / "manifest.json", DIAGNOSTIC_SHA)
    quality = json.loads((batch / "manifest.json").read_text())
    if Path(quality["python"]).resolve() != python:
        raise ValueError("Use the diagnostic RTMW interpreter")
    for relative, digest in quality["frozen_sha256"].items():
        path = (batch / relative).resolve()
        if not path.is_relative_to(batch):
            raise ValueError("Diagnostic frozen path escapes its batch")
        checked(path, digest)
    inputs = dict(quality["input_sha256"])
    completed = batch / "state/completed.json"
    report_path = Path(quality["output_root"]) / "report.json"
    checked(report_path, json.loads(completed.read_text())["report_sha256"])
    report = json.loads(report_path.read_text())
    review_path, audit_path = inspection / "visual_review.json", inspection / "audit.json"
    review, audit = json.loads(review_path.read_text()), json.loads(audit_path.read_text())
    checked(audit_path, review["audit_sha256"])
    if (audit["manifest_sha256"] != DIAGNOSTIC_SHA or audit["report_sha256"] != sha256(report_path)
            or audit["videos"] != 32 or audit["frames"] != 778 or review["test_evaluation"] is not False
            or report["extractor_sha256"] != EXTRACTOR_SHA):
        raise ValueError("Diagnostic inspection/provenance does not match the reviewed pipeline")
    for path in (batch / "manifest.json", completed, report_path, audit_path, review_path):
        inputs[str(path)] = sha256(path)
    for path, digest in inputs.items():
        checked(path, digest)
    return inputs, {role: report[f"{role}_onnx"]["path"] for role in ("det", "pose")}


def inspect_source_clip(clip):
    skeleton = clip["skel_path"]
    array = np.load(skeleton, mmap_mode="r", allow_pickle=False)
    if array.ndim != 3 or array.shape[0] <= 0 or array.shape[1:] != (543, 4):
        raise ValueError(f"Invalid original MediaPipe layout: {skeleton}: {array.shape}")
    return {**clip, "expected_frames": len(array),
            "canonical_rgb_path": str(Path(clip["rgb_path"]).resolve()),
            "canonical_skel_path": str(Path(skeleton).resolve()),
            "input_sha256": {path: sha256(path) for path in (clip["rgb_path"], skeleton)}}


def source_clips(root, counts):
    if set(counts) != {"train", "val", "test"}:
        raise ValueError("All three GSL splits are required")
    clips, seen, skeletons, stems = [], set(), set(), set()
    for split, expected in counts.items():
        with (root / f"data/gsl/{split}.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != expected:
            raise ValueError(f"Unexpected {split} split size: {len(rows)} != {expected}")
        for row in rows:
            # Keep the original absolute CSV paths. Resolving every remote path
            # adds avoidable metadata I/O and changes the recorded source names.
            video, skeleton = row["rgb_path"], row["skel_path"]
            if not Path(video).is_absolute() or not Path(skeleton).is_absolute():
                raise ValueError("GSL source paths must be absolute")
            stem = Path(video).stem
            match = re.fullmatch(r".+_signer(\d+)_rep\d+_glosses_glosses\d+", stem)
            if (not match or video in seen or skeleton in skeletons or stem in stems
                    or int(match[1]) not in ({1, 2, 4, 5, 6, 7} if split == "train" else {3})):
                raise ValueError("Duplicate/colliding clip or unexpected GSL signer split")
            seen.add(video)
            skeletons.add(skeleton)
            stems.add(stem)
            # No gloss labels are passed to pose extraction or its output metadata.
            clips.append({"clip_id": stem, "split": split, "signer": str(int(match[1])),
                          "rgb_path": video, "skel_path": skeleton})
    if {int(c["signer"]) for c in clips if c["split"] == "train"} != {1, 2, 4, 5, 6, 7}:
        raise ValueError("Training clips do not cover the six reviewed GSL signers")
    # Bounded four-reader I/O, with results in the original CSV order. No GPU.
    # A failed read raises; the bundle is not created and no clip is excluded.
    inspected, canonical_videos, canonical_skeletons = [], set(), set()
    with ThreadPoolExecutor(max_workers=4) as executor:
        # Bound pending work too: an early bad clip must not queue a whole
        # corpus of unnecessary reads before the exception can be returned.
        for start in range(0, len(clips), 128):
            for row in executor.map(inspect_source_clip, clips[start:start + 128]):
                if (row["canonical_rgb_path"] in canonical_videos
                        or row["canonical_skel_path"] in canonical_skeletons):
                    raise ValueError("Canonical video/skeleton aliases collide across clips or splits")
                canonical_videos.add(row["canonical_rgb_path"])
                canonical_skeletons.add(row["canonical_skel_path"])
                inspected.append(row)
                if len(inspected) % 2000 == 0:
                    print(f"Hashed {len(inspected)} GSL video/skeleton pairs", flush=True)
    return inspected


def prepare(batch, output_root, diagnostic, inspection, python, max_clips=256, max_frames=12000,
            root=ROOT, counts=None):
    root, batch, output_root, diagnostic, inspection, python = [Path(p).resolve() for p in
        (root, batch, output_root, diagnostic, inspection, python)]
    if (batch.exists() or output_root.exists() or not batch.is_relative_to(root / "analysis")
            or output_root in (root, root.parent, Path("/")) or output_root.is_relative_to(batch)
            or batch.is_relative_to(output_root)):
        raise FileExistsError("Use fresh, separate batch/output paths; batch must be under project analysis/")
    inputs, models = diagnostic_inputs(diagnostic, inspection, python)
    checked(root / "scripts/extract_rtmw.py", EXTRACTOR_SHA)
    checked(root / "scripts/audit_rtmw_quality.py", AUDITOR_SHA)
    sources = ((root / "scripts/extract_rtmw.py", "runtime/extract_rtmw.py"),
               (root / "scripts/audit_rtmw_quality.py", "runtime/audit_rtmw_quality.py"),
               (Path(__file__), "runtime/prepare_rtmw_chunks.py"),
               (root / "sbatch/run_rtmw_chunk.sh", "launcher.sh"))
    source_hashes = {str(source): sha256(source) for source, _ in sources}
    environment = environment_record(python)
    if environment["packages"]["rtmlib"] != "0.0.16" or environment["packages"]["onnxruntime-gpu"] != "1.23.2":
        raise ValueError("RTMW environment differs from the diagnostic package versions")
    counts = COUNTS if counts is None else counts
    for split in counts:
        path = root / f"data/gsl/{split}.csv"
        inputs[str(path)] = sha256(path)
    clips = source_clips(root, counts)
    chunks = partition(clips, max_clips, max_frames)
    if not chunks:
        raise ValueError("No extraction chunks")
    for path, digest in source_hashes.items():
        checked(path, digest)
    # Avoid creating a misleading partial bundle when preflight encounters bad inputs.
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=FIELDS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(clips)
    write_new(batch / "videos.csv", text.getvalue())
    for source, relative in sources:
        target = batch / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        checked(target, source_hashes[str(source)])
    manifest = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                "root": str(root), "batch": str(batch), "output_root": str(output_root),
                "python": str(python), "environment": environment, "models": models,
                "input_sha256": inputs, "clips": clips, "chunks": chunks,
                "max_clips": max_clips, "max_frames": max_frames,
                "split_counts": dict(Counter(c["split"] for c in clips)),
                "test_pose_extraction": any(c["split"] == "test" for c in clips),
                "test_evaluation": False, "input_labels": False,
                "privacy": "Private per-video outputs; not part of the code/config/index-only release",
                "recovery": "No retry in place. Check original jobs terminal, review a fresh replacement bundle and launch only failed chunk IDs; retain every attempt.",
                "frozen_sha256": {str(p.relative_to(batch)): sha256(p) for p in batch.rglob("*") if p.is_file()}}
    dump_new(batch / "manifest.json", manifest)
    return manifest


def verify_chunk_inputs(manifest, chunk_id):
    if type(chunk_id) is not int or not 0 <= chunk_id < len(manifest["chunks"]):
        raise ValueError("Invalid chunk ID")
    chunk = manifest["chunks"][chunk_id]
    for row in manifest["clips"][chunk["start"]:chunk["stop"]]:
        for key in ("rgb_path", "skel_path"):
            if str(Path(row[key]).resolve()) != row[f"canonical_{key}"]:
                raise ValueError("Canonical source identity changed after preparation")
        for path, expected in row["input_sha256"].items():
            checked(path, expected)


def verify(batch, digest, chunk_id=None):
    batch = Path(batch).resolve()
    checked(batch / "manifest.json", digest)
    manifest = json.loads((batch / "manifest.json").read_text())
    if (manifest["batch"] != str(batch) or manifest["test_evaluation"] is not False
            or manifest["input_labels"] is not False):
        raise ValueError("Wrong extraction-only batch identity/scope")
    for relative, expected in manifest["frozen_sha256"].items():
        path = (batch / relative).resolve()
        if not path.is_relative_to(batch):
            raise ValueError("Frozen path escapes batch")
        checked(path, expected)
    for path, expected in manifest["input_sha256"].items():
        checked(path, expected)
    if chunk_id is not None:
        verify_chunk_inputs(manifest, chunk_id)
    return manifest


def locations(manifest, chunk_id):
    chunk = manifest["chunks"][chunk_id]
    target = Path(manifest["output_root"]) / f"chunk_{chunk_id:04d}"
    state = Path(manifest["batch"]) / "state" / f"chunk_{chunk_id:04d}"
    return chunk, target, state


def validate_report(manifest, chunk_id):
    chunk, target, _ = locations(manifest, chunk_id)
    report_path = target / "report.json"
    report = json.loads(report_path.read_text())
    rows = manifest["clips"][chunk["start"]:chunk["stop"]]
    if (report.get("schema_version") != 2 or report["device"] != "cuda"
            or report["extractor_sha256"] != EXTRACTOR_SHA
            or report["input_list_sha256"] != manifest["frozen_sha256"]["videos.csv"]
            or report["videos"] != len(rows) or report["frames"] != chunk["expected_frames"]
            or [r["video"] for r in report["records"]] != [r["rgb_path"] for r in rows]
            or report["software_versions"] != manifest["environment"]["packages"]
            or report["opencv_version"] != manifest["environment"]["opencv"]):
        raise ValueError("Report does not match frozen chunk/pipeline/software")
    for role in ("det", "pose"):
        model = report[f"{role}_onnx"]
        if model["path"] != manifest["models"][role]:
            raise ValueError("Report names different model weights")
        checked(model["path"], model["sha256"])
        if model["sha256"] != manifest["input_sha256"][model["path"]]:
            raise ValueError("Report weight hash differs from frozen input")
        evidence = report["session_evidence"][role]
        profile = evidence["warmup_profile"]
        path = Path(profile["path"]).resolve()
        if not path.is_relative_to((target / "poses/profiles").resolve()):
            raise ValueError("Profile escapes chunk output")
        checked(path, profile["sha256"])
        if ("CUDAExecutionProvider" not in evidence["providers"]
                or not any(e.get("cat") == "Node" and e.get("args", {}).get("provider") == "CUDAExecutionProvider"
                           for e in json.loads(path.read_text()))):
            raise ValueError("Missing actual CUDA warmup evidence")
    spec = importlib.util.spec_from_file_location("frozen_rtmw_audit", Path(manifest["batch"]) / "runtime/audit_rtmw_quality.py")
    auditor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(auditor)
    missing, multiple = 0, 0
    for source, record in zip(rows, report["records"]):
        if record["source_metadata"] != {key: str(source[key]) for key in FIELDS}:
            raise ValueError("Report source metadata differs from unlabeled frozen CSV")
        for key, suffix in (("output", "_rtmw.npy"), ("recognizer_xy", "_rtmw_xy.npy")):
            path = target / "poses" / f"{source['clip_id']}{suffix}"
            if Path(record[key]).resolve() != path.resolve():
                raise ValueError("Output escapes or mismatches chunk clip identity")
            checked(path, record[f"{key}_sha256"])
        raw = np.load(record["output"], allow_pickle=False)
        xy = np.load(record["recognizer_xy"], allow_pickle=False)
        inspected = auditor.inspect_arrays(raw, xy, (source["expected_frames"], 543, 4), record)
        missing += inspected["missing_frames"]
        multiple += inspected["multi_person_frames"]
    return {"report_sha256": sha256(report_path), "videos": len(rows), "frames": chunk["expected_frames"],
            "missing_frames": missing, "multi_person_frames": multiple, "test_evaluation": False}


def run(batch, digest, chunk_id):
    manifest = verify(batch, digest, chunk_id)
    if (Path(sys.executable).resolve() != Path(manifest["python"])
            or environment_record(manifest["python"]) != manifest["environment"]):
        raise ValueError("Use the frozen RTMW interpreter/environment")
    chunk, target, state = locations(manifest, chunk_id)
    if target.exists() or state.exists():
        raise FileExistsError("Chunk already attempted; preserve it and use reviewed fresh recovery outputs")
    started = {"manifest_sha256": digest, "chunk": chunk_id,
               "started_utc": datetime.now(timezone.utc).isoformat(),
               "job_id": os.environ.get("SLURM_JOB_ID"), "array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
               "array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"), "test_evaluation": False}
    dump_new(state / "started.json", started)
    command = [manifest["python"], "-I", "-B", str(Path(manifest["batch"]) / "runtime/extract_rtmw.py"),
               "--videos", str(Path(manifest["batch"]) / "videos.csv"), "--start", str(chunk["start"]),
               "--limit", str(chunk["stop"] - chunk["start"]), "--out", str(target / "poses"),
               "--det", manifest["models"]["det"], "--pose", manifest["models"]["pose"],
               "--device", "cuda", "--ort-threads", "2", "--profile-warmup", "--write-xy",
               "--report", str(target / "report.json")]
    try:
        subprocess.run(command, cwd=manifest["root"], check=True, env=isolated_environment())
        verify(batch, digest, chunk_id)
        evidence = validate_report(manifest, chunk_id)
        dump_new(state / "completed.json", {**started, **evidence,
                 "completed_utc": datetime.now(timezone.utc).isoformat()})
    except BaseException as error:
        dump_new(state / "failed.json", {**started, "failed_utc": datetime.now(timezone.utc).isoformat(),
                 "error": repr(error), "partial_npy_files": len(list(target.rglob("*.npy"))),
                 "policy": "Partial outputs retained. No automatic retry, overwrite or dataset exclusion."})
        raise
    print(json.dumps({"chunk": chunk_id, **evidence}))


def audit_completed(manifest, digest, chunk_id):
    _, _, state = locations(manifest, chunk_id)
    completed = json.loads((state / "completed.json").read_text())
    if completed["manifest_sha256"] != digest or completed["chunk"] != chunk_id:
        raise ValueError("Completion receipt differs from frozen chunk")
    evidence = validate_report(manifest, chunk_id)
    if any(completed[key] != value for key, value in evidence.items()):
        raise ValueError("Completion receipt differs from audited output")
    return evidence


def audit_chunk(batch, digest, chunk_id):
    manifest = verify(batch, digest, chunk_id)
    return audit_completed(manifest, digest, chunk_id)


def audit_all(batch, digest):
    """Strict single-bundle acceptance; missing/recovery chunks are not omitted.

    Cross-bundle recovery reconciliation needs an explicit separately reviewed
    mapping; it cannot silently choose the convenient report from another run.
    """
    manifest = verify(batch, digest)
    covered, records = [], []
    for chunk in manifest["chunks"]:
        verify_chunk_inputs(manifest, chunk["id"])
        records.append(audit_completed(manifest, digest, chunk["id"]))
        covered.extend(manifest["clips"][chunk["start"]:chunk["stop"]])
    if (covered != manifest["clips"] or len({r["clip_id"] for r in covered}) != len(covered)
            or sum(r["videos"] for r in records) != len(covered)
            or dict(Counter(r["split"] for r in covered)) != manifest["split_counts"]):
        raise ValueError("Completed chunks do not cover the exact frozen corpus")
    return {"manifest_sha256": digest, "audited_chunks": len(records), "videos": len(covered),
            "frames": sum(r["frames"] for r in records), "split_counts": manifest["split_counts"],
            "test_pose_extraction": manifest["test_pose_extraction"], "test_evaluation": False,
            "scope": "All chunks in this one frozen bundle; not automatic cross-bundle recovery reconciliation"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    for flag in ("batch", "output-root", "diagnostic", "inspection", "python"):
        prep.add_argument(f"--{flag}", type=Path, required=True)
    prep.add_argument("--max-clips", type=int, default=256)
    prep.add_argument("--max-frames", type=int, default=12000)
    for name in ("verify", "run", "audit", "audit-all"):
        child = commands.add_parser(name)
        child.add_argument("--batch", type=Path, required=True)
        child.add_argument("--manifest-sha256", required=True)
        if name != "audit-all":
            child.add_argument("--chunk", type=int, required=True)
    args = parser.parse_args()
    require_isolated_cli()
    if args.command == "prepare":
        manifest = prepare(args.batch, args.output_root, args.diagnostic, args.inspection, args.python,
                           args.max_clips, args.max_frames)
        print(json.dumps({"chunks": len(manifest["chunks"]), "videos": len(manifest["clips"]),
                          "split_counts": manifest["split_counts"],
                          "manifest_sha256": sha256(args.batch / "manifest.json")}))
    elif args.command == "run":
        run(args.batch, args.manifest_sha256, args.chunk)
    elif args.command == "audit":
        print(json.dumps(audit_chunk(args.batch, args.manifest_sha256, args.chunk)))
    elif args.command == "audit-all":
        print(json.dumps(audit_all(args.batch, args.manifest_sha256)))
    else:
        manifest = verify(args.batch, args.manifest_sha256, args.chunk)
        print(json.dumps({"verified_chunk": args.chunk, **manifest["chunks"][args.chunk]}))


if __name__ == "__main__":
    main()
