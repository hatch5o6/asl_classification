"""Extract RTMW-l (384x288) whole-body keypoints with RTMLib, one array per video.

Models are pinned ONNX exports from the official OpenMMLab release, the same pair
as RTMLib's 'performance' preset: a YOLOX-m HumanArt person detector (640x640) and
rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122 for pose. Each video becomes a
float32 array (frames, 133, 3) in COCO-WholeBody order, holding x / width,
y / height and confidence. Detector misses explicitly produce all-NaN frames;
RTMLib's implicit full-image pose fallback is NOT used. Person choice remains
highest mean keypoint confidence per frame, not temporal tracking. Raw scores
are retained and never thresholded as observation labels. Fresh outputs only.
Run it in the separate `rtmw` environment, never in `asl`.
"""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time
from unittest.mock import patch

import cv2
import numpy as np


MODEL_HASHES = {"det": "3dea6513388889f0fff4b77bf7a26013600321b9eb9ceb0e9a400a82572f5f23",
                "pose": "bd033156e5104c4f5d2edfe0453e02661e30a2f3da453ec93c8764d561b83054"}
REGIONS = {"body": (0, 23), "face": (23, 91), "left_hand": (91, 112), "right_hand": (112, 133)}
LAYOUT_SOURCE = "https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/_base_/datasets/coco_wholebody.py"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def video_list(path, column="rgb_path"):
    path = Path(path)
    if path.suffix == ".csv":
        with path.open(newline="") as stream:
            return [row[column] for row in csv.DictReader(stream) if row.get(column)]
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def frame_pose(model, frame):
    """Explicitly distinguish no detector box from a pose on a whole-image box."""
    boxes = np.asarray(model.det_model(frame))
    if boxes.size == 0:
        return np.full((133, 3), np.nan, dtype=np.float32), 0, None, None
    if (boxes.ndim != 2 or boxes.shape[1] != 4 or not np.isfinite(boxes).all()
            or np.any(boxes[:, 2:] <= boxes[:, :2])):
        raise ValueError("Detector boxes must be finite, positive-area N-by-4 xyxy")
    # Calling Wholebody(frame) instead would let RTMPose replace zero boxes
    # with a full-image box. Only call pose_model after proving boxes exist.
    points, scores = model.pose_model(frame, bboxes=boxes)
    points, scores = np.asarray(points), np.asarray(scores)
    if (points.shape != (len(boxes), 133, 2) or scores.shape != (len(boxes), 133)
            or not np.isfinite(points).all() or not np.isfinite(scores).all()):
        raise ValueError("Pose output must contain finite N-by-133 xy and confidence values")
    best = int(np.argmax(scores.mean(axis=1)))
    height, width = frame.shape[:2]
    xy = points[best].astype(np.float64) / np.array([width, height])
    values = np.concatenate([xy, scores[best, :, None]], axis=1).astype(np.float32)
    return values, len(boxes), best, boxes[best].astype(float).tolist()


def recognizer_xy(values):
    """Retain raw xy/c separately; give the old loader its zero-miss convention.

    This is coordinate availability, not ground-truth landmark visibility. No
    confidence threshold or extra recognizer input channel is introduced.
    """
    values = np.asarray(values)
    if values.ndim != 3 or values.shape[0] == 0 or values.shape[1:] != (133, 3):
        raise ValueError("Expected nonempty (T,133,3) RTMW output")
    finite = np.isfinite(values).all(axis=(1, 2))
    missing = np.isnan(values).all(axis=(1, 2))
    if not np.all(finite | missing):
        raise ValueError("RTMW frames must be entirely finite or entirely NaN on a detector miss")
    return np.where(missing[:, None, None], 0., values[:, :, :2]).astype(np.float32)


def extract(model, video, return_metadata=False):
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Cannot open video: {video}")
    frames, people, chosen, boxes = [], [], [], []
    declared = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    dimensions = None
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            if dimensions is not None and dimensions != [height, width]:
                raise ValueError("Changing frame dimensions within a clip")
            dimensions = [height, width]
            values, count, selected, bbox = frame_pose(model, frame)
            frames.append(values)
            people.append(count)
            chosen.append(selected)
            boxes.append(bbox)
    finally:
        capture.release()
    if not frames:
        raise RuntimeError(f"No frames decoded: {video}")
    if declared > 0 and len(frames) != declared:
        raise RuntimeError(f"Decoded {len(frames)} frames, video header says {declared}: {video}")
    values = np.stack(frames)
    metadata = {"declared_frames": declared, "decoded_frames": len(frames), "height_width": dimensions,
                "fps": fps if np.isfinite(fps) and fps > 0 else None,
                "person_counts": people, "selected_person_indices": chosen,
                "selected_boxes_xyxy": boxes, "missing_frames": people.count(0),
                "multi_person_frames": sum(count > 1 for count in people),
                "person_selection": "Per-frame highest mean keypoint confidence; no temporal tracking"}
    return (values, metadata) if return_metadata else values


def profile_evidence(path, require_cuda):
    counts = Counter(event.get("args", {}).get("provider")
                     for event in json.loads(Path(path).read_text()) if event.get("cat") == "Node")
    counts.pop(None, None)
    if require_cuda and not counts.get("CUDAExecutionProvider"):
        raise RuntimeError("Warmup profile contains no CUDA node executions")
    return {"path": str(path), "sha256": sha256(path), "node_events_by_provider": dict(counts),
            "scope": "One synthetic warmup inference, not every operation/frame of the dataset"}


def create_model(det, pose, device="cuda", threads=2, profile_dir=None):
    """Bound ORT threads without editing RTMLib's installed source.

    RTMLib 0.0.16 exposes no SessionOptions argument. Temporarily inject it
    only during the two constructors, restoring the real class even on error.
    GPU-requested sessions must actually register CUDA; a warmup profile can
    additionally prove CUDA node execution. Normal CPU shape ops may remain.
    """
    import onnxruntime as ort
    from rtmlib import Wholebody

    if type(threads) is not int or threads <= 0:
        raise ValueError("ORT thread count must be positive")
    if device != "cpu" and device != "cuda" and not device.startswith("cuda:"):
        raise ValueError("Only explicit cpu/cuda devices are supported")
    cuda = device.startswith("cuda")
    if cuda and hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    original, sessions = ort.InferenceSession, []

    def session_factory(*args, **kwargs):
        if kwargs.get("sess_options") is not None:
            raise RuntimeError("RTMLib session construction changed; re-audit the adapter")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        if profile_dir is not None:
            options.enable_profiling = True
            options.profile_file_prefix = str(Path(profile_dir) / f"warmup_{len(sessions)}")
        kwargs["sess_options"] = options
        session = original(*args, **kwargs)
        if cuda and "CUDAExecutionProvider" not in session.get_providers():
            raise RuntimeError("CUDA requested but the constructed ORT session fell back to CPU")
        session.disable_fallback()
        sessions.append(session)
        return session

    if profile_dir is not None:
        Path(profile_dir).mkdir(parents=True, exist_ok=False)
    with patch.object(ort, "InferenceSession", side_effect=session_factory):
        model = Wholebody(det=str(det), det_input_size=(640, 640), pose=str(pose),
                          pose_input_size=(288, 384), to_openpose=False, backend="onnxruntime", device=device)
    if len(sessions) != 2:
        raise RuntimeError("Expected exactly detector and pose sessions")
    evidence = {}
    for role, tool, shape in (("det", model.det_model, (640, 640, 3)),
                              ("pose", model.pose_model, (384, 288, 3))):
        tool.inference(np.zeros(shape, dtype=np.float32))
        evidence[role] = {"providers": tool.session.get_providers(),
                          "input_shape": tool.session.get_inputs()[0].shape,
                          "intra_op_threads": threads, "inter_op_threads": 1,
                          "run_error_fallback_disabled": True}
        if profile_dir is not None:
            evidence[role]["warmup_profile"] = profile_evidence(tool.session.end_profiling(), cuda)
    return model, evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--videos", type=Path, required=True, help="CSV with rgb_path, or a text list")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--det", type=Path, required=True)
    parser.add_argument("--pose", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--ort-threads", type=int, default=2)
    parser.add_argument("--profile-warmup", action="store_true", help="Prove provider use on one synthetic warmup")
    parser.add_argument("--write-xy", action="store_true", help="Also write finite xy-only recognition inputs")
    args = parser.parse_args()
    if args.report.exists():
        parser.error(f"Refusing to replace report {args.report}")
    if args.out.exists() or args.start < 0 or (args.limit is not None and args.limit <= 0):
        parser.error("Use a new output directory and a nonnegative start/positive limit")
    for role in ("det", "pose"):
        if sha256(getattr(args, role)) != MODEL_HASHES[role]:
            parser.error(f"{role} weights differ from the pinned 384x288 pipeline")
    if args.videos.suffix == ".csv":
        with args.videos.open(newline="") as stream:
            inputs = list(csv.DictReader(stream))
    else:
        inputs = [{"rgb_path": video} for video in video_list(args.videos)]
    videos = [row["rgb_path"] for row in inputs]
    if len(videos) != len(set(videos)) or len(videos) != len({Path(v).stem for v in videos}):
        parser.error("Duplicate videos or colliding output basenames")
    end = None if args.limit is None else args.start + args.limit
    inputs = inputs[args.start:end]
    if not inputs or any(not Path(row["rgb_path"]).is_file() for row in inputs):
        parser.error("Selected videos must be nonempty and exist")
    args.out.mkdir(parents=True, exist_ok=False)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    model, session_evidence = create_model(args.det, args.pose, args.device, args.ort_threads,
                                          args.out / "profiles" if args.profile_warmup else None)
    initialization = time.perf_counter() - started
    records = []
    for row in inputs:
        video = row["rgb_path"]
        target = args.out / f"{Path(video).stem}_rtmw.npy"
        began = time.perf_counter()
        values, quality = extract(model, video, return_metadata=True)
        seconds = time.perf_counter() - began
        if row.get("skel_path"):
            previous = np.load(row["skel_path"], mmap_mode="r", allow_pickle=False)
            if previous.shape != (len(values), 543, 4):
                raise ValueError(f"MediaPipe frame/layout mismatch: {row['skel_path']}: {previous.shape}")
        with target.open("xb") as stream:
            np.save(stream, values)
        xy_path = args.out / f"{Path(video).stem}_rtmw_xy.npy"
        if args.write_xy:
            with xy_path.open("xb") as stream:
                np.save(stream, recognizer_xy(values))
        records.append({"video": video, "source_metadata": row, "output": str(target),
                        "output_sha256": sha256(target), "frames": int(values.shape[0]),
                        "seconds": seconds, **quality,
                        "recognizer_xy": str(xy_path) if args.write_xy else None,
                        "recognizer_xy_sha256": sha256(xy_path) if args.write_xy else None})
    done = [r for r in records if "frames" in r]
    frames, seconds = sum(r["frames"] for r in done), sum(r["seconds"] for r in done)
    report = {"schema_version": 2, "created_utc": datetime.now(timezone.utc).isoformat(), "device": args.device,
              "extractor_sha256": sha256(__file__), "input_list_sha256": sha256(args.videos),
              "layout": {"name": "coco_wholebody_133", "regions_stop_exclusive": REGIONS, "source": LAYOUT_SOURCE},
              "session_evidence": session_evidence, "initialization_seconds": initialization,
              "timing_scope": "Sequential decode and inference, excluding initialization and output writes",
              "missing_detection_policy": "All-NaN raw frame; no RTMLib full-image fallback",
              "recognizer_missing_policy": "Zero xy for unavailable frames; raw xy/confidence retained separately",
              "software_versions": {name: importlib.metadata.version(name) for name in
                                    ("rtmlib", "onnxruntime-gpu", "numpy")},
              "opencv_version": cv2.__version__,
              "det_onnx": {"path": str(args.det), "sha256": sha256(args.det)},
              "pose_onnx": {"path": str(args.pose), "sha256": sha256(args.pose)},
              "videos": len(done), "frames": frames, "seconds": seconds,
              "frames_per_second": frames / seconds if seconds else None, "records": records}
    with args.report.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps({k: report[k] for k in ("videos", "frames", "seconds", "frames_per_second")}))


if __name__ == "__main__":
    main()
