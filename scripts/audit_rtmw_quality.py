"""Audit a frozen RTMW diagnostic and make private TRAIN/val overlay sheets.

No inference, recognition score, TEST clip, input edit or automatic quality
verdict is involved. Overlays need visual inspection; numerical consistency
does not establish landmark visibility or localization accuracy.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


MANIFEST_HASH = "8dcd1cb48fe206fd7f3652dc01d9c0f79d8d4a44a21849c89b8888dcf2a77d09"
REGIONS = {"body_feet": (0, 23), "face": (23, 91), "left_hand": (91, 112), "right_hand": (112, 133)}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def checked(path, digest):
    if sha256(path) != digest:
        raise ValueError(f"Changed diagnostic artifact: {path}")


def inspect_arrays(raw, xy, legacy_shape, record):
    raw, xy = np.asarray(raw), np.asarray(xy)
    if (raw.dtype != np.float32 or xy.dtype != np.float32 or raw.ndim != 3
            or raw.shape[0] <= 0 or raw.shape[1:] != (133, 3)
            or xy.shape != raw.shape[:2] + (2,) or tuple(legacy_shape) != (len(raw), 543, 4)
            or record["frames"] != len(raw) or record["decoded_frames"] != len(raw)):
        raise ValueError("Array dtype/layout/frame count disagrees with the diagnostic")
    finite = np.isfinite(raw).all(axis=(1, 2))
    missing = np.isnan(raw).all(axis=(1, 2))
    if not (finite | missing).all() or not np.isfinite(xy).all():
        raise ValueError("Partial-nonfinite raw frame or nonfinite recognizer input")
    if not np.array_equal(xy[finite], raw[finite, :, :2]) or np.any(xy[missing] != 0):
        raise ValueError("Recognizer xy does not preserve raw coordinates/zero missingness")
    counts, chosen, boxes = [record[key] for key in
                             ("person_counts", "selected_person_indices", "selected_boxes_xyxy")]
    if any(len(values) != len(raw) for values in (counts, chosen, boxes)):
        raise ValueError("Per-frame person metadata has wrong length")
    for index, (count, selected, box) in enumerate(zip(counts, chosen, boxes)):
        if type(count) is not int or count < 0 or bool(missing[index]) != (count == 0):
            raise ValueError("Person count does not match raw missingness")
        if count == 0:
            if selected is not None or box is not None:
                raise ValueError("Missing-person frame claims a chosen box")
        else:
            bounds = np.asarray(box)
            if (type(selected) is not int or not 0 <= selected < count or bounds.shape != (4,)
                    or not np.isfinite(bounds).all() or np.any(bounds[2:] <= bounds[:2])):
                raise ValueError("Chosen person/box metadata is malformed")
    if (record["missing_frames"] != int(missing.sum())
            or record["multi_person_frames"] != sum(n > 1 for n in counts)):
        raise ValueError("Aggregate person counts disagree with frame metadata")
    outside = ((xy[finite] < 0) | (xy[finite] > 1)).any(axis=-1)
    return {"frames": len(raw), "finite_frames": int(finite.sum()), "missing_frames": int(missing.sum()),
            "multi_person_frames": record["multi_person_frames"],
            "multi_person_indices": [i for i, n in enumerate(counts) if n > 1],
            "out_of_image_point_frames": {name: int(outside[:, start:stop].sum())
                                           for name, (start, stop) in REGIONS.items()},
            "confidence_min_max": [float(raw[finite, :, 2].min()), float(raw[finite, :, 2].max())]
                                  if finite.any() else None}


def preview_indices(frames, counts):
    if frames <= 0 or len(counts) != frames:
        raise ValueError("Invalid preview frame count")
    return sorted({0, frames // 2, frames - 1} | {i for i, count in enumerate(counts) if count > 1})


def panel(frame, raw, record, frame_index, title):
    height, width = frame.shape[:2]
    if [height, width] != record["height_width"]:
        raise ValueError("Preview decoder dimensions differ from extraction")
    scale = min(320 / width, 260 / height)
    sw, sh = int(round(width * scale)), int(round(height * scale))
    result = np.full((290, 320, 3), 245, dtype=np.uint8)
    result[28:28 + sh, :sw] = cv2.resize(frame, (sw, sh))
    cv2.putText(result, title, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, .32, (0, 0, 0), 1)
    cv2.putText(result, f"frame {frame_index}, people {record['person_counts'][frame_index]}",
                (4, 24), cv2.FONT_HERSHEY_SIMPLEX, .32, (0, 0, 0), 1)
    points = raw[frame_index]
    if np.isfinite(points).all():
        pixel = points[:, :2] * np.array([sw, sh]) + np.array([0, 28])
        for start, color in ((91, (230, 160, 0)), (112, (170, 0, 230))):
            for base in (1, 5, 9, 13, 17):
                chain = [start, *range(start + base, start + base + 4)]
                for a, b in zip(chain, chain[1:]):
                    # Draw only in-image endpoints; do not alter saved coordinates.
                    if (np.all(points[[a, b], :2] >= 0) and np.all(points[[a, b], :2] <= 1)):
                        cv2.line(result, tuple(pixel[a].astype(int)), tuple(pixel[b].astype(int)), color, 1)
        for i, position in enumerate(pixel):
            if np.all(points[i, :2] >= 0) and np.all(points[i, :2] <= 1):
                color = (230, 160, 0) if 91 <= i < 112 else (170, 0, 230) if i >= 112 else (110, 110, 110)
                cv2.circle(result, tuple(position.astype(int)), 2 if i >= 91 else 1, color, -1)
        box = record["selected_boxes_xyxy"][frame_index]
        x1, y1, x2, y2 = np.asarray(box) * scale + np.array([0, 28, 0, 28])
        cv2.rectangle(result, (int(x1), int(y1)), (int(x2), int(y2)), (0, 140, 0), 1)
    return result


def audit(batch, output, expected_hash=MANIFEST_HASH, render=True):
    batch, output = Path(batch).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a fresh private diagnostic-audit directory")
    checked(batch / "manifest.json", expected_hash)
    manifest = json.loads((batch / "manifest.json").read_text())
    for relative, digest in manifest["frozen_sha256"].items():
        path = (batch / relative).resolve()
        if not path.is_relative_to(batch):
            raise ValueError("Frozen diagnostic path escapes batch")
        checked(path, digest)
    for path, digest in manifest["input_sha256"].items():
        checked(path, digest)
    receipt = json.loads((batch / "state/completed.json").read_text())
    report_path = Path(manifest["output_root"]) / "report.json"
    checked(report_path, receipt["report_sha256"])
    report = json.loads(report_path.read_text())
    if ([r["video"] for r in report["records"]] != [r["rgb_path"] for r in manifest["sample"]]
            or any(row["split"] not in ("train", "val") for row in manifest["sample"])):
        raise ValueError("Diagnostic order/split mismatch or unexpected TEST clip")
    for evidence in report["session_evidence"].values():
        profile = evidence["warmup_profile"]
        checked(profile["path"], profile["sha256"])
        events = json.loads(Path(profile["path"]).read_text())
        if not any(e.get("cat") == "Node" and e.get("args", {}).get("provider") == "CUDAExecutionProvider"
                   for e in events):
            raise ValueError("No actual CUDA warmup node execution")
    inspected = []
    for source, record in zip(manifest["sample"], report["records"]):
        checked(record["output"], record["output_sha256"])
        checked(record["recognizer_xy"], record["recognizer_xy_sha256"])
        raw, xy = np.load(record["output"], allow_pickle=False), np.load(record["recognizer_xy"], allow_pickle=False)
        legacy_shape = np.load(source["skel_path"], mmap_mode="r", allow_pickle=False).shape
        evidence = inspect_arrays(raw, xy, legacy_shape, record)
        inspected.append((source, record, raw, evidence))
    output.mkdir(parents=True, exist_ok=False)
    panels, overlay_paths = [], []
    if render:
        for clip, (source, record, raw, _) in enumerate(inspected):
            wanted = set(preview_indices(len(raw), record["person_counts"]))
            capture = cv2.VideoCapture(source["rgb_path"])
            try:
                for frame_index in range(len(raw)):
                    ok, frame = capture.read()
                    if not ok:
                        raise ValueError("Diagnostic preview decode ended early")
                    if frame_index in wanted:
                        title = f"clip{clip:02d} {source['split']} signer{source['signer']} LH=cyan RH=magenta"
                        panels.append(panel(frame, raw, record, frame_index, title))
            finally:
                capture.release()
        for start in range(0, len(panels), 12):
            group = panels[start:start + 12]
            group += [np.full_like(group[0], 255)] * (12 - len(group))
            sheet = np.vstack([np.hstack(group[i:i + 4]) for i in range(0, 12, 4)])
            target = output / f"overlays_{start // 12:02d}.png"
            if not cv2.imwrite(str(target), sheet):
                raise RuntimeError("Could not write private overlay sheet")
            overlay_paths.append(str(target))
    summary = {"created_utc": datetime.now(timezone.utc).isoformat(), "auditor_sha256": sha256(__file__),
               "manifest_sha256": expected_hash, "report_sha256": sha256(report_path),
               "videos": len(inspected), "frames": sum(row[3]["frames"] for row in inspected),
               "coverage": dict(Counter(f"{r[0]['split']}/signer{r[0]['signer']}" for r in inspected)),
               "records": [{"video": source["rgb_path"], **evidence} for source, _, _, evidence in inspected],
               "overlay_images": overlay_paths, "preview_frames": len(panels),
               "visual_review": "Required separately; this script makes no accuracy/visibility judgment",
               "privacy": "Private local audit images only, not public-release artifacts", "test_evaluation": False}
    with (output / "audit.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = audit(args.batch, args.out)
    print(json.dumps({key: summary[key] for key in ("videos", "frames", "preview_frames", "overlay_images")}))


if __name__ == "__main__":
    main()
