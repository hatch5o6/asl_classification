"""Synthetic CPU checks; never load pose weights, allocate GPUs or fetch models."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("rtmw_extraction", ROOT / "scripts/extract_rtmw.py")
extractor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(extractor)


class FrameExtractionTests(unittest.TestCase):
    def model(self, boxes=None, persons=1):
        if boxes is None:
            boxes = np.tile([0., 0., 400., 100.], (persons, 1))
        points = np.tile([200., 50.], (persons, 133, 1))
        scores = np.full((persons, 133), .1)
        return SimpleNamespace(det_model=Mock(return_value=boxes),
                               pose_model=Mock(return_value=(points, scores)))

    def test_detector_miss_never_calls_the_full_image_pose_fallback(self):
        model = self.model(boxes=np.empty((0, 4)))
        values, count, selected, box = extractor.frame_pose(model, np.zeros((100, 400, 3), dtype=np.uint8))
        self.assertTrue(np.isnan(values).all())
        self.assertEqual(values.shape, (133, 3))
        self.assertEqual(count, 0)
        self.assertIsNone(selected)
        self.assertIsNone(box)
        model.pose_model.assert_not_called()

    def test_xy_is_normalized_to_original_image_not_person_box(self):
        model = self.model(boxes=np.array([[100., 25., 300., 75.]]))
        values, count, selected, box = extractor.frame_pose(model, np.zeros((100, 400, 3), dtype=np.uint8))
        np.testing.assert_array_equal(values[:, :2], np.full((133, 2), .5, dtype=np.float32))
        self.assertEqual(values.dtype, np.float32)
        self.assertEqual((count, selected), (1, 0))
        self.assertEqual(box, [100., 25., 300., 75.])

    def test_person_selection_uses_mean_keypoint_confidence_not_detector_rank(self):
        model = self.model(persons=2)
        points, scores = model.pose_model.return_value
        points[0] = [40., 10.]
        scores[1] = .2
        values, count, selected, _ = extractor.frame_pose(model, np.zeros((100, 400, 3), dtype=np.uint8))
        self.assertEqual((count, selected), (2, 1))
        np.testing.assert_array_equal(values[:, :2], np.full((133, 2), .5, dtype=np.float32))

    def test_coordinates_are_not_clipped_or_filtered_by_confidence(self):
        model = self.model()
        points, scores = model.pose_model.return_value
        points[0, 0], scores[0, 0] = [-40., 150.], 0.
        values, *_ = extractor.frame_pose(model, np.zeros((100, 400, 3), dtype=np.uint8))
        np.testing.assert_allclose(values[0], [-.1, 1.5, 0.])

    def test_bad_boxes_pose_layout_or_nonfinite_estimates_fail(self):
        for boxes in (np.ones((1, 5)), np.array([[10., 10., 0., 0.]]),
                      np.array([[0., 0., np.nan, 10.]])):
            with self.subTest(boxes=boxes), self.assertRaises(ValueError):
                extractor.frame_pose(self.model(boxes=boxes), np.zeros((100, 400, 3)))
        for points, scores in ((np.zeros((1, 132, 2)), np.ones((1, 133))),
                               (np.zeros((1, 133, 2)), np.ones((1, 132))),
                               (np.full((1, 133, 2), np.nan), np.ones((1, 133)))):
            model = self.model()
            model.pose_model.return_value = points, scores
            with self.assertRaisesRegex(ValueError, "Pose output"):
                extractor.frame_pose(model, np.zeros((100, 400, 3)))

    def test_xy_conversion_preserves_raw_and_uses_no_confidence_threshold(self):
        values = np.full((3, 133, 3), .2, dtype=np.float32)
        values[1] = np.nan
        values[2, :, 2] = 0.
        before = values.copy()
        xy = extractor.recognizer_xy(values)
        self.assertEqual(xy.shape, (3, 133, 2))
        self.assertTrue(np.isfinite(xy).all())
        np.testing.assert_array_equal(xy[1], 0.)
        np.testing.assert_array_equal(xy[2], values[2, :, :2])
        np.testing.assert_array_equal(values, before)

    def test_partial_nan_infinite_or_wrong_layout_conversion_fails(self):
        for value in (np.zeros((0, 133, 3)), np.zeros((3, 543, 4)), np.zeros((3, 133, 2))):
            with self.subTest(shape=value.shape), self.assertRaises(ValueError):
                extractor.recognizer_xy(value)
        for invalid in (np.nan, np.inf):
            values = np.ones((2, 133, 3))
            values[0, 0, 0] = invalid
            with self.assertRaises(ValueError):
                extractor.recognizer_xy(values)

    def test_layout_regions_cover_133_disjoint_points_with_anatomical_hands(self):
        regions = {name: set(range(a, b)) for name, (a, b) in extractor.REGIONS.items()}
        self.assertEqual(set.union(*regions.values()), set(range(133)))
        self.assertEqual(sum(map(len, regions.values())), 133)
        self.assertEqual([len(regions[name]) for name in ("body", "face", "left_hand", "right_hand")],
                         [23, 68, 21, 21])
        self.assertEqual(min(regions["left_hand"]), 91)
        self.assertEqual(min(regions["right_hand"]), 112)

    def test_decoder_releases_capture_and_rejects_truncated_clips(self):
        frames = [np.zeros((100, 400, 3), dtype=np.uint8) for _ in range(3)]

        class Capture:
            def __init__(self, declared=3):
                self.index, self.declared, self.released = 0, declared, False
            def isOpened(self):
                return True
            def get(self, key):
                return self.declared if key == extractor.cv2.CAP_PROP_FRAME_COUNT else 25.
            def read(self):
                if self.index == len(frames):
                    return False, None
                self.index += 1
                return True, frames[self.index - 1]
            def release(self):
                self.released = True

        capture = Capture()
        model = self.model()
        model.det_model.side_effect = [np.empty((0, 4)), np.array([[0., 0., 400., 100.]]), np.empty((0, 4))]
        with patch.object(extractor.cv2, "VideoCapture", return_value=capture):
            values, info = extractor.extract(model, "synthetic", return_metadata=True)
        self.assertTrue(capture.released)
        self.assertEqual(values.shape, (3, 133, 3))
        self.assertEqual(info["person_counts"], [0, 1, 0])
        self.assertEqual(info["selected_person_indices"], [None, 0, None])
        self.assertEqual(info["missing_frames"], 2)
        self.assertEqual(info["fps"], 25.)
        capture = Capture(declared=4)
        with patch.object(extractor.cv2, "VideoCapture", return_value=capture), \
                self.assertRaisesRegex(RuntimeError, "video header"):
            extractor.extract(self.model(), "synthetic")
        self.assertTrue(capture.released)


class SessionEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="asl_rtmw_sessions_")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.created = []

    def modules(self, cuda=True, constructor_failure=False):
        created, root = self.created, self.root

        class Session:
            def __init__(self, *args, **kwargs):
                self.options, self.fallback_disabled = kwargs["sess_options"], False
                created.append(self)
            def get_providers(self):
                return ["CUDAExecutionProvider", "CPUExecutionProvider"] if cuda else ["CPUExecutionProvider"]
            def get_inputs(self):
                return [SimpleNamespace(shape=[1, 3, 384, 288])]
            def disable_fallback(self):
                self.fallback_disabled = True
            def end_profiling(self):
                path = Path(self.options.profile_file_prefix + ".json")
                path.write_text(json.dumps([{"cat": "Node", "args": {"provider": self.get_providers()[0]}}]))
                return str(path)

        ort = SimpleNamespace(InferenceSession=Session, SessionOptions=SimpleNamespace, preload_dlls=Mock())

        class Wholebody:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.det_model = SimpleNamespace(session=ort.InferenceSession(providers=["CUDAExecutionProvider"]),
                                                 inference=Mock())
                if constructor_failure:
                    raise RuntimeError("construction failed")
                self.pose_model = SimpleNamespace(session=ort.InferenceSession(providers=["CUDAExecutionProvider"]),
                                                  inference=Mock())

        return ort, SimpleNamespace(Wholebody=Wholebody), Session

    def test_thread_injection_is_local_and_both_sessions_have_evidence(self):
        ort, library, original = self.modules()
        with patch.dict(sys.modules, {"onnxruntime": ort, "rtmlib": library}):
            model, evidence = extractor.create_model("det", "pose", threads=2,
                                                      profile_dir=self.root / "profiles")
        self.assertIs(ort.InferenceSession, original)
        self.assertFalse(model.kwargs["to_openpose"])
        self.assertEqual(model.kwargs["pose_input_size"], (288, 384))
        self.assertEqual(set(evidence), {"det", "pose"})
        self.assertEqual(len(self.created), 2)
        for session in self.created:
            self.assertEqual(session.options.intra_op_num_threads, 2)
            self.assertEqual(session.options.inter_op_num_threads, 1)
            self.assertTrue(session.fallback_disabled)
        for info in evidence.values():
            self.assertEqual(info["warmup_profile"]["node_events_by_provider"], {"CUDAExecutionProvider": 1})
        self.assertEqual(model.det_model.inference.call_args[0][0].shape, (640, 640, 3))
        self.assertEqual(model.pose_model.inference.call_args[0][0].shape, (384, 288, 3))

    def test_failed_cuda_session_cannot_be_hidden_by_available_provider_list(self):
        ort, library, original = self.modules(cuda=False)
        ort.get_available_providers = lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]
        with patch.dict(sys.modules, {"onnxruntime": ort, "rtmlib": library}), \
                self.assertRaisesRegex(RuntimeError, "fell back to CPU"):
            extractor.create_model("det", "pose")
        self.assertIs(ort.InferenceSession, original)

    def test_constructor_failure_also_restores_session_class(self):
        ort, library, original = self.modules(constructor_failure=True)
        with patch.dict(sys.modules, {"onnxruntime": ort, "rtmlib": library}), \
                self.assertRaisesRegex(RuntimeError, "construction failed"):
            extractor.create_model("det", "pose")
        self.assertIs(ort.InferenceSession, original)

    def test_profile_must_show_actual_cuda_node_execution(self):
        path = self.root / "profile.json"
        path.write_text(json.dumps([{"cat": "Node", "args": {"provider": "CPUExecutionProvider"}},
                                   {"cat": "Session", "args": {"provider": "CUDAExecutionProvider"}}]))
        with self.assertRaisesRegex(RuntimeError, "no CUDA node"):
            extractor.profile_evidence(path, require_cuda=True)
        self.assertEqual(extractor.profile_evidence(path, False)["node_events_by_provider"],
                         {"CPUExecutionProvider": 1})

    def test_cpu_is_supported_but_bad_thread_counts_are_rejected(self):
        ort, library, _ = self.modules(cuda=False)
        with patch.dict(sys.modules, {"onnxruntime": ort, "rtmlib": library}):
            _, evidence = extractor.create_model("det", "pose", device="cpu")
            self.assertEqual(evidence["det"]["providers"], ["CPUExecutionProvider"])
            for threads in (0, -1, True):
                with self.subTest(threads=threads), self.assertRaises(ValueError):
                    extractor.create_model("det", "pose", device="cpu", threads=threads)


if __name__ == "__main__":
    unittest.main()
