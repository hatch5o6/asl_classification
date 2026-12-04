"""Independent array-convention checks, without models, real videos or GPUs."""

import copy
import importlib.util
from pathlib import Path
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("rtmw_quality_audit", ROOT / "scripts/audit_rtmw_quality.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class RTMWQualityAuditTests(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((3, 133, 3), .5, dtype=np.float32)
        self.xy = self.raw[:, :, :2].copy()
        self.record = {"frames": 3, "decoded_frames": 3, "person_counts": [1, 2, 1],
                       "selected_person_indices": [0, 1, 0],
                       "selected_boxes_xyxy": [[0., 0., 10., 10.]] * 3,
                       "missing_frames": 0, "multi_person_frames": 1, "height_width": [10, 10]}

    def inspect(self):
        return audit.inspect_arrays(self.raw, self.xy, (3, 543, 4), self.record)

    def test_finite_raw_xy_and_person_metadata_are_consistent_without_mutation(self):
        raw, xy, record = self.raw.copy(), self.xy.copy(), copy.deepcopy(self.record)
        result = self.inspect()
        self.assertEqual(result["finite_frames"], 3)
        self.assertEqual(result["multi_person_indices"], [1])
        np.testing.assert_array_equal(raw, self.raw)
        np.testing.assert_array_equal(xy, self.xy)
        self.assertEqual(record, self.record)

    def test_missing_raw_is_nan_but_recognizer_xy_must_be_zero(self):
        self.raw[0] = np.nan
        self.xy[0] = 0
        self.record["person_counts"][0] = 0
        self.record["selected_person_indices"][0] = None
        self.record["selected_boxes_xyxy"][0] = None
        self.record["missing_frames"] = 1
        self.assertEqual(self.inspect()["missing_frames"], 1)
        self.xy[0, 1, 0] = .1
        with self.assertRaisesRegex(ValueError, "zero missingness"):
            self.inspect()

    def test_partial_nonfinite_and_changed_coordinate_are_rejected(self):
        self.raw[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Partial-nonfinite"):
            self.inspect()
        self.raw[0, 0, 0] = .5
        self.xy[0, 0, 0] = .6
        with self.assertRaisesRegex(ValueError, "preserve raw coordinates"):
            self.inspect()

    def test_layout_dtype_and_frame_mismatch_are_rejected(self):
        for raw, xy, shape in ((self.raw[:, :132], self.xy, (3, 543, 4)),
                               (self.raw.astype(np.float64), self.xy, (3, 543, 4)),
                               (self.raw, self.xy, (2, 543, 4))):
            with self.assertRaisesRegex(ValueError, "dtype/layout/frame"):
                audit.inspect_arrays(raw, xy, shape, self.record)

    def test_invalid_selected_person_and_aggregate_counts_are_rejected(self):
        self.record["selected_person_indices"][1] = 2
        with self.assertRaisesRegex(ValueError, "person/box"):
            self.inspect()
        self.record["selected_person_indices"][1] = 1
        self.record["multi_person_frames"] = 0
        with self.assertRaisesRegex(ValueError, "Aggregate person"):
            self.inspect()

    def test_outside_coordinates_and_unbounded_confidence_are_recorded_not_clipped(self):
        self.raw[0, 91, 0] = self.xy[0, 91, 0] = 1.2
        self.raw[0, 0, 2] = -.3
        result = self.inspect()
        self.assertEqual(result["out_of_image_point_frames"]["left_hand"], 1)
        self.assertLess(result["confidence_min_max"][0], 0)

    def test_preview_includes_endpoints_midpoint_and_all_multi_person_frames(self):
        self.assertEqual(audit.preview_indices(6, [1, 2, 1, 1, 2, 1]), [0, 1, 3, 4, 5])
        self.assertEqual(audit.preview_indices(1, [1]), [0])

    def test_overlay_does_not_change_source_and_checks_decoder_dimensions(self):
        image = np.zeros((10, 10, 3), dtype=np.uint8)
        before = image.copy()
        panel = audit.panel(image, self.raw, self.record, 0, "synthetic")
        self.assertEqual(panel.shape, (290, 320, 3))
        np.testing.assert_array_equal(image, before)
        with self.assertRaisesRegex(ValueError, "dimensions differ"):
            audit.panel(np.zeros((12, 10, 3), dtype=np.uint8), self.raw, self.record, 0, "bad")


if __name__ == "__main__":
    unittest.main()
