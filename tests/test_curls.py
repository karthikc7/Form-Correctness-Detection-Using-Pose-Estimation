"""Exercise the real geometry and video pipeline without downloading weights."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from main_bicep_curl import analyse_bicep_curl_video
from pose_utils import ArmPose, BicepCurlEvaluator, slice_arm_pose


OPEN = ArmPose((100, 50), (100, 100), (100, 150), (100, 200))
BENT = ArmPose((100, 50), (100, 100), (125, 60), (100, 200))


class CurlTests(unittest.TestCase):
    def test_full_cycle_counts_once(self):
        arm = BicepCurlEvaluator()
        for pose, expected in [(OPEN, 0), (BENT, 0), (OPEN, 1), (OPEN, 1)]:
            for _ in range(10):
                result = arm.step(pose)
            self.assertEqual(result["rep_count"], expected)
        self.assertEqual(arm.step(None)["rep_count"], 1)

    def test_partial_motion(self):
        arm = BicepCurlEvaluator(smoothing=1)
        halfway = ArmPose(OPEN.shoulder, OPEN.elbow, (150, 100), OPEN.hip)
        for pose in [OPEN, halfway, OPEN]:
            self.assertEqual(arm.step(pose)["rep_count"], 0)

    def test_missing_wrist_only_affects_one_side(self):
        points = np.ones((17, 2))
        for value in (0, np.nan, np.inf):
            with self.subTest(value=value):
                points[9] = value
                self.assertIsNone(slice_arm_pose(points, "left"))
                self.assertIsNotNone(slice_arm_pose(points, "right"))

    def test_degenerate_joint(self):
        arm = ArmPose(OPEN.elbow, OPEN.elbow, OPEN.wrist, OPEN.hip)
        result = BicepCurlEvaluator().step(arm)
        self.assertIsNone(result["elbow_angle"])
        self.assertFalse(result["good_form"])

    def test_video_and_csv_without_detections(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = str(root / "input.mp4")
            output = str(root / "out" / "video.mp4")
            metrics = root / "metrics" / "frames.csv"
            writer = cv2.VideoWriter(source, cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 480))
            self.assertTrue(writer.isOpened())
            for _ in range(3):
                writer.write(np.zeros((480, 640, 3), dtype=np.uint8))
            writer.release()
            package = Mock()
            package.YOLO.return_value.return_value = []
            with patch.dict(sys.modules, {"ultralytics": package}):
                analyse_bicep_curl_video(source, output, str(metrics))
            data = pd.read_csv(metrics)
            self.assertEqual(data.frame_idx.tolist(), [0, 1, 2])
            self.assertEqual(data.time_sec.tolist(), [0, 0.1, 0.2])
            for side in ("left", "right"):
                self.assertTrue((data[side + "_rep_count"] == 0).all())
                self.assertTrue(data[side + "_elbow_angle"].isna().all())
            video = cv2.VideoCapture(output)
            try:
                self.assertTrue(video.read()[0])
            finally:
                video.release()
