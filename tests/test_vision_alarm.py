"""Offline unit tests for industrial-vision-yolo-alarm."""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import time
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from vision_alarm.alarm.serial_alarm import SerialAlarmController
from vision_alarm.camera.hk_camera import HKCamera
from vision_alarm.camera.mock_camera import MockCamera
from vision_alarm.detector.convert_dataset import read_annotations
from vision_alarm.detector.yolo_detector import MockDetector
from vision_alarm.pipeline.runner import FramePacket, LatestFrameBuffer, run_pipeline


class TestVisionAlarm(unittest.TestCase):
    def test_serial_alarm_sliding_window_and_cooldown(self):
        alarm = SerialAlarmController(window_size=3, min_hits=2, cooldown_sec=2.0, dry_run=True)
        # Single flicker should NOT trigger
        self.assertFalse(alarm.update(True, now=1.0))
        self.assertFalse(alarm.update(False, now=1.1))
        # Second hit within window triggers
        self.assertTrue(alarm.update(True, now=1.2))
        # Within cooldown period (2.0s) should NOT re-trigger
        self.assertFalse(alarm.update(True, now=2.0))
        # After cooldown expires, re-triggers
        self.assertTrue(alarm.update(True, now=3.5))
        self.assertEqual(len(alarm.trigger_history), 2)

    def test_latest_frame_buffer_overwrites_stale_frame(self):
        buf = LatestFrameBuffer()
        buf.put(FramePacket(frame="old", captured_at=1.0))
        buf.put(FramePacket(frame="new", captured_at=2.0))
        self.assertEqual(buf.dropped_count, 1)
        pkt = buf.get(timeout=0.1)
        self.assertIsNotNone(pkt)
        self.assertEqual(pkt.frame, "new")

    def test_read_annotations_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = pathlib.Path(tmp)
            img = tmp_dir / "frame_001.jpg"
            ann = tmp_dir / "frame_001.json"
            ann.write_text(
                json.dumps(
                    {
                        "imageWidth": 1000,
                        "imageHeight": 500,
                        "imagePath": "frame_001.jpg",
                        "shapes": [
                            {"label": "坑槽", "shape_type": "rectangle", "points": [[100, 100], [300, 200]]},
                            {"label": "裂纹", "shape_type": "rectangle", "points": [[50, 50], [50, 120]]},
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            boxes, dropped, clipped = read_annotations(img, ann)
            self.assertEqual(len(boxes), 1)
            self.assertEqual(len(dropped), 1)
            self.assertEqual(clipped, 0)
            self.assertAlmostEqual(boxes[0][1], 0.2)

    def test_mock_dual_thread_pipeline(self):
        cam = MockCamera(fps=60.0)
        det = MockDetector()
        alarm = SerialAlarmController(window_size=3, min_hits=2, cooldown_sec=1.0, dry_run=True)
        try:
            summary = run_pipeline(cam, det, alarm, max_frames=10)
            self.assertEqual(summary["captured"], 10)
            self.assertGreaterEqual(summary["processed"], 1)
            self.assertEqual(summary["alarms_triggered"], 1)
        finally:
            cam.close()
            alarm.close()

    def test_hk_camera_exposes_callback_and_active_modes(self):
        self.assertTrue(callable(getattr(HKCamera, "register_image_callback", None)))
        self.assertTrue(callable(getattr(HKCamera, "get_frame_bgr", None)))
        self.assertTrue(callable(getattr(HKCamera, "_decode_frame_bgr", None)))


if __name__ == "__main__":
    unittest.main()
