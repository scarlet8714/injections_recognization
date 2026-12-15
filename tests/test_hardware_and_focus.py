"""Offline unit tests for camera rotation, IoMin suppression, and focus scanning."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src.hardware.camera import UsbCamera, rotate_frame
from src.hardware.focus import DirectShowFocusController, FocusRange
from src.strategies.acquisition.focus_scan import (
    FocusScanConfig,
    ScanCancelled,
    evaluate_rois,
    focus_scores,
    scan_bottles,
)
from src.strategies.acquisition.static_platform import suppress_overlapping_detections


class SimulatedCamera:
    def __init__(self):
        self.focus_range = FocusRange(10, 210, 2)
        self.state = {
            "minimum": 10, "maximum": 210, "step": 2, "value": 50,
            "flags": 1, "capabilities": 3, "name": "simulated camera",
        }
        self.restored = False
        self.focus_commands: list[int] = []

    def get(self):
        return self.state.copy()

    def set_manual(self, value: int):
        if not 10 <= value <= 210 or (value - 10) % 2:
            raise RuntimeError("Illegal focus step")
        self.focus_commands.append(value)
        self.state.update(value=value, flags=2)
        return self.get()

    def set_auto(self, _value: int):
        self.state.update(value=110, flags=1)
        return self.get()

    def restore(self, state: dict):
        self.state = state.copy()
        self.restored = True
        return self.get()

    def read(self):
        return np.full((100, 200, 3), self.state["value"], np.uint8)


PEAKS = [30, 74, 118, 162, 204]
BOXES = [(i * 40, 10, i * 40 + 30, 90) for i in range(5)]


def simulated_measure(frame, boxes, _region):
    box = boxes[0]
    target = PEAKS[box[0] // 40]
    score = float(50000 - (int(frame[0, 0, 0]) - target) ** 2)
    return [{"focus_box": list(box), "laplacian_variance": score, "tenengrad": score * 2}]


class CameraAndDetectorTests(unittest.TestCase):
    def test_rotate_frame_180_and_zero_identity(self):
        image = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
        self.assertIs(rotate_frame(image, 0), image)
        np.testing.assert_array_equal(rotate_frame(image, 180), cv2.rotate(image, cv2.ROTATE_180))

    def test_usb_camera_releases_on_open_failure_and_rotates(self):
        image = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
        with patch("src.hardware.camera.cv2.VideoCapture") as vc:
            cap = vc.return_value
            cap.isOpened.return_value = False
            with self.assertRaisesRegex(RuntimeError, "USB camera index 2"):
                UsbCamera(2)
            cap.release.assert_called_once()

        with patch("src.hardware.camera.cv2.VideoCapture") as vc:
            cap = vc.return_value
            cap.isOpened.return_value = True
            cap.get.return_value = 1000
            cap.read.return_value = (True, image)
            with UsbCamera(0, rotate=180) as cam:
                np.testing.assert_array_equal(cam.read(), cv2.rotate(image, cv2.ROTATE_180))
            cap.release.assert_called_once()

    def test_blur_decreases_both_focus_metrics(self):
        image = np.full((200, 400, 3), 240, np.uint8)
        cv2.putText(image, "Focus 123", (15, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 0), 2)
        sharp = focus_scores(image)
        blurred = focus_scores(cv2.GaussianBlur(image, (15, 15), 3))
        for metric in sharp:
            self.assertGreater(sharp[metric], blurred[metric] * 2)

    def test_iomin_suppresses_partial_overlapping_duplicate_box(self):
        detections = [
            {"box": [1496, 177, 1782, 751], "confidence": 0.987},
            {"box": [1528, 10, 1777, 528], "confidence": 0.506},
            {"box": [1026, 193, 1322, 772], "confidence": 0.995},
        ]
        filtered = suppress_overlapping_detections(detections, containment_threshold=0.60)
        self.assertEqual([d["box"] for d in filtered], [[1026, 193, 1322, 772], [1496, 177, 1782, 751]])


class FocusScanTests(unittest.TestCase):
    def test_shared_sweep_finds_five_distinct_planes_and_restores(self):
        camera = SimulatedCamera()
        initial = camera.get()
        cfg = FocusScanConfig(focus_search="full", focus_settle=0.0)
        with tempfile.TemporaryDirectory() as tmp:
            report_path = scan_bottles(
                camera, camera, BOXES, expected=5, result_dir=Path(tmp),
                cfg=cfg, frame_shape=(100, 200, 3), measure_fn=simulated_measure,
            )
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "completed")
            self.assertEqual([item["best_focus"] for item in report["rois"]], PEAKS)
            self.assertTrue(report["restored"])
            self.assertEqual(camera.get(), initial)

    def test_fast_autofocus_saves_best_frame_without_verification_move(self):
        camera = SimulatedCamera()
        initial = camera.get()
        cfg = FocusScanConfig(focus_search="fast-autofocus", focus_settle=0.0)
        with tempfile.TemporaryDirectory() as tmp, patch(
            "src.strategies.acquisition.focus_scan.AUTOFOCUS_WAIT_SECONDS", 0.0
        ):
            report_path = scan_bottles(
                camera, camera, BOXES[1:4], expected=3, result_dir=Path(tmp),
                cfg=cfg, frame_shape=(100, 200, 3), measure_fn=simulated_measure,
            )
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(camera.focus_commands, [110, 38, 56, 74, 92, 128, 146, 164, 182])
            self.assertEqual(report["search"]["verification_focus_commands"], 0)
            self.assertEqual([item["best_focus"] for item in report["rois"]], [74, 110, 164])
        self.assertEqual(camera.get(), initial)

    def test_cancellation_and_error_always_restore_focus(self):
        camera = SimulatedCamera()
        initial = camera.get()
        cfg = FocusScanConfig(focus_search="full", focus_settle=0.0)

        def cancel(_frame, _info):
            raise ScanCancelled("cancelled")

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ScanCancelled):
                scan_bottles(
                    camera, camera, BOXES, expected=5, result_dir=Path(tmp),
                    cfg=cfg, frame_shape=(100, 200, 3), measure_fn=simulated_measure, progress=cancel,
                )
            self.assertEqual(camera.get(), initial)

        camera2 = SimulatedCamera()
        with tempfile.TemporaryDirectory() as tmp, patch.object(camera2, "read", side_effect=RuntimeError("unplugged")):
            with self.assertRaisesRegex(RuntimeError, "unplugged"):
                scan_bottles(
                    camera2, camera2, BOXES, expected=5, result_dir=Path(tmp),
                    cfg=cfg, frame_shape=(100, 200, 3), measure_fn=simulated_measure,
                )
            self.assertTrue(camera2.restored)
            self.assertEqual(camera2.get(), initial)

    def test_readback_mismatch_rejected(self):
        controller = DirectShowFocusController.__new__(DirectShowFocusController)
        with patch.object(controller, "_request", return_value={"value": 50, "flags": 1}):
            with self.assertRaisesRegex(RuntimeError, "readback mismatch"):
                controller.set_manual(100)

    def test_unstable_roi_retried_independently(self):
        camera = SimulatedCamera()
        scores = {BOXES[0]: iter([101, 99, 100]), BOXES[1]: iter([10, 500, 20, 190, 200, 210])}
        cfg = FocusScanConfig(focus_search="full", focus_settle=0.0, focus_retries=2)

        def measure(_frame, boxes, _region):
            return [{"laplacian_variance": next(scores[boxes[0]])}]

        outcomes = evaluate_rois(camera, (100, 200, 3), BOXES[:2], cfg, measure, None, {})
        self.assertEqual([(score, retries, stable) for _, _, score, _, retries, stable in outcomes],
                         [(100.0, 0, True), (200.0, 1, True)])

    def test_wrong_bottle_count_does_not_touch_focus(self):
        camera = SimulatedCamera()
        initial = camera.get()
        cfg = FocusScanConfig(focus_search="full", focus_settle=0.0)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "requires 5 verified ROIs"):
                scan_bottles(
                    camera, camera, BOXES[:4], expected=5, result_dir=Path(tmp),
                    cfg=cfg, frame_shape=(100, 200, 3), measure_fn=simulated_measure,
                )
            self.assertEqual(list(Path(tmp).iterdir()), [])
            self.assertEqual(camera.get(), initial)


if __name__ == "__main__":
    unittest.main()
