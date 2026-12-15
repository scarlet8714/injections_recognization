"""Static flat-lay platform acquisition strategy (YOLO11n + fast-autofocus)."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from src.core.models import BottleView
from src.core.paths import DEFAULT_YOLO_CHECKPOINT, MODELS_DIR, RUNS_DIR
from src.hardware.camera import UsbCamera
from src.hardware.focus import DirectShowFocusController, FocusController
from src.strategies.acquisition.base import AcquisitionStrategy
from src.strategies.acquisition.focus_scan import (
    Box,
    FocusScanConfig,
    assess_focus_quality,
    capture_settled,
    scan_bottles,
)


@dataclass(frozen=True)
class DetectorConfig:
    """Centralized YOLO detection parameters and IoMin ablation toggle."""

    model_path: Path = DEFAULT_YOLO_CHECKPOINT
    imgsz: int = 640
    confidence: float = 0.40
    iou: float = 0.45
    device: str = "auto"  # auto | cpu | 0
    enable_iomin_suppression: bool = True  # Ablation toggle: drop partial duplicate boxes
    containment_threshold: float = 0.60  # Intersection / min(area_a, area_b) cutoff

    def to_dict(self) -> dict:
        data = asdict(self)
        data["model_path"] = str(self.model_path)
        return data


def suppress_overlapping_detections(
    detections: list[dict],
    containment_threshold: float = 0.60,
) -> list[dict]:
    """Drop lower-confidence partial/shifted duplicates mostly overlapping a kept bottle box."""
    kept: list[dict] = []
    for candidate in sorted(detections, key=lambda item: item["confidence"], reverse=True):
        cx1, cy1, cx2, cy2 = candidate["box"]
        c_area = (cx2 - cx1) * (cy2 - cy1)
        duplicate = False
        for existing in kept:
            ex1, ey1, ex2, ey2 = existing["box"]
            ix1, iy1 = max(cx1, ex1), max(cy1, ey1)
            ix2, iy2 = min(cx2, ex2), min(cy2, ey2)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                e_area = (ex2 - ex1) * (ey2 - ey1)
                if inter / min(c_area, e_area) >= containment_threshold:
                    duplicate = True
                    break
        if not duplicate:
            kept.append(candidate)
    kept.sort(key=lambda item: (item["box"][0], item["box"][1]))
    return kept


def resolve_torch_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    import torch

    return "0" if torch.cuda.is_available() else "cpu"


class BottleDetector:
    """Warm reusable YOLO11n bottle detector with automatic GPU/CPU selection."""

    def __init__(self, config: DetectorConfig | None = None):
        self.config = config or DetectorConfig()
        model_path = Path(self.config.model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"Bottle detector checkpoint not found: {model_path}")
        cfg_dir = Path(os.environ.setdefault("YOLO_CONFIG_DIR", str(MODELS_DIR / "ultralytics")))
        (cfg_dir / "Ultralytics").mkdir(parents=True, exist_ok=True)
        self.device = resolve_torch_device(self.config.device)
        from ultralytics import YOLO

        self._model = YOLO(str(model_path.resolve()))

    def detect(self, frame: np.ndarray) -> tuple[list[Box], list[dict]]:
        prediction = self._model(
            frame,
            imgsz=self.config.imgsz,
            conf=self.config.confidence,
            iou=self.config.iou,
            device=self.device,
            verbose=False,
        )[0]
        height, width = frame.shape[:2]
        detections: list[dict] = []
        for det in prediction.boxes:
            raw = det.xyxy[0].cpu().numpy()
            x1, y1 = max(0, int(np.floor(raw[0]))), max(0, int(np.floor(raw[1])))
            x2, y2 = min(width, int(np.ceil(raw[2]))), min(height, int(np.ceil(raw[3])))
            if x2 <= x1 or y2 <= y1:
                continue
            class_id = int(det.cls[0])
            detections.append({
                "box": [x1, y1, x2, y2],
                "class_id": class_id,
                "class_name": str(self._model.names[class_id]),
                "confidence": float(det.conf[0]),
            })
        if self.config.enable_iomin_suppression:
            detections = suppress_overlapping_detections(detections, self.config.containment_threshold)
        else:
            detections.sort(key=lambda item: (item["box"][0], item["box"][1]))
        return [tuple(item["box"]) for item in detections], detections


def load_views_from_scan(scan_path: Path) -> list[BottleView]:
    """Load BottleViews from a saved focus_scan.json directory (for offline experiments)."""
    scan_json = scan_path / "focus_scan.json" if scan_path.is_dir() else scan_path
    scan = json.loads(scan_json.read_text(encoding="utf-8"))
    if scan["status"] != "completed" or not scan.get("restored"):
        raise ValueError(f"Expected a completed focus scan with restored camera state: {scan_json}")

    views: list[BottleView] = []
    for item in scan["rois"]:
        quality = assess_focus_quality(scan, item)
        views.append(
            BottleView(
                bottle_id=int(item["id"]),
                box=tuple(item["box"]),  # type: ignore[arg-type]
                image_path=str((scan_json.parent / item["image"]).resolve()),
                focus_status=quality["status"],
                focus_reasons=quality["reasons"],
                best_focus=item.get("best_focus"),
                laplacian_variance=item.get("laplacian_variance"),
                tenengrad=item.get("tenengrad"),
                view_index=0,
            )
        )
    return views


class StaticPlatformAcquisition(AcquisitionStrategy):
    """Single top-down flat-lay capture using YOLO11n localization + per-bottle fast focus."""

    name = "static_platform"

    def __init__(
        self,
        camera: UsbCamera,
        focus_controller: FocusController,
        detector: BottleDetector,
        focus_config: FocusScanConfig | None = None,
    ):
        self.camera = camera
        self.focus_controller = focus_controller
        self.detector = detector
        self.focus_config = focus_config or FocusScanConfig()
        self.last_scan_path: Path | None = None

    def capture(self, expected: int, output_dir: Path = RUNS_DIR) -> list[BottleView]:
        frame = self.camera.read()
        deadline = time.monotonic() + 8.0
        while frame is None:
            if time.monotonic() > deadline:
                raise RuntimeError("No camera frame available for bottle detection.")
            frame = self.camera.read()
        frame = capture_settled(self.camera, frame.shape, 0.5, 2, 1, None, {})[0]
        boxes, detections = self.detector.detect(frame)
        scan_path = scan_bottles(
            self.camera,
            self.focus_controller,
            boxes,
            expected=expected,
            result_dir=output_dir,
            cfg=self.focus_config,
            frame_shape=frame.shape,
            roi_source="yolo",
            detections=detections,
            detector_meta=self.detector.config.to_dict(),
            reference_frame=frame,
        )
        self.last_scan_path = scan_path
        return load_views_from_scan(scan_path)
