"""Local loopback HTTP API server bridging the Tauri/React workbench to `src/core/`.

Uses Python's stdlib ThreadingHTTPServer (zero extra dependencies) and keeps
YOLO11n + PP-OCRv6 + DrugCatalog warm in a single process (strictly loading
PyTorch before Paddle on Windows per AGENTS.md).

Includes `LiveCameraManager` to share a single exclusive USB DirectShow camera
handle safely between live MJPEG preview (`GET /api/camera/stream`) and
high-resolution focus capture / bottle scanning without device contention.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import parse_qs, unquote, urlsplit

import cv2
import numpy as np

from src.core.catalog.catalog import DrugCatalog
from src.core.mock_his import MockPatientDatabase, seed_mock_patients_db
from src.core.models import BottleEvidence, BottleView, ExpectedManifest, ReconciliationResult
from src.core.ocr.engine import PPOCRv6Engine
from src.core.paths import (
    AUDIT_DB_PATH,
    DATABASE_PATH,
    DEFAULT_YOLO_CHECKPOINT,
    MOCK_PATIENTS_DB_PATH,
    RUNS_DIR,
)
from src.core.reconciliation import (
    ImmutableAuditStore,
    evidences_from_dict,
    manifest_from_dict,
    reconcile,
)
from src.core.return_form.parser import ReturnFormParser
from src.hardware.camera import UsbCamera, save_image
from src.hardware.focus import DirectShowFocusController
from src.strategies.acquisition.focus_scan import (
    FocusScanConfig,
    capture_settled,
    focus_scores,
    scan_bottles,
)
from src.strategies.acquisition.static_platform import (
    BottleDetector,
    DetectorConfig,
    load_views_from_scan,
)
from src.strategies.recognition.ocr_only import OcrOnlyRecognition

ALLOWED_ORIGINS = {
    "http://localhost:1420",
    "http://127.0.0.1:1420",
    "http://tauri.localhost",
    "https://tauri.localhost",
    "tauri://localhost",
}


class LiveCameraManager:
    """Thread-safe shared USB camera owner for MJPEG preview and exclusive capture/focus."""

    def __init__(
        self,
        camera_index: int = 0,
        rotate: int = 180,
        *,
        preview_width: int = 960,
        jpeg_quality: int = 78,
        camera_factory: Callable[[], Any] | None = None,
    ):
        self.camera_index = camera_index
        self.rotate = rotate
        self.preview_width = preview_width
        self.jpeg_quality = jpeg_quality
        self._camera_factory = camera_factory or (
            lambda: UsbCamera(self.camera_index, width=1920, height=1080, rotate=self.rotate)
        )

        self._state_lock = threading.Lock()
        self._cam_lock = threading.Lock()
        self._camera: Any | None = None
        self._active_viewers = 0
        self._exclusive_busy = False
        self._last_jpeg: bytes | None = None
        self._last_jpeg_ts = 0.0

    def _ensure_open_locked(self) -> Any:
        if self._camera is None:
            self._camera = self._camera_factory()
        return self._camera

    def _close_if_idle(self) -> None:
        with self._state_lock:
            should_close = self._active_viewers == 0 and not self._exclusive_busy
        if not should_close:
            return
        with self._cam_lock:
            with self._state_lock:
                if self._active_viewers == 0 and not self._exclusive_busy and self._camera is not None:
                    try:
                        self._camera.close()
                    finally:
                        self._camera = None

    @contextmanager
    def acquire_exclusive(self) -> Iterator[Any]:
        """Pause live preview readers and yield the single open camera handle."""
        with self._state_lock:
            self._exclusive_busy = True
        try:
            with self._cam_lock:
                cam = self._ensure_open_locked()
                yield cam
        finally:
            with self._state_lock:
                self._exclusive_busy = False
            self._close_if_idle()

    def register_viewer(self) -> None:
        with self._state_lock:
            self._active_viewers += 1

    def unregister_viewer(self) -> None:
        with self._state_lock:
            self._active_viewers = max(0, self._active_viewers - 1)
        self._close_if_idle()

    def next_preview_jpeg(self) -> bytes | None:
        """Return a fresh preview JPEG (or the last cached frame while exclusive capture runs)."""
        now = time.monotonic()
        with self._state_lock:
            if self._exclusive_busy:
                return self._last_jpeg
            if self._last_jpeg is not None and (now - self._last_jpeg_ts) < 0.045:
                return self._last_jpeg

        if not self._cam_lock.acquire(timeout=0.15):
            with self._state_lock:
                return self._last_jpeg
        try:
            with self._state_lock:
                if self._exclusive_busy:
                    return self._last_jpeg
            cam = self._ensure_open_locked()
            frame = cam.read()
            if frame is None:
                with self._state_lock:
                    return self._last_jpeg
            h, w = frame.shape[:2]
            if w > self.preview_width:
                scale = self.preview_width / float(w)
                frame = cv2.resize(
                    frame,
                    (self.preview_width, max(1, int(round(h * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
            ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
            if not ok:
                return None
            jpeg = encoded.tobytes()
            with self._state_lock:
                self._last_jpeg = jpeg
                self._last_jpeg_ts = time.monotonic()
            return jpeg
        finally:
            self._cam_lock.release()

    def close(self) -> None:
        with self._cam_lock:
            if self._camera is not None:
                try:
                    self._camera.close()
                finally:
                    self._camera = None


def serialize_manifest_for_ui(manifest: ExpectedManifest) -> dict[str, Any]:
    """Return UI-friendly ExpectedManifest while preserving lossless `raw_manifest`."""
    ui_items: list[dict[str, Any]] = []
    for it in manifest.items:
        resolved = (it.catalog or {}).get("resolved") or {}
        ui_items.append({
            "line": it.line,
            "drug_serial": int(resolved["drug_serial"]) if resolved.get("drug_serial") is not None else None,
            "code": resolved.get("code") or (it.drug_code.value if it.drug_code else None),
            "name": resolved.get("display_name") or (it.drug_name.value if it.drug_name else None),
            "chinese_name": resolved.get("chinese_name"),
            "unit": it.unit.value if it.unit else None,
            "dosage_forms": list(resolved.get("dosage_forms") or []),
            "declared_qty": it.declared_quantity.value if it.declared_quantity else None,
            "actual_qty": it.actual_quantity.value if it.actual_quantity else None,
            "review": list(it.review),
        })
    return {
        "source_file": str(manifest.source.get("file", "")),
        "layout_label": manifest.layout_label,
        "mrn": manifest.mrn.value if manifest.mrn else None,
        "issued_date": manifest.issued_date.value if manifest.issued_date else None,
        "form_number": manifest.form_number.value if manifest.form_number else None,
        "items": ui_items,
        "review": list(manifest.review),
        "requires_review": manifest.requires_review,
        "raw_manifest": manifest.to_dict(),
    }


def serialize_evidence_for_ui(ev: BottleEvidence) -> dict[str, Any]:
    """Return UI-friendly BottleEvidence while preserving lossless `raw_evidence`."""
    top = ev.candidates[0] if ev.candidates else {}
    return {
        "bottle_id": ev.bottle_id,
        "status": ev.status,
        "reason": ev.reason,
        "drug_serial": ev.resolved_serial,
        "code": top.get("drug_serial3"),
        "name": top.get("drug_serial2"),
        "chinese_name": top.get("drug_cht"),
        "raw_evidence": ev.to_dict(),
    }


def capture_sharp_form_frame(
    camera_manager: LiveCameraManager,
    *,
    camera_index: int = 0,
    output_dir: Path = RUNS_DIR,
) -> tuple[np.ndarray, Path, dict[str, Any]]:
    """Capture a sharp, settled return-form image using the shared camera & guaranteed focus restore."""
    run_dir = output_dir / datetime.now().strftime("form_live_%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=True)
    with camera_manager.acquire_exclusive() as cam, DirectShowFocusController(camera_index) as ctrl:
        initial = dict(ctrl.initial)
        try:
            ctrl.set_auto(initial["value"])
            t_end = time.monotonic() + 1.2
            frame = None
            while time.monotonic() < t_end:
                f = cam.read()
                if f is not None:
                    frame = f
            if frame is None:
                raise RuntimeError("No camera frame available for return form capture.")

            af_val = int(ctrl.get()["value"])
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = int(w * 0.15), int(h * 0.15), int(w * 0.85), int(h * 0.85)

            best_frame = frame.copy()
            best_score = focus_scores(frame[y1:y2, x1:x2])["laplacian_variance"]
            best_focus = af_val

            for delta in (-30, -15, 0, 15, 30):
                val = max(ctrl.focus_range.minimum, min(ctrl.focus_range.maximum, af_val + delta))
                ctrl.set_manual(val)
                time.sleep(0.18)
                f = None
                for _ in range(3):
                    f = cam.read()
                if f is None:
                    continue
                sc = focus_scores(f[y1:y2, x1:x2])["laplacian_variance"]
                if sc > best_score:
                    best_score = sc
                    best_frame = f.copy()
                    best_focus = val

            img_path = run_dir / "captured_form.png"
            save_image(img_path, best_frame)
            meta = {
                "best_focus": best_focus,
                "autofocus_readback": af_val,
                "laplacian_variance": round(best_score, 2),
                "image_path": str(img_path),
            }
            return best_frame, img_path, meta
        finally:
            ctrl.restore(initial)


def capture_live_bottles_autodetect(
    camera_manager: LiveCameraManager,
    detector: BottleDetector,
    *,
    camera_index: int = 0,
    focus_search: str = "fast-autofocus",
    output_dir: Path = RUNS_DIR,
) -> list[BottleView]:
    """Detect however many bottles are on the platform using the shared camera and run per-bottle focus."""
    with camera_manager.acquire_exclusive() as cam, DirectShowFocusController(camera_index) as ctrl:
        frame = cam.read()
        deadline = time.monotonic() + 8.0
        while frame is None:
            if time.monotonic() > deadline:
                raise RuntimeError("No camera frame available for bottle detection.")
            frame = cam.read()
        frame = capture_settled(cam, frame.shape, 0.5, 2, 1, None, {})[0]
        boxes, detections = detector.detect(frame)
        if not boxes:
            return []
        scan_path = scan_bottles(
            cam,
            ctrl,
            boxes,
            expected=len(boxes),
            result_dir=output_dir,
            cfg=FocusScanConfig(focus_search=focus_search),
            frame_shape=frame.shape,
            roi_source="yolo",
            detections=detections,
            detector_meta=detector.config.to_dict(),
            reference_frame=frame,
        )
        return load_views_from_scan(scan_path)


class WorkbenchService:
    """Stateful local service hosting warm models, shared camera hub, and immutable audit storage."""

    def __init__(
        self,
        *,
        catalog: DrugCatalog,
        patient_db: MockPatientDatabase,
        audit_store: ImmutableAuditStore,
        form_parser: ReturnFormParser,
        recognition: OcrOnlyRecognition,
        detector: BottleDetector | None = None,
        device_label: str = "auto",
        camera_index: int = 0,
        rotate: int = 180,
        focus_search: str = "fast-autofocus",
        output_dir: Path = RUNS_DIR,
        camera_manager: LiveCameraManager | None = None,
        form_capture_fn: Callable[[], tuple[np.ndarray, Path, dict[str, Any]]] | None = None,
        bottle_capture_fn: Callable[[], list[BottleView]] | None = None,
    ):
        self.catalog = catalog
        self.patient_db = patient_db
        self.audit_store = audit_store
        self.form_parser = form_parser
        self.recognition = recognition
        self.detector = detector
        self.device_label = device_label
        self.camera_index = camera_index
        self.rotate = rotate
        self.focus_search = focus_search
        self.output_dir = Path(output_dir)
        self.camera_manager = camera_manager or LiveCameraManager(camera_index=camera_index, rotate=rotate)
        self._form_capture_fn = form_capture_fn
        self._bottle_capture_fn = bottle_capture_fn
        self._hw_lock = threading.Lock()

    def close(self) -> None:
        self.camera_manager.close()

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "device": self.device_label,
            "camera_index": self.camera_index,
            "camera_rotate": self.rotate,
            "focus_search": self.focus_search,
            "live_preview_supported": True,
            "catalog_entries": len(self.catalog.drugs),
            "mock_patients": len(self.patient_db.list_patients()),
            "audit_records": len(self.audit_store.list_sign_offs(limit=1000)),
        }

    def lookup_patient(self, mrn: str | None) -> dict[str, Any] | None:
        rec = self.patient_db.lookup(mrn)
        return rec.to_dict() if rec else None

    def capture_and_parse_form(self) -> dict[str, Any]:
        with self._hw_lock:
            if self._form_capture_fn is not None:
                image, img_path, meta = self._form_capture_fn()
            else:
                image, img_path, meta = capture_sharp_form_frame(
                    self.camera_manager,
                    camera_index=self.camera_index,
                    output_dir=self.output_dir,
                )
            manifest = self.form_parser.parse(image, source_name=img_path.name, from_photo=True)
        payload = serialize_manifest_for_ui(manifest)
        payload["capture_meta"] = meta
        return payload

    def upload_and_parse_form(self, raw_bytes: bytes, filename: str = "uploaded_form.png") -> dict[str, Any]:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("無法解碼上傳的影像，請使用 JPG、PNG 或 WebP 格式。")
        with self._hw_lock:
            manifest = self.form_parser.parse(image, source_name=filename, from_photo=True)
        return serialize_manifest_for_ui(manifest)

    def scan_and_identify_bottles(self) -> list[dict[str, Any]]:
        with self._hw_lock:
            if self._bottle_capture_fn is not None:
                views = self._bottle_capture_fn()
            else:
                if self.detector is None:
                    raise RuntimeError("BottleDetector is not initialized.")
                views = capture_live_bottles_autodetect(
                    self.camera_manager,
                    self.detector,
                    camera_index=self.camera_index,
                    focus_search=self.focus_search,
                    output_dir=self.output_dir,
                )
            if not views:
                return []
            grouped: dict[int, list[BottleView]] = {}
            for v in views:
                grouped.setdefault(v.bottle_id, []).append(v)
            artifact_dir = self.output_dir / datetime.now().strftime("recognition_%Y%m%d_%H%M%S_%f")
            evidences: list[BottleEvidence] = []
            for _, b_views in sorted(grouped.items()):
                evidences.append(self.recognition.identify(b_views, self.catalog, artifact_dir=artifact_dir))
        return [serialize_evidence_for_ui(ev) for ev in evidences]

    def reconcile_payload(self, body: dict[str, Any]) -> dict[str, Any]:
        manifest_obj = body.get("manifest") or {}
        raw_manifest = manifest_obj.get("raw_manifest") or manifest_obj
        manifest = manifest_from_dict(raw_manifest)

        bottles_in = body.get("bottles") or []
        raw_evidences = [
            b["raw_evidence"] if isinstance(b, dict) and "raw_evidence" in b else b
            for b in bottles_in
        ]
        evidences = evidences_from_dict({"bottles": raw_evidences})
        result = reconcile(manifest, evidences, patient_db=self.patient_db)
        return result.to_dict()

    def sign_off_payload(self, body: dict[str, Any]) -> dict[str, Any]:
        raw_res = body.get("result")
        if not isinstance(raw_res, dict):
            raise ValueError("Missing reconciliation result for sign-off.")
        from src.core.models import ReconciliationItem

        items = [
            ReconciliationItem(
                line=int(i["line"]),
                drug_serial=i.get("drug_serial"),
                code=i.get("code"),
                name=i.get("name"),
                expected_qty=i.get("expected_qty"),
                observed_qty=int(i.get("observed_qty", 0)),
                status=str(i.get("status", "needs_review")),
                chinese_name=i.get("chinese_name"),
                unit=i.get("unit"),
                dosage_forms=list(i.get("dosage_forms") or []),
                matched_bottle_ids=list(i.get("matched_bottle_ids") or []),
                reasons=list(i.get("reasons") or []),
            )
            for i in raw_res.get("items") or []
        ]
        result = ReconciliationResult(
            mrn=raw_res.get("mrn"),
            form_number=raw_res.get("form_number"),
            items=items,
            wrong_medicines=list(raw_res.get("wrong_medicines") or []),
            unresolved_bottles=list(raw_res.get("unresolved_bottles") or []),
            requires_review=bool(raw_res.get("requires_review", False)),
            summary_status=str(raw_res.get("summary_status", "needs_review")),
            form_review=list(raw_res.get("form_review") or []),
            patient=raw_res.get("patient"),
        )
        operator = str(body.get("operator") or "操作員")
        note = str(body.get("note") or "")
        saved = self.audit_store.record_sign_off(result, operator=operator, note=note)
        return {**saved, "result": result.to_dict()}

    def list_sign_offs(self) -> list[dict[str, Any]]:
        return self.audit_store.list_sign_offs(limit=50)


class ApiHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        sys.stderr.write(f"[api] {self.address_string()} - {format % args}\n")

    def _cors_headers(self) -> None:
        origin = self.headers.get("Origin")
        if origin in ALLOWED_ORIGINS:
            self.send_header("Access-Control-Allow-Origin", origin)
        else:
            self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send_json(self, payload: Any, status: int = 200) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _serve_mjpeg_stream(self, service: WorkbenchService, max_frames: int | None = None) -> None:
        cam_mgr = service.camera_manager
        cam_mgr.register_viewer()
        try:
            self.send_response(200)
            self._cors_headers()
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.end_headers()

            sent = 0
            while max_frames is None or sent < max_frames:
                jpeg = cam_mgr.next_preview_jpeg()
                if jpeg is not None:
                    header = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                    )
                    self.wfile.write(header)
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                    sent += 1
                time.sleep(0.065)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, OSError):
            pass
        finally:
            cam_mgr.unregister_viewer()

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        service: WorkbenchService = self.server.service  # type: ignore[attr-defined]
        parsed = urlsplit(self.path)
        try:
            if parsed.path == "/api/health":
                self._send_json(service.health())
            elif parsed.path == "/api/camera/stream":
                qs = parse_qs(parsed.query)
                max_frames = int(qs["frames"][0]) if "frames" in qs else None
                self._serve_mjpeg_stream(service, max_frames=max_frames)
            elif parsed.path == "/api/sign-offs":
                self._send_json(service.list_sign_offs())
            elif parsed.path.startswith("/api/patients/"):
                mrn = unquote(parsed.path.split("/api/patients/", 1)[1]).strip()
                self._send_json(service.lookup_patient(mrn))
            else:
                self._send_json({"error": "Not found"}, 404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, 500)

    def do_POST(self) -> None:
        service: WorkbenchService = self.server.service  # type: ignore[attr-defined]
        parsed = urlsplit(self.path)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size < 0 or size > 25 * 1024 * 1024:
                self._send_json({"error": "Request body too large (max 25 MB)."}, 413)
                return
            raw = self.rfile.read(size) if size else b""

            if parsed.path == "/api/form/capture":
                self._send_json(service.capture_and_parse_form())
            elif parsed.path == "/api/form/upload":
                filename = parse_qs(parsed.query).get("name", ["uploaded_form.png"])[0][:180]
                self._send_json(service.upload_and_parse_form(raw, filename=filename))
            elif parsed.path == "/api/bottles/scan":
                self._send_json({"bottles": service.scan_and_identify_bottles()})
            elif parsed.path == "/api/reconcile":
                body = json.loads(raw.decode("utf-8")) if raw else {}
                self._send_json(service.reconcile_payload(body))
            elif parsed.path == "/api/sign-off":
                body = json.loads(raw.decode("utf-8")) if raw else {}
                self._send_json(service.sign_off_payload(body), 201)
            else:
                self._send_json({"error": "Not found"}, 404)
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json({"error": str(exc)}, 400)
        except Exception as exc:
            self._send_json({"error": str(exc)}, 500)


def create_live_service(
    *,
    device: str = "auto",
    camera_index: int = 0,
    rotate: int = 180,
    focus_search: str = "fast-autofocus",
    database_path: Path = DATABASE_PATH,
    patients_db_path: Path = MOCK_PATIENTS_DB_PATH,
    audit_db_path: Path = AUDIT_DB_PATH,
    model_path: Path = DEFAULT_YOLO_CHECKPOINT,
) -> WorkbenchService:
    """Load warm YOLO11n (PyTorch first!) -> PP-OCRv6 (Paddle) -> Catalog -> Mock HIS."""
    if not patients_db_path.is_file():
        seed_mock_patients_db(patients_db_path)

    # IMPORTANT (AGENTS.md): Load PyTorch/YOLO before PaddlePaddle on Windows!
    det_device = "cpu" if device == "cpu" else "auto"
    detector = BottleDetector(DetectorConfig(model_path=model_path, device=det_device))
    ocr = PPOCRv6Engine(device=device)
    ocr.warmup()

    catalog = DrugCatalog(database_path)
    patient_db = MockPatientDatabase(patients_db_path)
    audit_store = ImmutableAuditStore(audit_db_path)
    form_parser = ReturnFormParser(ocr, catalog=catalog)
    recognition = OcrOnlyRecognition(ocr)

    return WorkbenchService(
        catalog=catalog,
        patient_db=patient_db,
        audit_store=audit_store,
        form_parser=form_parser,
        recognition=recognition,
        detector=detector,
        device_label=f"YOLO:{detector.device} / OCR:{ocr.device}",
        camera_index=camera_index,
        rotate=rotate,
        focus_search=focus_search,
    )


def create_http_server(service: WorkbenchService, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), ApiHandler)
    server.daemon_threads = True
    server.service = service  # type: ignore[attr-defined]
    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Start local return-medication verification HTTP API server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", default="auto", help="auto | cpu | gpu:0")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=180)
    parser.add_argument("--focus-search", default="fast-autofocus")
    args = parser.parse_args(argv)

    print("Loading warm models (PyTorch YOLO11n -> PP-OCRv6 -> CYCH Catalog)...", flush=True)
    t0 = time.perf_counter()
    service = create_live_service(
        device=args.device,
        camera_index=args.camera_index,
        rotate=args.rotate,
        focus_search=args.focus_search,
    )
    dt = time.perf_counter() - t0
    server = create_http_server(service, host=args.host, port=args.port)
    print(
        f"API server ready in {dt:.2f}s at http://{args.host}:{args.port} ({service.device_label})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        service.close()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
