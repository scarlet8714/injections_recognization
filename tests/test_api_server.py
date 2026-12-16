"""Offline end-to-end HTTP tests for `src/core/api_server.py` (no camera or GPU required)."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import Request, urlopen

import cv2
import numpy as np

from src.core.api_server import LiveCameraManager, WorkbenchService, create_http_server
from src.core.catalog.catalog import DrugCatalog
from src.core.mock_his import MockPatientDatabase, seed_mock_patients_db
from src.core.models import BottleEvidence, BottleView, ExpectedItem, ExpectedManifest, FieldEvidence
from src.core.reconciliation import ImmutableAuditStore


class _StubFormParser:
    def parse(self, image: np.ndarray, *, source_name: str = "stub.png", from_photo: bool = True):
        return ExpectedManifest(
            source={"file": source_name},
            layout_type="dot_matrix",
            layout_label="點陣列印退藥申請單",
            mrn=FieldEvidence(value="00002345", raw="病歷號：00002345", ocr_score=0.99),
            issued_date=FieldEvidence(value="2026-11-12", raw="115-11-12", ocr_score=0.99),
            form_number=FieldEvidence(value="0000012345", raw="0000012345", ocr_score=0.99),
            items=[
                ExpectedItem(
                    line=1,
                    drug_code=FieldEvidence(value="LASII", raw="LASII", ocr_score=0.99),
                    drug_name=FieldEvidence(value="Lasix 20mg 2mL inj", raw="Lasix 20mg 2mL inj", ocr_score=0.99),
                    declared_quantity=FieldEvidence(value=2, raw="2", ocr_score=1.0),
                    actual_quantity=FieldEvidence(value=2, raw="2", ocr_score=1.0),
                    actual_quantity_status="read",
                    unit=FieldEvidence(value="支", raw="支", ocr_score=1.0),
                    review=[],
                    catalog={
                        "status": "matched_code",
                        "resolved": {
                            "drug_serial": 16472,
                            "code": "LASII",
                            "formulary_number": "4105I",
                            "display_name": "Lasix 20mg 2mL inj",
                            "chinese_name": "來喜妥注射液",
                            "dosage_forms": ["ampoule", "injection"],
                        },
                    },
                )
            ],
        )


class _StubRecognition:
    def identify(self, views: list[BottleView], catalog: DrugCatalog, *, artifact_dir: Path | None = None) -> BottleEvidence:
        bid = views[0].bottle_id
        return BottleEvidence(
            bottle_id=bid,
            status="matched",
            reason="exact_match",
            method="multi_signal",
            strategy="ocr_only",
            candidates=[
                {
                    "drug_serial": 16472,
                    "drug_serial1": "4105I",
                    "drug_serial2": "Lasix 20mg 2mL inj",
                    "drug_serial3": "LASII",
                    "drug_cht": "來喜妥注射液",
                    "score": 90.0,
                }
            ],
        )


class _FakeCamera:
    def __init__(self) -> None:
        self.closed = False
        self.reads = 0

    def read(self) -> np.ndarray:
        self.reads += 1
        img = np.full((360, 640, 3), 220, dtype=np.uint8)
        cv2.putText(img, f"frame-{self.reads}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 40, 180), 2)
        return img

    def close(self) -> None:
        self.closed = True


class TestWorkbenchApiServer(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        tmp_path = Path(self._tmp.name)
        pdb_path = seed_mock_patients_db(tmp_path / "mock_patients.sqlite3")
        audit_path = tmp_path / "audit.sqlite3"
        dummy_img = np.full((64, 64, 3), 255, dtype=np.uint8)
        dummy_file = tmp_path / "stub_form.png"
        cv2.imwrite(str(dummy_file), dummy_img)
        self.created_cameras: list[_FakeCamera] = []

        def _make_cam() -> _FakeCamera:
            cam = _FakeCamera()
            self.created_cameras.append(cam)
            return cam

        self.camera_manager = LiveCameraManager(camera_factory=_make_cam)
        self.service = WorkbenchService(
            catalog=DrugCatalog(),
            patient_db=MockPatientDatabase(pdb_path),
            audit_store=ImmutableAuditStore(audit_path),
            form_parser=_StubFormParser(),  # type: ignore[arg-type]
            recognition=_StubRecognition(),  # type: ignore[arg-type]
            device_label="stub-cpu",
            output_dir=tmp_path,
            camera_manager=self.camera_manager,
            form_capture_fn=lambda: (dummy_img, dummy_file, {"best_focus": 611}),
            bottle_capture_fn=lambda: [
                BottleView(bottle_id=1, box=(0, 0, 10, 10), image_path=str(dummy_file)),
                BottleView(bottle_id=2, box=(20, 0, 30, 10), image_path=str(dummy_file)),
            ],
        )
        self.server = create_http_server(self.service, host="127.0.0.1", port=0)
        self.port = self.server.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self._tmp.cleanup()

    def _get(self, path: str):
        with urlopen(f"{self.base}{path}") as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def _post_json(self, path: str, payload: dict):
        data = json.dumps(payload).encode("utf-8")
        req = Request(f"{self.base}{path}", data=data, method="POST", headers={"Content-Type": "application/json"})
        with urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_full_http_verification_lifecycle(self) -> None:
        # 1. Health & patient lookup
        st, health = self._get("/api/health")
        self.assertEqual(st, 200)
        self.assertTrue(health["ok"])
        self.assertEqual(health["catalog_entries"], 1478)

        st, patient = self._get("/api/patients/00002345")
        self.assertEqual(st, 200)
        self.assertEqual(patient["name"], "王樣本")
        self.assertTrue(patient["has_his_return_record"])

        # 2. Live capture form
        st, manifest = self._post_json("/api/form/capture", {})
        self.assertEqual(st, 200)
        self.assertEqual(manifest["mrn"], "00002345")
        self.assertEqual(manifest["items"][0]["code"], "LASII")

        # 3. Upload form PNG bytes
        ok, png_bytes = cv2.imencode(".png", np.full((32, 32, 3), 240, dtype=np.uint8))
        self.assertTrue(ok)
        req = Request(f"{self.base}/api/form/upload?name=test.png", data=png_bytes.tobytes(), method="POST")
        with urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            uploaded = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(uploaded["source_file"], "test.png")

        # 4. Scan bottles
        st, scan_res = self._post_json("/api/bottles/scan", {})
        self.assertEqual(st, 200)
        bottles = scan_res["bottles"]
        self.assertEqual(len(bottles), 2)
        self.assertEqual(bottles[0]["code"], "LASII")

        # 5. Reconcile
        st, rec = self._post_json("/api/reconcile", {"manifest": manifest, "bottles": bottles})
        self.assertEqual(st, 200)
        self.assertEqual(rec["summary_status"], "matched")
        self.assertFalse(rec["requires_review"])
        self.assertEqual(rec["patient"]["name"], "王樣本")

        # 6. Sign off & list immutable history
        st, signed = self._post_json("/api/sign-off", {"result": rec, "operator": "王藥師", "note": "現場確認完成"})
        self.assertEqual(st, 201)
        self.assertEqual(signed["id"], 1)

        st, history = self._get("/api/sign-offs")
        self.assertEqual(st, 200)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["note"], "現場確認完成")

    def test_mjpeg_stream_and_exclusive_camera_handover(self) -> None:
        # 1. MJPEG stream returns valid multipart JPEG frames and closes camera when idle
        with urlopen(f"{self.base}/api/camera/stream?frames=2") as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("multipart/x-mixed-replace", resp.headers.get("Content-Type", ""))
            body = resp.read()
        self.assertGreaterEqual(body.count(b"--frame"), 2)
        self.assertIn(b"\xff\xd8\xff", body)  # JPEG SOI marker
        self.assertEqual(len(self.created_cameras), 1)
        self.assertTrue(self.created_cameras[0].closed)

        # 2. While viewer is active, acquire_exclusive reuses the single camera without reopening
        self.camera_manager.register_viewer()
        try:
            first_jpeg = self.camera_manager.next_preview_jpeg()
            self.assertIsNotNone(first_jpeg)
            self.assertEqual(len(self.created_cameras), 2)
            with self.camera_manager.acquire_exclusive() as cam:
                self.assertIs(cam, self.created_cameras[1])
                # Preview calls during exclusive capture return cached JPEG without fighting for camera
                cached = self.camera_manager.next_preview_jpeg()
                self.assertEqual(cached, first_jpeg)
            self.assertFalse(self.created_cameras[1].closed)
        finally:
            self.camera_manager.unregister_viewer()
        self.assertTrue(self.created_cameras[1].closed)


if __name__ == "__main__":
    unittest.main()
