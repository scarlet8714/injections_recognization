"""End-to-end orchestration layer connecting return-form parsing, pluggable bottle
acquisition/recognition strategies, and the unified CYCH drug catalog.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from src.core.catalog.catalog import BottleLookupConfig, DrugCatalog
from src.core.mock_his import MockPatientDatabase
from src.core.models import BottleEvidence, BottleView, ExpectedManifest, ReconciliationResult
from src.core.ocr.engine import PPOCRv6Engine
from src.core.paths import DATABASE_PATH, DEFAULT_YOLO_CHECKPOINT, MOCK_PATIENTS_DB_PATH, RUNS_DIR
from src.core.reconciliation import (
    ReconciliationConfig,
    evidences_from_dict,
    manifest_from_dict,
    reconcile,
)
from src.core.return_form.config import ReturnFormConfig
from src.core.return_form.parser import ReturnFormParser
from src.hardware.camera import UsbCamera, read_image
from src.hardware.focus import DirectShowFocusController, FOCUS_SEARCH_METHODS
from src.strategies.acquisition.base import AcquisitionStrategy
from src.strategies.acquisition.focus_scan import FocusScanConfig
from src.strategies.acquisition.static_platform import (
    BottleDetector,
    DetectorConfig,
    StaticPlatformAcquisition,
    load_views_from_scan,
)
from src.strategies.recognition.base import RecognitionStrategy
from src.strategies.recognition.ocr_only import OcrOnlyRecognition


def group_views_by_bottle(views: list[BottleView]) -> dict[int, list[BottleView]]:
    grouped: dict[int, list[BottleView]] = defaultdict(list)
    for view in views:
        grouped[view.bottle_id].append(view)
    return dict(sorted(grouped.items()))


class ReturnVerificationWorkflow:
    """Thin orchestrator coordinating return-form parsing and bottle identification."""

    def __init__(
        self,
        catalog: DrugCatalog,
        form_parser: ReturnFormParser,
        recognition: RecognitionStrategy,
        acquisition: AcquisitionStrategy | None = None,
    ):
        self.catalog = catalog
        self.form_parser = form_parser
        self.recognition = recognition
        self.acquisition = acquisition

    def parse_return_form(
        self,
        image_path: Path,
        *,
        config: ReturnFormConfig | None = None,
    ) -> ExpectedManifest:
        image = read_image(image_path)
        return self.form_parser.parse(
            image,
            source_name=image_path.name,
            from_photo=True,
            config=config,
        )

    def identify_views(
        self,
        views: list[BottleView],
        *,
        artifact_dir: Path | None = None,
    ) -> list[BottleEvidence]:
        results: list[BottleEvidence] = []
        for _, bottle_views in group_views_by_bottle(views).items():
            results.append(self.recognition.identify(bottle_views, self.catalog, artifact_dir=artifact_dir))
        return results

    def scan_and_identify(
        self,
        expected: int,
        *,
        output_dir: Path = RUNS_DIR,
    ) -> tuple[list[BottleView], list[BottleEvidence]]:
        if self.acquisition is None:
            raise RuntimeError("No AcquisitionStrategy configured for live bottle scanning.")
        views = self.acquisition.capture(expected=expected, output_dir=output_dir)
        artifact_dir = output_dir / datetime.now().strftime("recognition_%Y%m%d_%H%M%S_%f")
        evidences = self.identify_views(views, artifact_dir=artifact_dir)
        return views, evidences

    def reconcile(
        self,
        manifest: ExpectedManifest,
        evidences: list[BottleEvidence],
        *,
        patient_db: MockPatientDatabase | None = None,
        config: ReconciliationConfig | None = None,
    ) -> ReconciliationResult:
        return reconcile(manifest, evidences, patient_db=patient_db, config=config)


def _save_run_json(out_path: Path, payload: dict) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out_path)
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. focus-info
    fi = sub.add_parser("focus-info", help="Print USB camera DirectShow focus range and current state")
    fi.add_argument("--camera-index", type=int, default=0)

    # 2. parse-form
    pf = sub.add_parser("parse-form", help="Parse a printed return form image (supports ablation flags)")
    pf.add_argument("image", type=Path, help="Return-form image path")
    pf.add_argument("--device", default="auto", help="auto | cpu | gpu:0")
    pf.add_argument("--database", type=Path, default=DATABASE_PATH)
    pf.add_argument("--no-auto-rotate", action="store_true")
    pf.add_argument("--no-deskew", action="store_true")
    pf.add_argument("--no-cell-crop", action="store_true")
    pf.add_argument("--no-catalog", action="store_true")
    pf.add_argument("-o", "--output", type=Path, help="Optional JSON output path")

    # 3. identify-scan (offline regression on saved runs/scan_*)
    ids = sub.add_parser("identify-scan", help="Identify bottles from a saved focus scan directory")
    ids.add_argument("scan_dir", type=Path)
    ids.add_argument("--device", default="auto", help="auto | cpu | gpu:0")
    ids.add_argument("--database", type=Path, default=DATABASE_PATH)
    ids.add_argument("--include-review", action="store_true")
    ids.add_argument("-o", "--output", type=Path)

    # 4. scan-bottles (live camera capture + focus + OCR + catalog)
    sb = sub.add_parser("scan-bottles", help="Live detect, focus, OCR, and identify bottles")
    sb.add_argument("--expected", type=int, required=True)
    sb.add_argument("--model", type=Path, default=DEFAULT_YOLO_CHECKPOINT)
    sb.add_argument("--camera-index", type=int, default=0)
    sb.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=180)
    sb.add_argument("--focus-search", choices=FOCUS_SEARCH_METHODS, default="fast-autofocus")
    sb.add_argument("--device", default="auto", help="auto | cpu | gpu:0")
    sb.add_argument("--database", type=Path, default=DATABASE_PATH)
    sb.add_argument("--no-iomin", action="store_true", help="Ablation flag: disable IoMin duplicate suppression")

    # 5. reconcile (offline reconciliation between saved form JSON and bottles JSON)
    rc = sub.add_parser("reconcile", help="Reconcile a parsed return-form JSON against bottle-recognition JSON")
    rc.add_argument("form_json", type=Path, help="JSON produced by parse-form")
    rc.add_argument("bottles_json", type=Path, help="JSON produced by identify-scan")
    rc.add_argument("--patients-db", type=Path, default=MOCK_PATIENTS_DB_PATH)
    rc.add_argument("--no-patients-db", action="store_true")
    rc.add_argument("-o", "--output", type=Path)

    args = parser.parse_args(argv)
    try:
        if args.command == "focus-info":
            with DirectShowFocusController(args.camera_index) as ctrl:
                print(json.dumps(ctrl.initial, ensure_ascii=False, indent=2))
            return 0

        if args.command == "parse-form":
            t0 = time.perf_counter()
            ocr = PPOCRv6Engine(device=args.device)
            catalog = None if args.no_catalog else DrugCatalog(args.database)
            cfg = ReturnFormConfig(
                enable_auto_rotate=not args.no_auto_rotate,
                enable_deskew=not args.no_deskew,
                enable_cell_crop=not args.no_cell_crop,
                enable_catalog_verify=not args.no_catalog,
            )
            form_parser = ReturnFormParser(ocr, catalog=catalog, config=cfg)
            manifest = form_parser.parse(read_image(args.image), source_name=args.image.name)
            dt = time.perf_counter() - t0
            print(f"Device: {ocr.device} | Elapsed: {dt:.2f}s | Layout: {manifest.layout_label}")
            print(
                f"MRN={manifest.mrn.value if manifest.mrn else None} | "
                f"Date={manifest.issued_date.value if manifest.issued_date else None} | "
                f"FormNo={manifest.form_number.value if manifest.form_number else None}"
            )
            for it in manifest.items:
                res = (it.catalog or {}).get("resolved") or {}
                print(
                    f"  Line {it.line}: code={it.drug_code.value if it.drug_code else None} | "
                    f"decl={it.declared_quantity.value if it.declared_quantity else None} | "
                    f"actual={it.actual_quantity.value if it.actual_quantity else None} "
                    f"({it.actual_quantity.method if it.actual_quantity else 'none'}) | "
                    f"catalog=[{res.get('formulary_number')}] {res.get('chinese_name')} | review={it.review}"
                )
            if args.output:
                _save_run_json(args.output, manifest.to_dict())
                print(f"Saved: {args.output.resolve()}")
            return 0

        if args.command == "identify-scan":
            t0 = time.perf_counter()
            views = load_views_from_scan(args.scan_dir)
            ocr = PPOCRv6Engine(device=args.device)
            catalog = DrugCatalog(args.database)
            rec = OcrOnlyRecognition(ocr, include_focus_review=args.include_review)
            wf = ReturnVerificationWorkflow(catalog, ReturnFormParser(ocr, catalog), rec)
            evidences = wf.identify_views(views)
            dt = time.perf_counter() - t0
            print(f"Device: {ocr.device} | Elapsed: {dt:.2f}s")
            for ev in evidences:
                top_str = ""
                if ev.candidates:
                    top = ev.candidates[0]
                    top_str = f" -> [{top['drug_serial1']}] {top['drug_cht']} / {top['drug_serial2']}"
                print(f"  Bottle {ev.bottle_id}: {ev.status} ({ev.reason}){top_str}")
            if args.output:
                _save_run_json(args.output, {"bottles": [e.to_dict() for e in evidences]})
                print(f"Saved: {args.output.resolve()}")
            return 0

        if args.command == "scan-bottles":
            det_device = "cpu" if args.device == "cpu" else "auto"
            detector = BottleDetector(
                DetectorConfig(
                    model_path=args.model,
                    device=det_device,
                    enable_iomin_suppression=not args.no_iomin,
                )
            )
            ocr = PPOCRv6Engine(device=args.device)
            catalog = DrugCatalog(args.database)
            rec = OcrOnlyRecognition(ocr)
            with UsbCamera(args.camera_index, rotate=args.rotate) as cam, DirectShowFocusController(args.camera_index) as ctrl:
                acq = StaticPlatformAcquisition(
                    cam, ctrl, detector, FocusScanConfig(focus_search=args.focus_search)
                )
                wf = ReturnVerificationWorkflow(catalog, ReturnFormParser(ocr, catalog), rec, acquisition=acq)
                _, evidences = wf.scan_and_identify(expected=args.expected)
            for ev in evidences:
                top_str = ""
                if ev.candidates:
                    top = ev.candidates[0]
                    top_str = f" -> [{top['drug_serial1']}] {top['drug_cht']} / {top['drug_serial2']}"
                print(f"  Bottle {ev.bottle_id}: {ev.status} ({ev.reason}){top_str}")
            return 0

        if args.command == "reconcile":
            manifest = manifest_from_dict(json.loads(args.form_json.read_text(encoding="utf-8")))
            evidences = evidences_from_dict(json.loads(args.bottles_json.read_text(encoding="utf-8")))
            patient_db = (
                None
                if args.no_patients_db or not args.patients_db.is_file()
                else MockPatientDatabase(args.patients_db)
            )
            result = reconcile(manifest, evidences, patient_db=patient_db)
            print(
                f"MRN={result.mrn} | FormNo={result.form_number} | "
                f"Status={result.summary_status} | requires_review={result.requires_review}"
            )
            if result.patient:
                p = result.patient
                print(
                    f"  Patient: {p['name']} ({p['ward_bed']}) | "
                    f"HIS return record={'YES' if p['has_his_return_record'] else 'NO'}"
                )
            for it in result.items:
                print(
                    f"  Line {it.line}: [{it.code}] {it.chinese_name or it.name} | "
                    f"expected={it.expected_qty} observed={it.observed_qty} -> {it.status}"
                )
            if result.wrong_medicines:
                print(f"  Wrong medicines: {len(result.wrong_medicines)}")
            if result.unresolved_bottles:
                print(f"  Unresolved bottles: {len(result.unresolved_bottles)}")
            if args.output:
                _save_run_json(args.output, result.to_dict())
                print(f"Saved: {args.output.resolve()}")
            return 0

        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"Workflow failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
