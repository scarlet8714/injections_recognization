"""Offline unit tests for reconciliation engine, mock HIS database, and immutable audit store."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from src.core.mock_his import MockPatientDatabase, seed_mock_patients_db
from src.core.models import BottleEvidence, ExpectedItem, ExpectedManifest, FieldEvidence
from src.core.reconciliation import (
    ImmutableAuditStore,
    evidences_from_dict,
    manifest_from_dict,
    reconcile,
)


def _fe(val, score: float = 0.99) -> FieldEvidence:
    return FieldEvidence(value=val, raw=str(val), ocr_score=score)


def _item(
    line: int,
    *,
    serial: int | None,
    code: str,
    name: str,
    zh_name: str,
    declared: int | None,
    actual: int | None = None,
    unit: str = "支",
    review: list[str] | None = None,
    dosage_forms: list[str] | None = None,
) -> ExpectedItem:
    catalog = (
        {
            "status": "matched_code",
            "resolved": {
                "drug_serial": serial,
                "code": code,
                "formulary_number": f"F{serial}",
                "display_name": name,
                "chinese_name": zh_name,
                "dosage_forms": dosage_forms or ["injection"],
            },
        }
        if serial is not None
        else {"status": "no_match", "resolved": None}
    )
    return ExpectedItem(
        line=line,
        drug_code=_fe(code),
        drug_name=_fe(name),
        declared_quantity=_fe(declared) if declared is not None else None,
        actual_quantity=_fe(actual) if actual is not None else None,
        actual_quantity_status="read" if actual is not None else "absent_column",
        unit=_fe(unit),
        review=list(review or []),
        catalog=catalog,
    )


def _bottle(
    bottle_id: int,
    *,
    status: str = "matched",
    serial: int | None = None,
    code: str = "LASII",
    name: str = "Lasix 20mg 2mL inj",
    zh_name: str = "來喜妥注射液",
    reason: str = "exact_match",
) -> BottleEvidence:
    candidates = (
        [
            {
                "drug_serial": serial,
                "drug_serial1": f"F{serial}",
                "drug_serial2": name,
                "drug_serial3": code,
                "drug_cht": zh_name,
                "score": 85.0,
            }
        ]
        if serial is not None
        else []
    )
    return BottleEvidence(
        bottle_id=bottle_id,
        status=status,
        reason=reason,
        method="multi_signal" if status == "matched" else None,
        strategy="ocr_only",
        candidates=candidates,
    )


def _manifest(items: list[ExpectedItem], *, mrn: str = "00002345", review: list[str] | None = None) -> ExpectedManifest:
    return ExpectedManifest(
        source={"file": "unit_test.png"},
        layout_type="dot_matrix",
        layout_label="點陣列印退藥申請單",
        mrn=_fe(mrn),
        issued_date=_fe("2026-11-12"),
        form_number=_fe("0000012345"),
        items=items,
        review=list(review or []),
    )


class TestReconciliationEngine(unittest.TestCase):
    def test_exact_match_and_conservative_photo_review(self) -> None:
        clean_manifest = _manifest([
            _item(1, serial=16472, code="LASII", name="Lasix 20mg 2mL inj", zh_name="來喜妥注射液", declared=2, actual=2),
        ])
        bottles = [
            _bottle(1, serial=16472, code="LASII"),
            _bottle(2, serial=16472, code="LASII"),
        ]
        res = reconcile(clean_manifest, bottles)
        self.assertEqual(res.summary_status, "matched")
        self.assertFalse(res.requires_review)
        self.assertEqual(res.items[0].status, "matched")
        self.assertEqual(res.items[0].matched_bottle_ids, [1, 2])

        # With conservative photo actual_quantity_review -> matched_with_review
        photo_manifest = _manifest([
            _item(
                1,
                serial=16472,
                code="LASII",
                name="Lasix 20mg 2mL inj",
                zh_name="來喜妥注射液",
                declared=2,
                actual=2,
                review=["actual_quantity_review"],
            ),
        ])
        res2 = reconcile(photo_manifest, bottles)
        self.assertEqual(res2.summary_status, "matched_with_review")
        self.assertTrue(res2.requires_review)
        self.assertEqual(res2.items[0].status, "matched")

    def test_missing_excess_and_wrong_medicine(self) -> None:
        manifest = _manifest([
            _item(1, serial=16472, code="LASII", name="Lasix", zh_name="來喜妥", declared=2, actual=2),
            _item(2, serial=15485, code="CEFAZ", name="Cefazolin", zh_name="信華", declared=1, actual=1),
        ])
        bottles = [
            _bottle(1, serial=16472, code="LASII"),  # short by 1
            _bottle(2, serial=15485, code="CEFAZ", name="Cefazolin", zh_name="信華"),
            _bottle(3, serial=15485, code="CEFAZ", name="Cefazolin", zh_name="信華"),  # excess by 1
            _bottle(4, serial=16405, code="TRANI", name="Transamin", zh_name="斷血炎"),  # wrong medicine!
        ]
        res = reconcile(manifest, bottles)
        self.assertEqual(res.summary_status, "discrepancy")
        self.assertTrue(res.requires_review)
        self.assertEqual(res.items[0].status, "missing")
        self.assertEqual(res.items[0].observed_qty, 1)
        self.assertEqual(res.items[1].status, "excess")
        self.assertEqual(res.items[1].observed_qty, 2)
        self.assertEqual(len(res.wrong_medicines), 1)
        self.assertEqual(res.wrong_medicines[0]["code"], "TRANI")

    def test_zero_confirmation_bias_never_coerces_ambiguous_bottle(self) -> None:
        manifest = _manifest([
            _item(1, serial=16472, code="LASII", name="Lasix", zh_name="來喜妥", declared=2, actual=2),
        ])
        bottles = [
            _bottle(1, serial=16472, code="LASII", status="matched"),
            # Bottle 2 has LASII as top candidate, but status is 'review' (e.g., fuzzy/weak focus)
            _bottle(2, serial=16472, code="LASII", status="review", reason="fuzzy_only"),
            _bottle(3, serial=None, status="not_found", reason="no_ocr_text"),
        ]
        res = reconcile(manifest, bottles)
        # MUST NOT count bottle 2 as matched -> line 1 remains missing (1/2) and bottles 2 & 3 are unresolved!
        self.assertEqual(res.items[0].observed_qty, 1)
        self.assertEqual(res.items[0].status, "missing")
        self.assertEqual([b["bottle_id"] for b in res.unresolved_bottles], [2, 3])
        self.assertTrue(res.requires_review)

    def test_duplicate_lines_allocate_in_order(self) -> None:
        manifest = _manifest([
            _item(1, serial=16472, code="LASII", name="Lasix", zh_name="來喜妥", declared=2),
            _item(2, serial=16472, code="LASII", name="Lasix", zh_name="來喜妥", declared=1),
        ])
        bottles = [_bottle(i, serial=16472, code="LASII") for i in (1, 2, 3, 4)]
        res = reconcile(manifest, bottles)
        self.assertEqual(res.items[0].status, "matched")
        self.assertEqual(res.items[0].observed_qty, 2)
        self.assertEqual(res.items[1].status, "excess")
        self.assertEqual(res.items[1].observed_qty, 2)

    def test_quantity_mismatch_and_unresolved_catalog_flag_needs_review(self) -> None:
        manifest = _manifest([
            _item(1, serial=16472, code="LASII", name="Lasix", zh_name="來喜妥", declared=2, actual=1, review=["quantity_mismatch"]),
            _item(2, serial=None, code="UNKNW", name="Mystery inj", zh_name="", declared=1),
        ])
        res = reconcile(manifest, [_bottle(1, serial=16472)])
        self.assertEqual(res.items[0].status, "needs_review")
        self.assertIn("form_quantity_mismatch", res.items[0].reasons)
        self.assertEqual(res.items[1].status, "needs_review")
        self.assertIn("catalog_unresolved", res.items[1].reasons)
        self.assertEqual(res.summary_status, "needs_review")

    def test_mock_his_lookup_and_roundtrip_serialization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = seed_mock_patients_db(Path(tmp) / "mock_patients.sqlite3")
            pdb = MockPatientDatabase(db_path)

            p1 = pdb.lookup("00002345")
            self.assertIsNotNone(p1)
            assert p1 is not None
            self.assertEqual(p1.name, "王樣本")
            self.assertTrue(p1.has_his_return_record)
            self.assertEqual(len(p1.his_return_items), 3)

            p2 = pdb.lookup("00006789")
            self.assertIsNotNone(p2)
            assert p2 is not None
            self.assertFalse(p2.has_his_return_record)
            self.assertEqual(p2.his_return_items, [])

            manifest = _manifest([
                _item(1, serial=16472, code="LASII", name="Lasix", zh_name="來喜妥", declared=2, actual=2),
            ], mrn="00002345")
            bottles = [_bottle(1, serial=16472), _bottle(2, serial=16472)]

            # Round-trip via JSON dict helpers
            rehydrated_m = manifest_from_dict(manifest.to_dict())
            rehydrated_b = evidences_from_dict({"bottles": [b.to_dict() for b in bottles]})
            res = reconcile(rehydrated_m, rehydrated_b, patient_db=pdb)
            self.assertEqual(res.summary_status, "matched")
            self.assertIsNotNone(res.patient)
            assert res.patient is not None
            self.assertEqual(res.patient["name"], "王樣本")

    def test_immutable_audit_store_blocks_update_and_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audit = ImmutableAuditStore(Path(tmp) / "audit.sqlite3")
            manifest = _manifest([
                _item(1, serial=16472, code="LASII", name="Lasix", zh_name="來喜妥", declared=1, actual=1),
            ])
            res = reconcile(manifest, [_bottle(1, serial=16472)])
            rec = audit.record_sign_off(res, operator="王藥師", note="核對無誤")
            self.assertEqual(rec["id"], 1)
            rows = audit.list_sign_offs()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["operator"], "王藥師")

            with closing(sqlite3.connect(audit.path)) as db:
                with self.assertRaises(sqlite3.IntegrityError):
                    db.execute("UPDATE sign_offs SET note = 'tampered' WHERE id = 1")
                with self.assertRaises(sqlite3.IntegrityError):
                    db.execute("DELETE FROM sign_offs WHERE id = 1")


if __name__ == "__main__":
    unittest.main()
