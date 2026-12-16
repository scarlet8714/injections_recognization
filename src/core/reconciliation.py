"""Deterministic return-medication reconciliation engine and immutable audit sign-off log.

Core medical-safety invariants (AGENTS.md):
  1. Zero confirmation bias: ONLY bottles independently resolved as status == 'matched'
     with a canonical drug_serial are counted against expected return-form lines.
     Ambiguous ('review'), unreadable ('not_found'), or skipped bottles are ALWAYS
     reported in `unresolved_bottles` and NEVER coerced into expected items.
  2. Explicit discrepancy taxonomy: every expected line is classified into
     `matched`, `missing`, `excess`, or `needs_review`; unexpected confirmed bottles
     are isolated in `wrong_medicines`.
  3. Immutable operator sign-off: completed cases are written append-only to SQLite
     with UPDATE/DELETE blocked via SQLite triggers.
"""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from src.core.mock_his import MockPatientDatabase
from src.core.models import (
    BottleEvidence,
    ExpectedItem,
    ExpectedManifest,
    ReconciliationItem,
    ReconciliationResult,
)
from src.core.paths import AUDIT_DB_PATH


@dataclass(frozen=True)
class ReconciliationConfig:
    """Centralized reconciliation policy toggles."""

    prefer_actual_quantity: bool = True  # Use actual_quantity over declared_quantity on dot-matrix forms
    require_exact_manifest_agreement: bool = True  # Flag needs_review if declared != actual on form

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _resolve_expected_qty(item: ExpectedItem, cfg: ReconciliationConfig) -> tuple[int | None, list[str]]:
    """Determine canonical expected count for one ExpectedItem and any quantity risk reasons."""
    reasons: list[str] = []
    decl = item.declared_quantity.value if item.declared_quantity else None
    actual = item.actual_quantity.value if item.actual_quantity else None

    if "quantity_mismatch" in item.review and cfg.require_exact_manifest_agreement:
        reasons.append("form_quantity_mismatch")
        return None, reasons

    if cfg.prefer_actual_quantity and item.actual_quantity_status != "absent_column":
        if isinstance(actual, int):
            return actual, reasons
        if isinstance(decl, int):
            reasons.append("actual_quantity_unread_fallback_declared")
            return decl, reasons
    elif isinstance(decl, int):
        return decl, reasons

    reasons.append("expected_quantity_unread")
    return None, reasons


def _extract_item_catalog_meta(item: ExpectedItem) -> tuple[int | None, str | None, str | None, str | None, list[str]]:
    resolved = (item.catalog or {}).get("resolved") or None
    if resolved:
        return (
            int(resolved["drug_serial"]),
            resolved.get("code") or (item.drug_code.value if item.drug_code else None),
            resolved.get("display_name") or (item.drug_name.value if item.drug_name else None),
            resolved.get("chinese_name"),
            list(resolved.get("dosage_forms") or []),
        )
    return (
        None,
        item.drug_code.value if item.drug_code else None,
        item.drug_name.value if item.drug_name else None,
        None,
        [],
    )


def _bottle_summary(ev: BottleEvidence) -> dict[str, Any]:
    top = ev.candidates[0] if ev.candidates else {}
    return {
        "bottle_id": ev.bottle_id,
        "status": ev.status,
        "reason": ev.reason,
        "method": ev.method,
        "strategy": ev.strategy,
        "drug_serial": ev.resolved_serial,
        "code": top.get("drug_serial3"),
        "formulary_number": top.get("drug_serial1"),
        "name": top.get("drug_serial2"),
        "chinese_name": top.get("drug_cht"),
    }


def reconcile(
    manifest: ExpectedManifest,
    bottles: list[BottleEvidence],
    *,
    patient_db: MockPatientDatabase | None = None,
    config: ReconciliationConfig | None = None,
) -> ReconciliationResult:
    """Reconcile expected return-form manifest against observed bottle evidences."""
    cfg = config or ReconciliationConfig()
    mrn = manifest.mrn.value if manifest.mrn else None
    form_number = manifest.form_number.value if manifest.form_number else None
    patient_rec = patient_db.lookup(mrn) if (patient_db is not None and mrn) else None

    # 1. Partition bottles strictly by independent recognition status (NO confirmation bias).
    confirmed_by_serial: dict[int, list[BottleEvidence]] = defaultdict(list)
    unresolved_bottles: list[dict[str, Any]] = []
    for ev in sorted(bottles, key=lambda b: b.bottle_id):
        serial = ev.resolved_serial
        if ev.status == "matched" and serial is not None:
            confirmed_by_serial[serial].append(ev)
        else:
            unresolved_bottles.append({
                "bottle_id": ev.bottle_id,
                "status": ev.status,
                "reason": ev.reason,
                "strategy": ev.strategy,
                "candidates": [
                    {
                        "drug_serial": c.get("drug_serial"),
                        "code": c.get("drug_serial3"),
                        "formulary_number": c.get("drug_serial1"),
                        "name": c.get("drug_serial2"),
                        "chinese_name": c.get("drug_cht"),
                        "score": c.get("score"),
                    }
                    for c in ev.candidates[:3]
                ],
            })

    # 2. Index expected lines by drug_serial so duplicate lines of the same drug allocate in order.
    line_specs: list[dict[str, Any]] = []
    lines_by_serial: dict[int, list[int]] = defaultdict(list)
    for idx, item in enumerate(manifest.items):
        serial, code, name, zh_name, dosage_forms = _extract_item_catalog_meta(item)
        expected_qty, qty_reasons = _resolve_expected_qty(item, cfg)
        reasons = list(qty_reasons)
        if serial is None:
            reasons.append("catalog_unresolved")
        unit = item.unit.value if item.unit else None
        line_specs.append({
            "line": item.line,
            "drug_serial": serial,
            "code": code,
            "name": name,
            "chinese_name": zh_name,
            "unit": unit,
            "dosage_forms": dosage_forms,
            "expected_qty": expected_qty,
            "reasons": reasons,
            "allocated": [],
            "form_item_review": list(item.review),
        })
        if serial is not None:
            lines_by_serial[serial].append(idx)

    # 3. Allocate independently confirmed bottles to matching manifest lines; unmatched = wrong medicine.
    wrong_medicines: list[dict[str, Any]] = []
    for serial, matched_evidences in sorted(confirmed_by_serial.items()):
        target_indices = lines_by_serial.get(serial)
        if not target_indices:
            for ev in matched_evidences:
                wrong_medicines.append({
                    **_bottle_summary(ev),
                    "issue": "wrong_medicine",
                    "detail": "Not listed on the return form",
                })
            continue

        remaining = list(matched_evidences)
        for idx in target_indices:
            spec = line_specs[idx]
            cap = spec["expected_qty"]
            if cap is None:
                # Quantity unread/ambiguous: assign all remaining to this line and mark needs_review
                spec["allocated"].extend(remaining)
                remaining.clear()
                break
            take = remaining[:cap]
            spec["allocated"].extend(take)
            remaining = remaining[cap:]
        if remaining:
            # Excess bottles beyond all lines' expected_qty go onto the last matching line.
            line_specs[target_indices[-1]]["allocated"].extend(remaining)

    # 4. Classify each expected line.
    reconciled_items: list[ReconciliationItem] = []
    has_discrepancy = bool(wrong_medicines)
    has_needs_review = bool(unresolved_bottles)

    for spec in line_specs:
        observed_qty = len(spec["allocated"])
        expected_qty = spec["expected_qty"]
        reasons = list(spec["reasons"])

        if spec["drug_serial"] is None or expected_qty is None or "form_quantity_mismatch" in reasons:
            status = "needs_review"
            has_needs_review = True
        elif observed_qty == expected_qty:
            status = "matched"
        elif observed_qty < expected_qty:
            status = "missing"
            reasons.append(f"short_by_{expected_qty - observed_qty}")
            has_discrepancy = True
        else:
            status = "excess"
            reasons.append(f"excess_by_{observed_qty - expected_qty}")
            has_discrepancy = True

        reconciled_items.append(
            ReconciliationItem(
                line=spec["line"],
                drug_serial=spec["drug_serial"],
                code=spec["code"],
                name=spec["name"],
                chinese_name=spec["chinese_name"],
                unit=spec["unit"],
                dosage_forms=spec["dosage_forms"],
                expected_qty=expected_qty,
                observed_qty=observed_qty,
                status=status,
                matched_bottle_ids=[ev.bottle_id for ev in spec["allocated"]],
                reasons=reasons,
            )
        )

    # 5. Aggregate overall status & review flag.
    form_review = list(manifest.review)
    for item in manifest.items:
        for flag in item.review:
            tag = f"line_{item.line}:{flag}"
            if tag not in form_review:
                form_review.append(tag)

    requires_review = bool(has_discrepancy or has_needs_review or manifest.requires_review)
    if has_discrepancy:
        summary_status = "discrepancy"
    elif has_needs_review:
        summary_status = "needs_review"
    elif manifest.requires_review:
        summary_status = "matched_with_review"
    else:
        summary_status = "matched"

    return ReconciliationResult(
        mrn=mrn,
        form_number=form_number,
        items=reconciled_items,
        wrong_medicines=wrong_medicines,
        unresolved_bottles=unresolved_bottles,
        requires_review=requires_review,
        summary_status=summary_status,
        form_review=form_review,
        patient=patient_rec.to_dict() if patient_rec else None,
    )


def manifest_from_dict(data: dict[str, Any]) -> ExpectedManifest:
    """Rehydrate an ExpectedManifest from saved parse-form JSON output."""
    from src.core.models import FieldEvidence

    def _fe(raw: dict[str, Any] | None) -> FieldEvidence | None:
        if not raw:
            return None
        return FieldEvidence(
            value=raw.get("value"),
            raw=str(raw.get("raw", "")),
            ocr_score=raw.get("ocr_score"),
            method=str(raw.get("method", "page_ocr")),
            polygon=list(raw.get("polygon") or []),
            candidate=raw.get("candidate"),
        )

    doc = data.get("document") or {}
    layout = data.get("layout") or {}
    items = [
        ExpectedItem(
            line=int(it["line"]),
            drug_code=_fe(it.get("drug_code")),
            drug_name=_fe(it.get("drug_name")),
            declared_quantity=_fe(it.get("declared_quantity")),
            actual_quantity=_fe(it.get("actual_quantity")),
            actual_quantity_status=str(it.get("actual_quantity_status", "absent_column")),
            unit=_fe(it.get("unit")),
            return_reason=_fe(it.get("return_reason")),
            remarks=_fe(it.get("remarks")),
            review=list(it.get("review") or []),
            catalog=dict(it.get("catalog") or {}),
        )
        for it in data.get("items") or []
    ]
    return ExpectedManifest(
        source=dict(data.get("source") or {}),
        layout_type=str(layout.get("type", "unknown")),
        layout_label=str(layout.get("label", "")),
        mrn=_fe(doc.get("mrn")),
        issued_date=_fe(doc.get("issued_date")),
        form_number=_fe(doc.get("form_number")),
        items=items,
        unread_headers=list(layout.get("unread_headers") or []),
        review=list(data.get("review") or []),
        config=dict(data.get("config") or {}),
    )


def evidences_from_dict(data: dict[str, Any]) -> list[BottleEvidence]:
    """Rehydrate BottleEvidence list from saved identify-scan JSON output."""
    raw_list = data.get("bottles") if isinstance(data, dict) else data
    out: list[BottleEvidence] = []
    for item in raw_list or []:
        out.append(
            BottleEvidence(
                bottle_id=int(item["bottle_id"]),
                status=str(item["status"]),
                reason=str(item.get("reason", "")),
                method=item.get("method"),
                strategy=str(item.get("strategy", "ocr_only")),
                ocr_lines=list(item.get("ocr_lines") or []),
                ocr_dosage_form=item.get("ocr_dosage_form"),
                ocr_strengths=list(item.get("ocr_strengths") or []),
                candidates=list(item.get("candidates") or []),
                extra=dict(item.get("extra") or {}),
            )
        )
    return out


class ImmutableAuditStore:
    """Append-only SQLite audit log for operator OK sign-off records."""

    def __init__(self, db_path: Path = AUDIT_DB_PATH):
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS sign_offs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    signed_at TEXT NOT NULL,
                    operator TEXT NOT NULL,
                    mrn TEXT,
                    form_number TEXT,
                    summary_status TEXT NOT NULL,
                    requires_review INTEGER NOT NULL,
                    note TEXT NOT NULL,
                    result_json TEXT NOT NULL
                );
                CREATE TRIGGER IF NOT EXISTS prevent_sign_off_update
                BEFORE UPDATE ON sign_offs
                BEGIN
                    SELECT RAISE(ABORT, 'Audit sign_off records are immutable');
                END;
                CREATE TRIGGER IF NOT EXISTS prevent_sign_off_delete
                BEFORE DELETE ON sign_offs
                BEGIN
                    SELECT RAISE(ABORT, 'Audit sign_off records are immutable');
                END;
                """
            )

    def record_sign_off(
        self,
        result: ReconciliationResult,
        *,
        operator: str,
        note: str = "",
    ) -> dict[str, Any]:
        signed_at = datetime.now().astimezone().isoformat(timespec="seconds")
        payload = json.dumps(result.to_dict(), ensure_ascii=False)
        with closing(sqlite3.connect(self.path)) as db, db:
            cur = db.execute(
                """
                INSERT INTO sign_offs
                (signed_at, operator, mrn, form_number, summary_status, requires_review, note, result_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    signed_at,
                    operator.strip() or "operator",
                    result.mrn,
                    result.form_number,
                    result.summary_status,
                    1 if result.requires_review else 0,
                    note.strip()[:500],
                    payload,
                ),
            )
            record_id = int(cur.lastrowid)
        return {
            "id": record_id,
            "signed_at": signed_at,
            "operator": operator.strip() or "operator",
            "mrn": result.mrn,
            "form_number": result.form_number,
            "summary_status": result.summary_status,
            "requires_review": result.requires_review,
            "note": note.strip()[:500],
        }

    def list_sign_offs(self, limit: int = 50) -> list[dict[str, Any]]:
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            rows = db.execute(
                "SELECT * FROM sign_offs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "signed_at": r["signed_at"],
                "operator": r["operator"],
                "mrn": r["mrn"],
                "form_number": r["form_number"],
                "summary_status": r["summary_status"],
                "requires_review": bool(r["requires_review"]),
                "note": r["note"],
                "result": json.loads(r["result_json"]),
            }
            for r in rows
        ]
