"""Unified data contracts shared across core modules and pluggable strategies."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TextToken:
    """Single OCR detection + recognition unit with polygon geometry."""

    text: str
    score: float
    points: tuple[tuple[float, float], ...]
    method: str = "page_ocr"

    @property
    def x(self) -> float:
        return sum(pt[0] for pt in self.points) / len(self.points)

    @property
    def y(self) -> float:
        return sum(pt[1] for pt in self.points) / len(self.points)

    @property
    def left(self) -> float:
        return min(pt[0] for pt in self.points)

    @property
    def right(self) -> float:
        return max(pt[0] for pt in self.points)

    @property
    def top(self) -> float:
        return min(pt[1] for pt in self.points)

    @property
    def bottom(self) -> float:
        return max(pt[1] for pt in self.points)

    @property
    def height(self) -> float:
        return max(1.0, self.bottom - self.top)

    @property
    def width(self) -> float:
        return max(1.0, self.right - self.left)

    @property
    def slope(self) -> float:
        a, b = self.points[0], self.points[1]
        return (b[1] - a[1]) / max(b[0] - a[0], 1.0)

    def span(self, start: int, end: int, weights: list[float]) -> TextToken:
        """Linearly interpolate a sub-polygon for characters [start:end] inside a merged OCR box."""
        total = sum(weights) or 1.0
        a = sum(weights[:start]) / total
        b = sum(weights[:end]) / total
        tl, tr, br, bl = np.asarray(self.points, dtype=np.float64)
        sub_pts = (
            tuple(map(float, tl + a * (tr - tl))),
            tuple(map(float, tl + b * (tr - tl))),
            tuple(map(float, bl + b * (br - bl))),
            tuple(map(float, bl + a * (br - bl))),
        )
        return TextToken(self.text[start:end], self.score, sub_pts, self.method)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "score": round(self.score, 4),
            "method": self.method,
            "polygon": [[round(x, 1), round(y, 1)] for x, y in self.points],
        }


@dataclass
class FieldEvidence:
    """Auditable field value paired with raw OCR text, confidence, and coordinates."""

    value: Any
    raw: str
    ocr_score: float | None
    method: str = "page_ocr"
    polygon: list[list[float]] = field(default_factory=list)
    candidate: Any = None

    @classmethod
    def from_token(cls, token: TextToken, value: Any, *, candidate: Any = None) -> FieldEvidence:
        return cls(
            value=value,
            raw=token.text,
            ocr_score=round(token.score, 3),
            method=token.method,
            polygon=[[round(x, 1), round(y, 1)] for x, y in token.points],
            candidate=candidate,
        )

    def to_dict(self) -> dict[str, Any]:
        data = {
            "value": self.value,
            "raw": self.raw,
            "ocr_score": self.ocr_score,
            "method": self.method,
            "polygon": self.polygon,
        }
        if self.candidate is not None:
            data["candidate"] = self.candidate
        return data


@dataclass(frozen=True)
class ExpectedItem:
    """One medication line extracted from a return form."""

    line: int
    drug_code: FieldEvidence | None
    drug_name: FieldEvidence | None
    declared_quantity: FieldEvidence | None
    actual_quantity: FieldEvidence | None
    actual_quantity_status: str  # read | unread | absent_column
    unit: FieldEvidence | None
    return_reason: FieldEvidence | None = None
    remarks: FieldEvidence | None = None
    review: list[str] = field(default_factory=list)
    catalog: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "line": self.line,
            "drug_code": self.drug_code.to_dict() if self.drug_code else None,
            "drug_name": self.drug_name.to_dict() if self.drug_name else None,
            "declared_quantity": self.declared_quantity.to_dict() if self.declared_quantity else None,
            "actual_quantity": self.actual_quantity.to_dict() if self.actual_quantity else None,
            "actual_quantity_status": self.actual_quantity_status,
            "unit": self.unit.to_dict() if self.unit else None,
            "return_reason": self.return_reason.to_dict() if self.return_reason else None,
            "remarks": self.remarks.to_dict() if self.remarks else None,
            "review": list(self.review),
            "catalog": self.catalog,
        }


@dataclass
class ExpectedManifest:
    """Structured output of return-form parsing (and/or HIS lookup)."""

    source: dict[str, Any]
    layout_type: str
    layout_label: str
    mrn: FieldEvidence | None  # 病歷號
    issued_date: FieldEvidence | None  # 開單日
    form_number: FieldEvidence | None  # 表單序號
    items: list[ExpectedItem] = field(default_factory=list)
    columns: dict[str, FieldEvidence] = field(default_factory=dict)
    unread_headers: list[str] = field(default_factory=list)
    review: list[str] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)

    @property
    def requires_review(self) -> bool:
        return bool(self.review or any(item.review for item in self.items))

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "layout": {
                "type": self.layout_type,
                "label": self.layout_label,
                "columns": {k: v.to_dict() for k, v in self.columns.items()},
                "unread_headers": list(self.unread_headers),
            },
            "document": {
                "mrn": self.mrn.to_dict() if self.mrn else None,
                "issued_date": self.issued_date.to_dict() if self.issued_date else None,
                "form_number": self.form_number.to_dict() if self.form_number else None,
            },
            "items": [item.to_dict() for item in self.items],
            "review": list(self.review),
            "requires_review": self.requires_review,
            "config": self.config,
        }


@dataclass
class BottleView:
    """Single captured view of one physical bottle (from any acquisition strategy)."""

    bottle_id: int
    box: tuple[int, int, int, int]
    image_path: str
    focus_status: str = "passed"  # passed | review
    focus_reasons: list[str] = field(default_factory=list)
    best_focus: int | None = None
    laplacian_variance: float | None = None
    tenengrad: float | None = None
    angle_deg: float | None = None  # Populated by manual/roller multi-angle strategies
    view_index: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BottleEvidence:
    """Aggregated recognition output for one physical bottle (from any recognition strategy)."""

    bottle_id: int
    status: str  # matched | review | not_found | skipped
    reason: str
    method: str | None
    strategy: str
    views: list[BottleView] = field(default_factory=list)
    ocr_lines: list[dict[str, Any]] = field(default_factory=list)
    ocr_dosage_form: str | None = None
    ocr_strengths: list[str] = field(default_factory=list)
    candidates: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def resolved_serial(self) -> int | None:
        if self.status == "matched" and self.candidates:
            return int(self.candidates[0]["drug_serial"])
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "bottle_id": self.bottle_id,
            "status": self.status,
            "reason": self.reason,
            "method": self.method,
            "strategy": self.strategy,
            "resolved_serial": self.resolved_serial,
            "views": [v.to_dict() for v in self.views],
            "ocr_dosage_form": self.ocr_dosage_form,
            "ocr_strengths": list(self.ocr_strengths),
            "ocr_lines": self.ocr_lines,
            "candidates": self.candidates,
            "extra": self.extra,
        }


@dataclass
class ReconciliationItem:
    """Comparison result for one expected medication line."""

    line: int
    drug_serial: int | None
    code: str | None
    name: str | None
    expected_qty: int | None
    observed_qty: int
    status: str  # matched | missing | excess | needs_review
    chinese_name: str | None = None
    unit: str | None = None
    dosage_forms: list[str] = field(default_factory=list)
    matched_bottle_ids: list[int] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ReconciliationResult:
    """End-to-end reconciliation result between ExpectedManifest and observed BottleEvidence."""

    mrn: str | None
    form_number: str | None
    items: list[ReconciliationItem] = field(default_factory=list)
    wrong_medicines: list[dict[str, Any]] = field(default_factory=list)
    unresolved_bottles: list[dict[str, Any]] = field(default_factory=list)
    requires_review: bool = False
    summary_status: str = "needs_review"  # matched | matched_with_review | needs_review | discrepancy
    form_review: list[str] = field(default_factory=list)
    patient: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mrn": self.mrn,
            "form_number": self.form_number,
            "summary_status": self.summary_status,
            "requires_review": self.requires_review,
            "form_review": list(self.form_review),
            "patient": self.patient,
            "items": [i.to_dict() for i in self.items],
            "wrong_medicines": self.wrong_medicines,
            "unresolved_bottles": self.unresolved_bottles,
        }
