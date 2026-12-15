"""Clean printed return-form parser (dot_matrix & boxed CYCH forms) with MRN extraction.

Four transparent stages (all toggleable via ReturnFormConfig for ablation studies):
  1. Image resize & optional 4-way orientation check
  2. Header anchor detection + deskewed row coordinate (row_y = y - slope * x)
  3. Document metadata extraction (MRN 病歷號, issued_date, form_number)
  4. Dynamic column windows, row clustering, optional cell_crop rescue & catalog verification
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from statistics import median
from typing import Any, Protocol

import cv2
import numpy as np

from src.core.catalog.catalog import DrugCatalog, FormLookupConfig
from src.core.models import ExpectedItem, ExpectedManifest, FieldEvidence, TextToken
from src.core.return_form.config import ReturnFormConfig

# Normalize common OCR simplified/variant glyphs in Chinese table headers.
HEADER_NORMALIZE = str.maketrans({
    "药": "藥", "薬": "藥", "处": "處", "实": "實", "际": "際",
    "剂": "劑", "数": "數", "单": "單", "码": "碼", "称": "稱",
    "备": "備", "注": "註", "员": "員", "时": "時", "号": "號",
    "开": "開", "请": "請", "师": "師", "护": "護", "签": "簽",
    "医": "醫", "历": "歷", "虚": "處", "虛": "處",
})

# Longer phrases first so '數量' inside '退藥數量不符' is never misread as the quantity header.
HEADER_LABELS: dict[str, str] = {
    "實際退藥量": "actual_dot",
    "實際退藥": "actual_dot",
    "退藥數量不符原因": "end",
    "退藥數量不符": "discrepancy",
    "表單序號": "serial_label",
    "病歷號碼": "mrn_label",
    "病歷號": "mrn_label",
    "列印時間": "end",
    "處理人員": "end",
    "護理人員簽章": "end",
    "護理人員": "end",
    "藥師簽章": "end",
    "退藥申請單": "title",
    "退藥申請": "title",
    "處置代碼": "code",
    "處置代瑪": "code",
    "處置名稱": "name",
    "退藥原因": "reason",
    "開單日期": "issue_date_label",
    "開單日": "issue_date_label",
    "主治醫師": "printed_meta",
    "住院日": "printed_meta",
    "數量": "declared_quantity",
    "單位": "unit",
    "備註": "remarks",
}
HEADER_RE = re.compile("|".join(map(re.escape, HEADER_LABELS)))

PRINTED_COLUMNS = {"code", "name", "declared_quantity", "unit", "remarks"}
LAYOUT_COLUMN_ORDER = {
    "dot_matrix": ("code", "name", "declared_quantity", "unit", "actual_dot", "remarks"),
    "boxed": ("code", "name", "declared_quantity", "unit", "reason", "remarks", "discrepancy"),
}
MANDATORY_COLUMNS = {
    "dot_matrix": {"code", "name", "declared_quantity", "actual_dot"},
    "boxed": {"code", "name", "declared_quantity", "reason", "remarks"},
}
FORMAT_LABELS = {
    "dot_matrix": "點陣列印退藥申請單",
    "boxed": "白底框線退藥申請單",
    "unknown": "版型待確認",
}

# Field value regexes (pure structural patterns; zero hardcoded photo-specific patches)
COUNT_RE = re.compile(r"^(\d{1,4})(?:\s*([瓶支粒錠片包袋顆盒]|amp(?:oule)?|vial))?$", re.I)
MEASURE_RE = re.compile(r"^\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|iu|cc)$", re.I)
UNIT_RE = re.compile(r"^(?:瓶|支|粒|錠|片|包|袋|顆|盒|amp(?:oule)?|vial|tab|cap|inj)$", re.I)
CODE_RE = re.compile(r"^(?:\d{1,2}\s*[.、]\s*)?([A-Z][A-Z0-9]{3,7})$", re.I)
DRUG_TEXT_RE = re.compile(r"[A-Za-z]{3,}|[\u3400-\u9fff]{2,}")
DATE_RE = re.compile(r"(?<!\d)(\d{2,4})\s*[/.\-年]\s*(\d{1,2})\s*[/.\-月]\s*(\d{1,2})(?=\D|$|\d{1,2}\s*:)")
ID_RE = re.compile(r"(?<!\d)\d{5,14}(?!\d)")
NON_DRUG_HEADER_RE = re.compile(r"退藥申請|開單|簽章|處理人員|列印時間|病歷號|主治醫師")


class FormOcrBackend(Protocol):
    """Minimal OCR interface required by ReturnFormParser (implemented by PPOCRv6Engine)."""

    name: str

    def read(self, image: np.ndarray, *, min_score: float = 0.0) -> list[TextToken]:
        ...

    def read_crop(self, crop_bgr: np.ndarray) -> tuple[str, float] | None:
        ...


def normalize_header_text(text: str) -> str:
    return unicodedata.normalize("NFKC", text).translate(HEADER_NORMALIZE)


def char_widths(text: str) -> list[float]:
    return [
        0.45 if ch.isspace() else 1.0 if unicodedata.east_asian_width(ch) in "WF" else 0.65
        for ch in text
    ]


def rotate_ccw(image: np.ndarray, degrees: int) -> np.ndarray:
    if degrees % 360 == 0:
        return image
    return np.ascontiguousarray(np.rot90(image, (degrees // 90) % 4))


def prepare_image(image: np.ndarray, cfg: ReturnFormConfig) -> np.ndarray:
    longest = max(image.shape[:2])
    if longest < cfg.min_long_edge:
        scale = cfg.min_long_edge / longest
        return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    if longest > cfg.max_long_edge:
        scale = cfg.max_long_edge / longest
        return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return image


def find_header_labels(tokens: list[TextToken]) -> list[tuple[str, TextToken, TextToken]]:
    """Return (label_key, sub_token, parent_token) for every recognized header keyword."""
    found: list[tuple[str, TextToken, TextToken]] = []
    for token in tokens:
        indexed = [
            (idx, normalize_header_text(ch))
            for idx, ch in enumerate(token.text)
            if ch.isalnum()
        ]
        compact = "".join(ch for _, ch in indexed)
        if len(compact) != len(indexed):
            continue
        for match in HEADER_RE.finditer(compact):
            first = indexed[match.start()][0]
            last = indexed[match.end() - 1][0] + 1
            key = HEADER_LABELS[match.group()]
            sub = token.span(first, last, char_widths(token.text))
            found.append((key, sub, token))
    return found


@dataclass
class DetectedLayout:
    kind: str
    columns: dict[str, TextToken]
    labels: list[tuple[str, TextToken, TextToken]]
    slope: float
    header_y: float
    strength: float
    flags: list[str]

    def row_y(self, token: TextToken) -> float:
        return token.y - self.slope * token.x


def detect_layout(
    tokens: list[TextToken],
    image_shape: tuple[int, ...],
    cfg: ReturnFormConfig,
) -> DetectedLayout:
    """Identify printed return-form layout (dot_matrix or boxed) and table tilt slope."""
    labels = find_header_labels(tokens)
    height = image_shape[0]
    seen = {key for key, _, _ in labels}
    candidates: list[DetectedLayout] = []

    for primary, pivot, _ in labels:
        if primary not in PRINTED_COLUMNS | {"actual_dot", "reason", "discrepancy"}:
            continue
        if cfg.enable_deskew:
            slopes = [
                t.slope for t in tokens
                if t.width > 35 and abs(t.y - pivot.y) < height * 0.14 and abs(t.slope) < cfg.max_table_slope
            ]
            slope = float(median(slopes)) if slopes else 0.0
        else:
            slope = 0.0

        target_y = pivot.y - slope * pivot.x
        band = max(12.0, height * cfg.header_band_ratio)
        near = sorted(labels, key=lambda item: abs(item[1].y - slope * item[1].x - target_y))
        row: dict[str, TextToken] = {}
        for key, sub_tok, _ in near:
            if abs(sub_tok.y - slope * sub_tok.x - target_y) <= band:
                row.setdefault(key, sub_tok)
        keys = row.keys()

        possibilities: list[tuple[str, set[str], int]] = []
        if "actual_dot" in keys or ("serial_label" in seen and len(keys & PRINTED_COLUMNS) >= 3):
            possibilities.append(("dot_matrix", PRINTED_COLUMNS | {"actual_dot"}, 4 if "actual_dot" in keys else 2))
        if ({"reason", "discrepancy"} & keys) and len(keys & PRINTED_COLUMNS) >= 2:
            possibilities.append((
                "boxed",
                PRINTED_COLUMNS | {"reason", "discrepancy"},
                4 if {"reason", "discrepancy"} <= keys else 3,
            ))

        for kind, expected, bonus in possibilities:
            columns = {k: row[k] for k in expected if k in row}
            if len(columns) >= 3:
                strength = len(columns) + bonus + sum(t.score for t in columns.values()) / 5.0
                header_y = float(median(t.y - slope * t.x for t in columns.values()))
                candidates.append(DetectedLayout(kind, columns, labels, slope, header_y, strength, []))

    if candidates:
        return max(candidates, key=lambda item: item.strength)
    return DetectedLayout("unknown", {}, labels, 0.0, 0.0, 0.0, ["layout_unconfirmed"])


def extract_document_fields(
    layout: DetectedLayout,
    tokens: list[TextToken],
) -> dict[str, FieldEvidence | None]:
    """Extract MRN (病歷號), issued_date (開單日), and form_number (表單序號)."""
    result: dict[str, FieldEvidence | None] = {
        "mrn": None,
        "issued_date": None,
        "form_number": None,
    }
    label_to_field = {
        "mrn_label": "mrn",
        "issue_date_label": "issued_date",
        "serial_label": "form_number",
    }

    for key, sub_label, parent_token in layout.labels:
        field = label_to_field.get(key)
        if not field or result[field] is not None:
            continue

        # Check the parent token itself first (e.g., "病歷號：00002345" or "開單日期：115-11-12"),
        # then search tokens immediately to the right on the same deskewed line.
        right_tokens = [
            t for t in tokens
            if t is not parent_token
            and abs(layout.row_y(t) - layout.row_y(sub_label)) <= max(sub_label.height, t.height) * 0.85
            and sub_label.right - 2 <= t.left <= sub_label.right + sub_label.height * 11
        ]
        right_tokens.sort(key=lambda t: (abs(layout.row_y(t) - layout.row_y(sub_label)), t.x))
        search_pool = [parent_token, *right_tokens]

        for token in search_pool:
            raw = normalize_header_text(token.text)
            if field in ("mrn", "form_number"):
                match = ID_RE.search(raw)
                if match:
                    result[field] = FieldEvidence.from_token(token, match.group())
                    break
            elif field == "issued_date":
                match = DATE_RE.search(raw)
                if match:
                    year, month, day = (int(v) for v in match.groups())
                    try:
                        iso_val = date(year + 1911 if year < 1000 else year, month, day).isoformat()
                    except ValueError:
                        continue
                    result[field] = FieldEvidence.from_token(token, iso_val)
                    break
    return result


def compute_column_windows(
    layout: DetectedLayout,
    width: int,
    cfg: ReturnFormConfig,
) -> dict[str, tuple[float, float]]:
    """Compute horizontal [left, right] bounds dynamically from detected header anchors."""
    order = LAYOUT_COLUMN_ORDER.get(layout.kind, ())
    anchors = [(field, layout.columns[field]) for field in order if field in layout.columns]
    centers = {field: tok.x for field, tok in anchors}
    if "name" in centers and "declared_quantity" in centers:
        start = layout.columns["name"].left
        centers["name"] = start + 0.47 * max(1.0, centers["declared_quantity"] - start)

    windows: dict[str, tuple[float, float]] = {}
    for idx, (field, tok) in enumerate(anchors):
        center = centers[field]
        left = (centers[anchors[idx - 1][0]] + center) / 2.0 if idx else 0.0
        right = (centers[anchors[idx + 1][0]] + center) / 2.0 if idx + 1 < len(anchors) else float(width)
        if field == "code" and "name" in centers:
            right = layout.columns["name"].left - width * 0.018
        if field == "name" and "code" in centers:
            left = windows["code"][1]
        if field == "name" and "declared_quantity" in centers:
            right = centers["declared_quantity"] - width * 0.027
        if field in {"declared_quantity", "actual_dot", "unit"}:
            half = max(width * cfg.narrow_col_half_ratio, tok.width * 0.42)
            left, right = max(left, center - half), min(right, center + half)
        windows[field] = (left, right)
    return windows


def _in_window(token: TextToken, field: str, windows: dict[str, tuple[float, float]]) -> bool:
    if field not in windows:
        return False
    left, right = windows[field]
    return left <= token.x < right


def _split_count_and_unit(tokens: list[TextToken]) -> list[TextToken]:
    """Split merged Chinese count+unit tokens like '2支' into separate tokens."""
    out: list[TextToken] = []
    for tok in tokens:
        match = re.fullmatch(r"(\d{1,4})\s*([瓶支粒錠片包袋顆盒])", normalize_header_text(tok.text))
        if not match:
            out.append(tok)
            continue
        widths = char_widths(tok.text)
        for start, end in (match.span(1), match.span(2)):
            out.append(tok.span(start, end, widths))
    return out


def cluster_table_rows(
    layout: DetectedLayout,
    tokens: list[TextToken],
    height: int,
    cfg: ReturnFormConfig,
) -> list[list[TextToken]]:
    """Group body tokens between header_y and the first footer marker by deskewed row_y."""
    footer_y = min(
        (
            layout.row_y(sub) - sub.height / 3.0
            for key, sub, _ in layout.labels
            if key == "end" and layout.row_y(sub) > layout.header_y + height * 0.083
        ),
        default=float(height),
    )
    caption_h = sorted(t.height for t in layout.columns.values())[len(layout.columns) // 2]
    start_y = layout.header_y + max(9.0, min(caption_h * 0.72, height * 0.025))
    body = [t for t in tokens if start_y < layout.row_y(t) < footer_y]

    clusters: list[tuple[float, list[TextToken]]] = []
    for tok in sorted(body, key=layout.row_y):
        y = layout.row_y(tok)
        gap = max(11.0, min(30.0, tok.height * 0.85, height * cfg.row_cluster_height_ratio))
        if clusters and (y - clusters[-1][0]) <= gap:
            clusters[-1][1].append(tok)
        else:
            clusters.append((y, [tok]))
    return [sorted(group, key=lambda t: t.x) for _, group in clusters]


def rescue_short_number_cell(
    engine: FormOcrBackend,
    image: np.ndarray,
    horizontal: tuple[float, float],
    center_y: float,
    line_height: float,
    *,
    prefer_blue_ink: bool,
    cfg: ReturnFormConfig,
) -> TextToken | None:
    """Two-stage cell_crop rescue when page OCR misses a thin digit ('1', '2', etc.)."""
    height, width = image.shape[:2]
    radius = max(15.0, min(43.0, line_height * (1.45 if prefer_blue_ink else 0.88)))
    left = max(0, int(horizontal[0]))
    right = min(width, int(horizontal[1]))
    top = max(0, int(center_y - radius))
    bottom = min(height, int(center_y + radius))
    if right - left < 10 or bottom - top < 10:
        return None

    cell = image[top:bottom, left:right]
    b, g, r = cell.astype(np.int16).transpose(2, 0, 1)
    blue = ((b - r > 10) & (b - g > 9) & (g < 175)).astype(np.uint8)
    gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
    cutoff = min(210, int(np.percentile(gray, 68)) - 35)
    mask = blue if (prefer_blue_ink and int(blue.sum()) >= 8) else (gray < cutoff).astype(np.uint8)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    ink = np.zeros_like(mask)
    for idx in range(1, count):
        x, cy, w, h, area = stats[idx]
        # Reject components touching the cell border (table lines) or oversized blobs.
        if (
            4 <= h < mask.shape[0] * 0.93
            and area >= 8
            and w < mask.shape[1] * 0.46
            and x > 0 and cy > 0
            and x + w < mask.shape[1]
            and cy + h < mask.shape[0]
        ):
            ink[labels == idx] = 1

    pixels = cv2.findNonZero(ink)
    if pixels is None:
        return None
    x, cy, w, h = cv2.boundingRect(pixels)
    if w > max(h * 2.6, 22):
        return None

    cropped = 255 - 255 * ink[cy : cy + h, x : x + w]
    padded = cv2.copyMakeBorder(cropped, 6, 6, 12, 12, cv2.BORDER_CONSTANT, value=255)
    resized = cv2.resize(padded, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    rec = engine.read_crop(cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR))
    if rec is None:
        return None
    value, score = rec
    if not re.fullmatch(r"\d{1,3}", value) or score < cfg.min_cell_crop_score:
        return None

    gx, gy = float(left + x), float(top + cy)
    return TextToken(
        value,
        score,
        ((gx, gy), (gx + w, gy), (gx + w, gy + h), (gx, gy + h)),
        method="cell_crop",
    )


def _clean_drug_name(text: str) -> str:
    cleaned = text.strip().lstrip("①②③④⑤⑥⑦⑧⑨⑩")
    cleaned = re.sub(r"^\s*(?:\d{1,2}[.、()）]\s*|\*\s*\*\s*)", "", cleaned)
    return cleaned.strip()


def _first_in_col(
    tokens: list[TextToken],
    field: str,
    windows: dict[str, tuple[float, float]],
    predicate=None,
) -> TextToken | None:
    hits = [
        t for t in tokens
        if _in_window(t, field, windows)
        and (predicate is None or predicate(normalize_header_text(t.text.strip())))
    ]
    return max(hits, key=lambda t: t.score) if hits else None


class ReturnFormParser:
    """Stateful return-form parser backed by a shared OCR engine and optional DrugCatalog."""

    def __init__(
        self,
        ocr_engine: FormOcrBackend,
        catalog: DrugCatalog | None = None,
        config: ReturnFormConfig | None = None,
        catalog_config: FormLookupConfig | None = None,
    ):
        self.ocr = ocr_engine
        self.catalog = catalog
        self.config = config or ReturnFormConfig()
        self.catalog_config = catalog_config or FormLookupConfig()

    def _find_upright(
        self, image: np.ndarray, cfg: ReturnFormConfig
    ) -> tuple[np.ndarray, int, list[TextToken], DetectedLayout]:
        prepped = prepare_image(image, cfg)
        if not cfg.enable_auto_rotate:
            tokens = self.ocr.read(prepped, min_score=cfg.min_token_score)
            layout = detect_layout(tokens, prepped.shape, cfg)
            return prepped, 0, tokens, layout

        angles = (90, 270, 0, 180) if prepped.shape[0] > prepped.shape[1] * 1.12 else (0, 180, 90, 270)
        best: tuple[float, np.ndarray, int, list[TextToken], DetectedLayout] | None = None
        for angle in angles:
            oriented = rotate_ccw(prepped, angle)
            tokens = self.ocr.read(oriented, min_score=cfg.min_token_score)
            layout = detect_layout(tokens, oriented.shape, cfg)
            candidate = (layout.strength, oriented, angle, tokens, layout)
            if best is None or candidate[0] > best[0]:
                best = candidate
            if layout.strength >= cfg.early_stop_layout_strength:
                return oriented, angle, tokens, layout
        assert best is not None
        return best[1], best[2], best[3], best[4]

    def parse(
        self,
        image: np.ndarray,
        *,
        source_name: str = "camera_frame",
        from_photo: bool = True,
        config: ReturnFormConfig | None = None,
    ) -> ExpectedManifest:
        """Parse a printed return-form image into a structured ExpectedManifest."""
        cfg = config or self.config
        oriented, angle, tokens, layout = self._find_upright(image, cfg)
        height, width = oriented.shape[:2]

        flags = list(layout.flags)
        doc = (
            extract_document_fields(layout, tokens)
            if layout.kind != "unknown"
            else {"mrn": None, "issued_date": None, "form_number": None}
        )

        items: list[ExpectedItem] = []
        if layout.columns:
            windows = compute_column_windows(layout, width, cfg)
            items = self._extract_items(layout, tokens, oriented, windows, from_photo, cfg)

        missing = sorted(MANDATORY_COLUMNS.get(layout.kind, set()) - layout.columns.keys())
        if missing:
            flags.append("table_headers_missing")
        if not items:
            flags.append("no_items_confirmed")
        if doc["issued_date"] is None:
            flags.append("issue_date_unread")
        if doc["mrn"] is None:
            flags.append("mrn_unread")

        return ExpectedManifest(
            source={
                "file": source_name,
                "ocr_engine": self.ocr.name,
                "rotation_ccw": angle,
                "working_width": width,
                "working_height": height,
                "original_width": int(image.shape[1]),
                "original_height": int(image.shape[0]),
            },
            layout_type=layout.kind,
            layout_label=FORMAT_LABELS.get(layout.kind, layout.kind),
            mrn=doc["mrn"],
            issued_date=doc["issued_date"],
            form_number=doc["form_number"],
            items=items,
            columns={k: FieldEvidence.from_token(tok, k) for k, tok in layout.columns.items()},
            unread_headers=missing,
            review=flags,
            config=cfg.to_dict(),
        )

    def _extract_items(
        self,
        layout: DetectedLayout,
        tokens: list[TextToken],
        image: np.ndarray,
        windows: dict[str, tuple[float, float]],
        from_photo: bool,
        cfg: ReturnFormConfig,
    ) -> list[ExpectedItem]:
        height = image.shape[0]
        actual_col = "actual_dot" if layout.kind == "dot_matrix" else None
        items: list[ExpectedItem] = []

        for cluster in cluster_table_rows(layout, tokens, height, cfg):
            code_tok = _first_in_col(cluster, "code", windows, lambda s: bool(CODE_RE.fullmatch(s)))
            name_candidates = [
                t for t in cluster
                if _in_window(t, "name", windows)
                and DRUG_TEXT_RE.search(_clean_drug_name(t.text))
                and not NON_DRUG_HEADER_RE.search(t.text)
                and not UNIT_RE.fullmatch(t.text.strip())
                and not MEASURE_RE.fullmatch(t.text.strip())
            ]
            name_tok = max(
                name_candidates,
                key=lambda t: t.score * min(20, len(_clean_drug_name(t.text))),
                default=None,
            )
            if code_tok is None and name_tok is None:
                continue
            # Structural noise filter (replaces hardcoded photo-specific brand filters):
            # A printed table row without an order code must contain an English drug name token.
            if code_tok is None and (name_tok is None or not re.search(r"[A-Za-z]{3,}", name_tok.text)):
                continue

            row_ref = name_tok or code_tok
            assert row_ref is not None
            split_tokens = _split_count_and_unit(cluster)
            unit_tok = _first_in_col(split_tokens, "unit", windows, lambda s: bool(UNIT_RE.fullmatch(s)))

            def read_qty(field: str | None) -> FieldEvidence | None:
                if not field or field not in windows:
                    return None
                tok = _first_in_col(
                    split_tokens, field, windows, lambda s: bool(COUNT_RE.fullmatch(s) or MEASURE_RE.fullmatch(s))
                )
                if tok is None and cfg.enable_cell_crop and field in layout.columns:
                    anchor = layout.columns[field]
                    est_y = layout.row_y(row_ref) + layout.slope * anchor.x
                    tok = rescue_short_number_cell(
                        self.ocr,
                        image,
                        windows[field],
                        est_y,
                        row_ref.height,
                        prefer_blue_ink=(field != "declared_quantity"),
                        cfg=cfg,
                    )
                if tok is None:
                    return None
                match = COUNT_RE.fullmatch(normalize_header_text(tok.text.strip()))
                val = int(match.group(1)) if match else None
                if val is not None and tok.score < 0.75:
                    return FieldEvidence.from_token(tok, None, candidate=val)
                return FieldEvidence.from_token(tok, val)

            declared = read_qty("declared_quantity")
            actual = read_qty(actual_col) if actual_col else None
            reason_tok = _first_in_col(cluster, "reason", windows)
            remarks_tok = _first_in_col(cluster, "remarks", windows)

            code_val = CODE_RE.fullmatch(normalize_header_text(code_tok.text.strip())).group(1).upper() if code_tok else None  # type: ignore[union-attr]
            code_ev = FieldEvidence.from_token(code_tok, code_val) if code_tok else None
            name_ev = FieldEvidence.from_token(name_tok, _clean_drug_name(name_tok.text)) if name_tok else None
            unit_ev = FieldEvidence.from_token(unit_tok, unit_tok.text.strip()) if unit_tok else None

            issues: list[str] = []
            if name_ev is None or (name_ev.ocr_score or 0.0) < cfg.min_drug_name_score:
                issues.append("drug_name_review")
            if code_ev is None:
                issues.append("drug_code_unread")
            if declared is None:
                issues.append("declared_quantity_unread")
            elif declared.value is None:
                issues.append("declared_quantity_ambiguous" if declared.candidate is not None else "quantity_is_measurement")
            elif (declared.ocr_score or 0.0) < cfg.min_quantity_score or declared.method == "cell_crop":
                issues.append("declared_quantity_review")

            if actual_col:
                if actual is None or actual.value is None:
                    issues.append("actual_quantity_ambiguous" if (actual and actual.candidate is not None) else "actual_quantity_unread")
                elif declared and declared.value is not None and actual.value != declared.value:
                    issues.append("quantity_mismatch")
                if actual and actual.value is not None and (
                    from_photo or actual.method == "cell_crop" or (actual.ocr_score or 0.0) < cfg.min_quantity_score
                ):
                    issues.append("actual_quantity_review")

            cat_match: dict[str, Any] = {}
            if cfg.enable_catalog_verify and self.catalog is not None:
                cat_match = self.catalog.match_form_item(
                    name_ev.value if name_ev else "",
                    code_value=code_ev.value if code_ev else None,
                    code_score=code_ev.ocr_score if code_ev else None,
                    dosage_value=unit_ev.value if unit_ev else None,
                    dosage_score=unit_ev.ocr_score if unit_ev else None,
                    config=self.catalog_config,
                )
                if not cat_match.get("resolved"):
                    issues.append("catalog_" + str(cat_match.get("status", "unverified")))
                if cat_match.get("form_ambiguous"):
                    issues.append("catalog_verify_dosage_form")

            items.append(
                ExpectedItem(
                    line=len(items) + 1,
                    drug_code=code_ev,
                    drug_name=name_ev,
                    declared_quantity=declared,
                    actual_quantity=actual,
                    actual_quantity_status=(
                        "absent_column"
                        if not actual_col
                        else "read" if (actual and actual.value is not None) else "unread"
                    ),
                    unit=unit_ev,
                    return_reason=FieldEvidence.from_token(reason_tok, reason_tok.text) if reason_tok else None,
                    remarks=FieldEvidence.from_token(remarks_tok, remarks_tok.text) if remarks_tok else None,
                    review=issues,
                    catalog=cat_match,
                )
            )
        return items
