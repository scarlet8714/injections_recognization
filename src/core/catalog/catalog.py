"""Unified read-only CYCH 1,478-row drug catalog supporting both return forms and bottles.

All matching thresholds and ablation toggles are centralized in FormLookupConfig
and BottleLookupConfig so individual signals can be toggled cleanly for thesis
ablation studies.
"""

from __future__ import annotations

import re
import sqlite3
import unicodedata
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from src.core.paths import DATABASE_PATH

DRUG_COLUMNS = (
    "drug_serial",
    "drug_serial1",
    "drug_serial2",
    "drug_serial3",
    "drug_trade",
    "drug_cht",
    "drug_content",
    "drug_use",
    "drug_pic",
    "drug_pic_1",
    "drug_pic_2",
    "drug_pic2",
    "drug_pic2_1",
    "drug_pic2_2",
)
DRUGS_QUERY = f"SELECT {', '.join(DRUG_COLUMNS)} FROM drugs ORDER BY drug_serial"

# Normalize common Simplified -> Traditional Chinese characters emitted by OCR.
SIMPLIFIED_TO_TRADITIONAL = str.maketrans({
    "剂": "劑", "输": "輸", "静": "靜", "脉": "脈", "药": "藥", "薬": "藥",
    "复": "復", "双": "雙", "霉": "黴", "净": "淨", "术": "術", "乐": "樂",
    "赐": "賜", "适": "適", "应": "應", "处": "處", "厂": "廠", "国": "國",
    "学": "學", "制": "製", "卫": "衛", "号": "號", "万": "萬", "盐": "鹽",
    "钠": "鈉", "钾": "鉀", "钙": "鈣", "镁": "鎂", "羟": "羥", "头": "頭",
    "红": "紅", "庆": "慶", "环": "環", "龙": "龍", "泼": "潑", "尔": "爾",
    "维": "維", "冻": "凍", "干": "乾", "悬": "懸", "浊": "濁", "内": "內",
    "锭": "錠", "胶": "膠", "优": "優", "灭": "滅", "诺": "諾", "宁": "寧",
    "达": "達", "迈": "邁", "泽": "澤", "罗": "羅", "兰": "蘭", "亚": "亞",
    "欧": "歐", "华": "華", "兴": "興", "丰": "豐", "东": "東", "阳": "陽",
    "臺": "台",
})

ZH_DOSAGE_SUFFIXES = (
    "靜脈乾粉注射劑", "持續性注射劑", "皮下注射劑", "靜脈注射劑", "肌肉注射劑",
    "乾粉注射劑", "懸液注射劑", "凍晶注射劑", "點滴注射液", "瓶裝注射液",
    "靜脈輸液", "靜脈輸注液", "注射用凍晶", "注射用粉劑", "注射劑", "注射液",
    "輸注液", "輸液", "粉劑", "膜衣錠", "緩釋錠", "口溶錠", "發泡錠", "咀嚼錠",
    "腸溶微粒膠囊", "腸溶膠囊", "軟膠囊", "膠囊", "眼藥水", "眼藥膏", "點眼液",
    "內服液劑", "懸液劑", "口含錠", "糖漿", "乳膏", "軟膏", "凝膠", "噴霧劑",
    "吸入劑", "栓劑", "貼片", "錠", "液",
)

ZH_PLACEHOLDERS = {"", "無", "na", "none", "無中文名", "專案進口無中文名", "暫無中文名"}

EN_STOPWORDS = {
    "injection", "injections", "inject", "injectable", "infusion", "intravenous",
    "intramuscular", "subcutaneous", "powder", "solution", "suspension", "concentrate",
    "sterile", "water", "vial", "vials", "ampoule", "ampoules", "bottle", "bottles",
    "syringe", "syringes", "prefilled", "tablet", "tablets", "capsule", "capsules",
    "coated", "extended", "release", "ophthalmic", "topical", "cream", "ointment",
    "syrup", "drops", "oral", "spray", "patch", "each", "contains", "contain",
    "equivalent", "equiv", "potency", "acid", "salt", "base", "sodium", "hcl",
    "hydrochloride", "hemihydrate", "dihydrate", "monohydrate", "trihydrate",
    "anhydrous", "sulfate", "sulphate", "phosphate", "acetate", "citrate", "maleate",
    "tartrate", "mesylate", "besylate", "fumarate", "succinate", "gluconate", "lactate",
    "nitrate", "bromide", "disodium", "trisodium", "china", "chemical", "pharmaceutical",
    "company", "corp", "limited", "taiwan", "store", "below", "keep", "hours", "please",
    "directions", "usage", "dosage", "warning", "indications", "batch", "expiry",
    "before", "after", "using", "protect", "light", "original", "package", "remove",
    "within", "avoid", "contamination", "adult", "patients", "caused", "susceptible",
    "bacteria", "pneumonia", "infection", "infections", "urinary", "tract", "skin",
    "prostatitis", "chronic", "acute", "bacterial", "community", "acquired",
    "complicated", "prolonged", "depot", "for", "with", "and", "the", "use", "only",
    "from", "into", "this", "that", "your", "doctor", "physician", "medical", "drug",
    "medicine", "brand", "generic", "active", "ingredient", "ingredients", "sterilized",
    "buffer", "buffered", "preserved", "preservative", "free", "single", "dose", "multi",
}

STRENGTH_RE = re.compile(
    r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)\s*"
    r"(mg|mcg|ug|µg|gm|g|ml|cc|l|iu|i\.u\.|miu|meq|mmol|%|毫克|公絲|公克|克|微克|毫升)"
    r"(?![A-Za-z])",
    re.IGNORECASE,
)

# Return-form name prefix / presentation stripping patterns
FORM_KNOWN_PREFIX = re.compile(r"^(?:\s*[\(（](?:針|採|自|公|外|口|水|膏|栓|噴)[\)）]\s*)+")
FORM_PACKAGING_PREFIX = re.compile(r"^\s*[\(（][a-z][\)）]\s*", re.I)
FORM_PRESENTATION = re.compile(
    r"\b(?:f\.?\s*c\.?|inj(?:ection|ectable)?|tabs?|tablets?|caps?|capsules?|"
    r"powder|soln|sol|solution|susp(?:ension)?|syrup|bot(?:tle)?|vial|amp(?:oule)?|"
    r"ophthalmic|film[- ]coated|drops|ointment|cream|spray|for)\b",
    re.I,
)
FORM_DOSAGE_UNITS = {
    "amp": "ampoule", "ampoule": "ampoule", "安瓿": "ampoule", "vial": "vial", "小瓶": "vial",
    "tab": "tablet", "tablet": "tablet", "錠": "tablet", "錠劑": "tablet",
    "cap": "capsule", "capsule": "capsule", "膠囊": "capsule",
    "inj": "injection", "injection": "injection", "注射": "injection",
}

INJECTABLE_ZH_HINTS = ("注射", "輸液", "輸注", "滴注", "靜脈", "肌肉", "皮下", "安瓿", "小瓶", "凍晶", "乾粉")
INJECTABLE_EN_HINTS = ("inj", "injection", "infusion", "intravenous", "vial", "ampoule", "syringe", "iv", "im")
ORAL_ZH_HINTS = ("口服", "膜衣錠", "膠囊", "內服", "糖漿", "咀嚼錠", "口溶錠")
ORAL_EN_HINTS = ("tab", "tabs", "tablet", "tablets", "cap", "caps", "capsule", "capsules", "syrup", "oral")
TOPICAL_ZH_HINTS = ("眼用", "眼藥水", "眼藥膏", "點眼", "外用", "耳用", "陰道用", "乳膏", "軟膏", "凝膠", "吸入")
TOPICAL_EN_HINTS = ("oph", "ophthalmic", "cream", "oint", "ointment", "gel", "lotion", "shampoo", "spray")


@dataclass(frozen=True)
class FormLookupConfig:
    """Configurable thresholds and ablation switches for return-form catalog matching."""

    min_code_ocr_score: float = 0.85  # Minimum OCR confidence to auto-resolve printed order code
    min_form_hint_score: float = 0.85  # Minimum OCR confidence to filter by dosage unit/form
    min_fuzzy_ratio: float = 0.64  # SequenceMatcher cutoff for fallback name candidates
    enable_code_cross_check: bool = True  # Ablation toggle: require name/strength/form agreement on code hit


@dataclass(frozen=True)
class BottleLookupConfig:
    """Configurable thresholds and ablation switches for bottle-label catalog matching."""

    min_confidence: float = 0.80  # OCR confidence threshold for exact matches
    fuzzy_confidence: float = 0.75  # OCR confidence threshold for 1-char fuzzy Chinese match
    min_candidate_score: float = 25.0  # Minimum total score to keep a candidate
    auto_match_margin: float = 15.0  # Required lead over runner-up for automatic 'matched'
    enable_zh_fuzzy: bool = True  # Ablation toggle: 1-char Hamming match on >=3-char Chinese stems
    enable_en_prefix: bool = True  # Ablation toggle: >=5-char curved-edge prefix matching
    enable_ingredients: bool = True  # Ablation toggle: active ingredient tokens from drug_content
    enable_strengths: bool = True  # Ablation toggle: normalized dosage strength matching
    enable_dosage_form_filter: bool = True  # Ablation toggle: penalize oral/topical on injectable bottles


def normalize_text(text: str | None) -> str:
    return unicodedata.normalize("NFKC", text or "").translate(SIMPLIFIED_TO_TRADITIONAL)


def cjk_only(text: str | None) -> str:
    return "".join(re.findall(r"[\u3400-\u9fff]+", normalize_text(text)))


def extract_zh_stems(drug_cht: str | None) -> list[str]:
    text = normalize_text(drug_cht).strip()
    if not text or text in ZH_PLACEHOLDERS:
        return []
    cleaned = re.sub(r"\([^)]*\)|（[^）]*）|\"[^\"]*\"|「[^」]*」", "", text)
    full = cjk_only(cleaned)
    if len(full) < 2:
        return []
    stem = full
    changed = True
    while changed:
        changed = False
        for suffix in ZH_DOSAGE_SUFFIXES:
            if stem.endswith(suffix) and len(stem) - len(suffix) >= 2:
                stem = stem[: -len(suffix)]
                changed = True
                break
    stems = [stem]
    if full != stem and len(full) >= 3:
        stems.append(full)
    return stems


def split_en_tokens(text: str | None) -> list[str]:
    normalized = normalize_text(text)
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", normalized)
    tokens: list[str] = []
    for raw in re.findall(r"[A-Za-z]{4,}", spaced):
        token = raw.casefold()
        if token not in EN_STOPWORDS and len(token) >= 4:
            tokens.append(token)
    return list(dict.fromkeys(tokens))


def extract_strengths(text: str | None) -> set[tuple[str, float]]:
    normalized = normalize_text(text)
    found: set[tuple[str, float]] = set()
    for raw_val, raw_unit in STRENGTH_RE.findall(normalized):
        val = float(raw_val)
        if val <= 0:
            continue
        unit = raw_unit.casefold()
        if unit in ("mg", "毫克", "公絲"):
            found.add(("mg", round(val, 4)))
        elif unit in ("g", "gm", "公克", "克"):
            found.add(("mg", round(val * 1000.0, 4)))
        elif unit in ("mcg", "ug", "µg", "微克"):
            found.add(("mg", round(val / 1000.0, 6)))
        elif unit in ("ml", "cc", "毫升"):
            found.add(("ml", round(val, 4)))
        elif unit == "l":
            found.add(("ml", round(val * 1000.0, 4)))
        elif unit in ("iu", "i.u."):
            found.add(("iu", round(val, 4)))
        elif unit == "miu":
            found.add(("iu", round(val * 1_000_000.0, 4)))
        else:
            found.add((unit, round(val, 4)))
    return found


def strengths_match(a: tuple[str, float], b: tuple[str, float]) -> bool:
    if a[0] != b[0]:
        return False
    denom = max(abs(a[1]), abs(b[1]), 1e-9)
    return abs(a[1] - b[1]) / denom <= 0.01


def classify_dosage_form(text_zh: str, text_en: str, drug_use: str = "") -> str:
    combined_zh = normalize_text(f"{drug_use} {text_zh}")
    en_words = set(re.findall(r"[a-z]+", normalize_text(text_en).casefold()))
    if any(hint in combined_zh for hint in INJECTABLE_ZH_HINTS) or (en_words & set(INJECTABLE_EN_HINTS)):
        if "眼" not in combined_zh or "玻璃體" in combined_zh:
            return "injectable"
    if any(hint in combined_zh for hint in TOPICAL_ZH_HINTS) or (en_words & set(TOPICAL_EN_HINTS)):
        return "topical"
    if any(hint in combined_zh for hint in ORAL_ZH_HINTS) or (en_words & set(ORAL_EN_HINTS)):
        return "oral"
    return "unknown"


def _form_plain(text: str | None) -> str:
    normalized = unicodedata.normalize("NFKC", text or "").casefold()
    return FORM_KNOWN_PREFIX.sub("", normalized).strip()


def _form_text_key(text: str | None) -> str:
    return "".join(ch for ch in _form_plain(text) if ch.isalnum())


def _form_stem(text: str | None) -> str:
    cleaned = FORM_PACKAGING_PREFIX.sub("", _form_plain(text))
    cleaned = re.sub(r"^\([^()]*(?:自費|管制|公費)[^()]*\)\s*", "", cleaned)
    delimiters = [
        match.start()
        for pattern in (STRENGTH_RE, FORM_PRESENTATION)
        if (match := pattern.search(cleaned))
    ]
    if delimiters:
        cleaned = cleaned[: min(delimiters)]
    return cleaned.strip(" -(*,")


def _hamming_distance(a: str, b: str) -> int:
    return sum(c1 != c2 for c1, c2 in zip(a, b, strict=True))


@dataclass(frozen=True)
class IndexedDrug:
    row: dict[str, Any]
    code: str  # drug_serial3 (order code on return forms)
    zh_stems: tuple[str, ...]
    trade_tokens: tuple[str, ...]
    ingredient_tokens: tuple[str, ...]
    strengths: frozenset[tuple[str, float]]
    form_strengths: frozenset[tuple[str, float]]
    dosage_form: str
    fine_forms: frozenset[str]

    def summary_dict(self) -> dict[str, Any]:
        return {
            "drug_serial": self.row["drug_serial"],
            "code": self.code,
            "formulary_number": self.row["drug_serial1"] or "",
            "display_name": self.row["drug_serial2"] or "",
            "trade_name": self.row["drug_trade"] or "",
            "chinese_name": self.row["drug_cht"] or "",
            "composition": self.row["drug_content"] or "",
            "route": self.row["drug_use"] or "",
            "dosage_forms": sorted(self.fine_forms),
        }


class DrugCatalog:
    """Warm in-memory index over the read-only CYCH medicines.sqlite3 database."""

    def __init__(self, database_path: Path = DATABASE_PATH):
        self.path = Path(database_path).resolve(strict=True)
        self.drugs: list[IndexedDrug] = []
        self.by_serial: dict[int, IndexedDrug] = {}
        self.by_code: dict[str, list[IndexedDrug]] = defaultdict(list)
        self.form_aliases: dict[str, list[IndexedDrug]] = defaultdict(list)
        self._load()

    def _load(self) -> None:
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA query_only=ON")
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "drugs" not in tables:
                raise ValueError(f"Database does not contain expected 'drugs' table: {self.path}")
            for raw_row in db.execute(DRUGS_QUERY):
                row = {col: raw_row[col] for col in DRUG_COLUMNS}
                code = (row["drug_serial3"] or "").strip().upper()
                zh_stems = tuple(extract_zh_stems(row["drug_cht"]))
                trade_tokens = tuple(dict.fromkeys(
                    split_en_tokens(row["drug_trade"]) + split_en_tokens(row["drug_serial2"])
                ))
                ingredient_tokens = tuple(split_en_tokens(row["drug_content"]))
                strengths = frozenset(extract_strengths(
                    f"{row['drug_serial2']} {row['drug_trade']} {row['drug_cht']} {row['drug_content']}"
                ))
                form_strengths = frozenset(extract_strengths(f"{row['drug_serial2']} {row['drug_trade']}"))
                dosage_form = classify_dosage_form(
                    f"{row['drug_cht']} {row['drug_content']}",
                    f"{row['drug_serial2']} {row['drug_trade']}",
                    row["drug_use"] or "",
                )
                fine_text = _form_plain(
                    f"{row['drug_serial2']} {row['drug_trade']} {row['drug_cht']} {row['drug_content']}"
                )
                fine_forms = {
                    form for form, pat in (
                        ("ampoule", r"安瓿|\bamp(?:oule)?\b"),
                        ("vial", r"小瓶|\bvial\b"),
                        ("tablet", r"錠|\b(?:tabs?|tablets?)\b"),
                        ("capsule", r"膠囊|\b(?:caps?|capsules?)\b"),
                        ("injection", r"注射|\b(?:inj|injection)\b"),
                    )
                    if re.search(pat, fine_text)
                }
                if fine_forms & {"ampoule", "vial"}:
                    fine_forms.add("injection")

                drug = IndexedDrug(
                    row=row,
                    code=code,
                    zh_stems=zh_stems,
                    trade_tokens=trade_tokens,
                    ingredient_tokens=ingredient_tokens,
                    strengths=strengths,
                    form_strengths=form_strengths,
                    dosage_form=dosage_form,
                    fine_forms=frozenset(fine_forms),
                )
                self.drugs.append(drug)
                self.by_serial[int(row["drug_serial"])] = drug
                if code:
                    self.by_code[code].append(drug)
                for name in (row["drug_serial2"], row["drug_trade"], row["drug_cht"]):
                    for key in {_form_text_key(name), _form_text_key(_form_stem(name))} - ZH_PLACEHOLDERS:
                        if len(key) >= 2:
                            self.form_aliases[key].append(drug)

    def metadata(self) -> dict[str, Any]:
        return {"file": self.path.name, "path": str(self.path), "entries": len(self.drugs)}

    # ------------------------------------------------------------------
    # 1. Return-form matching (printed order code + name verification)
    # ------------------------------------------------------------------
    @staticmethod
    def _form_strength_conflict(text: str, drug: IndexedDrug) -> bool:
        observed = extract_strengths(text)
        known = drug.form_strengths
        return any(
            any(u == ku for ku, _ in known) and not any(strengths_match((u, v), k) for k in known)
            for u, v in observed
        )

    @staticmethod
    def _form_name_compatible(text: str, drug: IndexedDrug) -> bool:
        key = _form_text_key(FORM_PACKAGING_PREFIX.sub("", _form_plain(text)))
        if not key:
            return True
        names = (drug.row["drug_serial2"], drug.row["drug_trade"], drug.row["drug_cht"])
        return any(
            alias in key
            for name in names
            if len(alias := _form_text_key(_form_stem(name))) >= 3
        )

    def _form_by_name(self, text: str, cfg: FormLookupConfig) -> list[tuple[float, IndexedDrug, str]]:
        keys = [k for k in (_form_text_key(text), _form_text_key(_form_stem(text))) if len(k) >= 2]
        exact: dict[int, tuple[float, IndexedDrug, str]] = {}
        for idx, key in enumerate(dict.fromkeys(keys)):
            for drug in self.form_aliases.get(key, ()):
                if not self._form_strength_conflict(text, drug):
                    exact.setdefault(drug.row["drug_serial"], (1.0 if idx == 0 else 0.97, drug, "exact_alias"))
        if exact:
            return list(exact.values())

        ranked: dict[int, tuple[float, IndexedDrug, str]] = {}
        for query in set(keys):
            if len(query) < 4:
                continue
            q_digits = re.findall(r"\d+", query)
            for alias, drugs in self.form_aliases.items():
                if not max(4, len(query) * 0.6) <= len(alias) <= len(query) * 1.55:
                    continue
                if q_digits and q_digits != re.findall(r"\d+", alias):
                    continue
                ratio = SequenceMatcher(None, query, alias, autojunk=False).ratio()
                if ratio < cfg.min_fuzzy_ratio:
                    continue
                score = min(0.96, ratio + (0.045 if query[0] == alias[0] else 0.0))
                for drug in drugs:
                    serial = drug.row["drug_serial"]
                    if score > ranked.get(serial, (0.0,))[0] and not self._form_strength_conflict(text, drug):
                        ranked[serial] = (score, drug, "similar_alias")
        if not ranked:
            return []
        best = max(row[0] for row in ranked.values())
        return [row for row in ranked.values() if row[0] >= best - 0.12]

    def match_form_item(
        self,
        name_text: str,
        code_value: str | None = None,
        code_score: float | None = None,
        dosage_value: str | None = None,
        dosage_score: float | None = None,
        config: FormLookupConfig | None = None,
    ) -> dict[str, Any]:
        """Match one return-form medication line against CYCH drugs table."""
        cfg = config or FormLookupConfig()
        status = "no_match"
        matches: list[tuple[float, IndexedDrug, str]] = []
        resolved: dict[str, Any] | None = None

        raw_code = (code_value or "").strip().upper()
        if raw_code and raw_code in self.by_code:
            found = self.by_code[raw_code]
            matches = [(1.0, drug, "exact_code") for drug in found]
            if not cfg.enable_code_cross_check:
                if len(found) == 1:
                    status, resolved = "matched_code", found[0].summary_dict()
                else:
                    status = "code_needs_review"
            else:
                agree = (
                    len(found) == 1
                    and self._form_name_compatible(name_text, found[0])
                    and not self._form_strength_conflict(name_text, found[0])
                )
                if agree and (code_score or 0.0) >= cfg.min_code_ocr_score and name_text.strip():
                    status, resolved = "matched_code", found[0].summary_dict()
                else:
                    status = "code_needs_review" if agree or len(found) > 1 else "code_name_conflict"
        else:
            matches = self._form_by_name(name_text, cfg)
            if matches:
                status = "name_candidates"

        hint = (
            FORM_DOSAGE_UNITS.get(_form_plain(dosage_value))
            if dosage_value and (dosage_score or 0.0) >= cfg.min_form_hint_score
            else None
        )
        if hint and matches:
            matching = [row for row in matches if hint in row[1].fine_forms]
            if status == "name_candidates" and matching:
                matches = [row for row in matches if not row[1].fine_forms or row in matching]
            elif status == "matched_code" and not matching and matches[0][1].fine_forms:
                status, resolved = "code_form_conflict", None

        matches.sort(key=lambda row: (-row[0], row[1].code, row[1].row["drug_serial"]))
        possible_forms: set[str] = set()
        for _, drug, _ in matches:
            forms = set(drug.fine_forms)
            if forms & {"ampoule", "vial"}:
                forms.discard("injection")
            possible_forms.update(forms)
        form_ambiguous = len(matches) > 1 and len(possible_forms) > 1

        return {
            "status": status,
            "resolved": resolved,
            "form_hint": hint,
            "form_ambiguous": form_ambiguous,
            "candidate_count": len(matches),
            "candidates": [
                {**drug.summary_dict(), "score": round(score, 3), "method": method}
                for score, drug, method in matches[:3]
            ],
        }

    # ------------------------------------------------------------------
    # 2. Bottle-label matching (multi-signal + ablation switches)
    # ------------------------------------------------------------------
    @staticmethod
    def _match_zh_stem(
        stem: str, lines: list[dict], cfg: BottleLookupConfig
    ) -> tuple[str | None, dict | None]:
        best_fuzzy: dict | None = None
        for line in lines:
            if line["confidence"] < cfg.fuzzy_confidence:
                continue
            cjk = line["cjk"]
            if not cjk:
                continue
            if stem in cjk and line["confidence"] >= cfg.min_confidence:
                return "exact", {
                    "line": line["line"], "text": line["text"], "confidence": line["confidence"],
                    "matched": stem, "match_type": "zh_exact",
                }
            if cfg.enable_zh_fuzzy and len(stem) >= 3 and len(cjk) >= len(stem) and best_fuzzy is None:
                for start in range(len(cjk) - len(stem) + 1):
                    window = cjk[start : start + len(stem)]
                    if _hamming_distance(stem, window) == 1:
                        best_fuzzy = {
                            "line": line["line"], "text": line["text"], "confidence": line["confidence"],
                            "matched": stem, "observed": window, "match_type": "zh_fuzzy_1",
                        }
                        break
        if best_fuzzy is not None:
            return "fuzzy", best_fuzzy
        return None, None

    @staticmethod
    def _match_en_token(
        token: str, lines: list[dict], field: str, cfg: BottleLookupConfig
    ) -> tuple[str | None, dict | None]:
        best_prefix: dict | None = None
        for line in lines:
            if line["confidence"] < cfg.min_confidence:
                continue
            for obs in line["en_tokens"]:
                if obs == token:
                    return "exact", {
                        "line": line["line"], "text": line["text"], "confidence": line["confidence"],
                        "matched": token, "match_type": f"{field}_exact",
                    }
                if cfg.enable_en_prefix and len(obs) >= 5 and len(token) >= 5 and best_prefix is None:
                    if token.startswith(obs) or obs.startswith(token):
                        best_prefix = {
                            "line": line["line"], "text": line["text"], "confidence": line["confidence"],
                            "matched": token, "observed": obs, "match_type": f"{field}_prefix",
                        }
        if best_prefix is not None:
            return "prefix", best_prefix
        return None, None

    def _score_bottle_candidate(
        self,
        drug: IndexedDrug,
        lines: list[dict],
        ocr_strengths: set[tuple[str, float]],
        ocr_form: str,
        cfg: BottleLookupConfig,
    ) -> dict[str, Any] | None:
        evidence: list[dict] = []
        zh_exact = False
        zh_fuzzy = False
        trade_exact = False
        trade_prefix = False
        matched_ingredients: list[str] = []
        partial_ingredients: list[str] = []

        for stem in drug.zh_stems:
            kind, ev = self._match_zh_stem(stem, lines, cfg)
            if kind == "exact":
                zh_exact = zh_exact or len(stem) >= 3
                evidence.append(ev)  # type: ignore[arg-type]
                break
            if kind == "fuzzy":
                zh_fuzzy = True
                evidence.append(ev)  # type: ignore[arg-type]
                break

        for token in drug.trade_tokens:
            if len(token) < 5:
                continue
            kind, ev = self._match_en_token(token, lines, "trade", cfg)
            if kind == "exact":
                trade_exact = True
                evidence.append(ev)  # type: ignore[arg-type]
            elif kind == "prefix":
                trade_prefix = True
                evidence.append(ev)  # type: ignore[arg-type]

        if cfg.enable_ingredients:
            for token in drug.ingredient_tokens:
                if len(token) < 5:
                    continue
                kind, ev = self._match_en_token(token, lines, "ingredient", cfg)
                if kind == "exact":
                    matched_ingredients.append(token)
                    evidence.append(ev)  # type: ignore[arg-type]
                elif kind == "prefix":
                    partial_ingredients.append(token)
                    evidence.append(ev)  # type: ignore[arg-type]

        if not (zh_exact or zh_fuzzy or trade_exact or trade_prefix or matched_ingredients):
            return None
        if not (zh_exact or trade_exact or matched_ingredients):
            if not (zh_fuzzy and (trade_prefix or partial_ingredients)):
                return None

        matched_strengths = (
            [obs for obs in ocr_strengths if any(strengths_match(obs, ds) for ds in drug.strengths)]
            if cfg.enable_strengths
            else []
        )
        non_vol_matched = [s for s in matched_strengths if s[0] != "ml"]
        db_non_vol = [s for s in drug.strengths if s[0] != "ml"]
        ocr_non_vol = [s for s in ocr_strengths if s[0] != "ml"]

        distinct_ing_total = len([t for t in drug.ingredient_tokens if len(t) >= 5])
        ing_coverage = (len(matched_ingredients) / distinct_ing_total) if distinct_ing_total else 0.0

        score = 0.0
        if zh_exact:
            score += 50.0
        elif zh_fuzzy:
            score += 22.0
        if trade_exact:
            score += 40.0
        elif trade_prefix:
            score += 14.0
        score += 26.0 * len(matched_ingredients)
        score += 8.0 * len(partial_ingredients)
        if distinct_ing_total > 0 and len(matched_ingredients) == distinct_ing_total:
            score += 15.0
        if cfg.enable_strengths:
            if non_vol_matched:
                score += 18.0 * min(len(non_vol_matched), 3)
                if db_non_vol and all(any(strengths_match(ds, obs) for obs in ocr_non_vol) for ds in db_non_vol):
                    score += 10.0
            elif db_non_vol and ocr_non_vol:
                score -= 15.0

        form_conflict = False
        if cfg.enable_dosage_form_filter:
            if ocr_form == "injectable":
                if drug.dosage_form == "injectable":
                    score += 15.0
                elif drug.dosage_form in ("oral", "topical"):
                    score -= 45.0
                    form_conflict = True
            elif ocr_form in ("oral", "topical") and drug.dosage_form == "injectable":
                score -= 30.0
                form_conflict = True

        if score < cfg.min_candidate_score:
            return None

        has_brand = zh_exact or trade_exact or (zh_fuzzy and (trade_prefix or bool(matched_ingredients)))
        return {
            **drug.row,
            "dosage_form": drug.dosage_form,
            "score": round(score, 2),
            "match_signals": {
                "zh_exact": zh_exact,
                "zh_fuzzy": zh_fuzzy,
                "trade_exact": trade_exact,
                "trade_prefix": trade_prefix,
                "matched_ingredients": matched_ingredients,
                "ingredient_coverage": round(ing_coverage, 3),
                "matched_strengths": [f"{v:g} {u}" for u, v in sorted(matched_strengths)],
                "form_conflict": form_conflict,
                "has_brand_signal": has_brand,
            },
            "evidence": evidence,
        }

    def match_bottle(
        self,
        raw_lines: list[dict[str, Any]],
        *,
        ocr_status: str = "recognized",
        focus_status: str = "passed",
        config: BottleLookupConfig | None = None,
    ) -> dict[str, Any]:
        """Match bottle OCR lines against CYCH drugs table under conservative safety rules."""
        cfg = config or BottleLookupConfig()
        base: dict[str, Any] = {
            "ocr_status": ocr_status,
            "focus_status": focus_status,
            "method": None,
            "ocr_dosage_form": None,
            "ocr_strengths": [],
            "candidates": [],
        }
        if ocr_status != "recognized":
            return {**base, "status": "skipped", "reason": "ocr_not_recognized"}

        lines = [
            {
                "line": idx,
                "text": row["text"],
                "confidence": float(row["confidence"]),
                "cjk": cjk_only(row["text"]),
                "en_tokens": split_en_tokens(row["text"]),
            }
            for idx, row in enumerate(raw_lines, 1)
        ]
        high_conf_text = " ".join(l["text"] for l in lines if l["confidence"] >= cfg.fuzzy_confidence)
        ocr_strengths = extract_strengths(high_conf_text) if cfg.enable_strengths else set()
        ocr_form = classify_dosage_form(high_conf_text, high_conf_text)
        base["ocr_dosage_form"] = ocr_form
        base["ocr_strengths"] = [f"{v:g} {u}" for u, v in sorted(ocr_strengths)]

        scored = [
            cand
            for drug in self.drugs
            if (cand := self._score_bottle_candidate(drug, lines, ocr_strengths, ocr_form, cfg)) is not None
        ]
        if not scored:
            return {**base, "status": "not_found", "reason": "no_database_match"}

        scored.sort(key=lambda item: (-item["score"], item["drug_serial"]))
        top = scored[0]
        base["candidates"] = [c for c in scored if top["score"] - c["score"] <= 25.0][:5]

        sig = top["match_signals"]
        has_brand = sig["has_brand_signal"]
        has_ing = bool(sig["matched_ingredients"])
        has_strength = any(not s.endswith(" ml") for s in sig["matched_strengths"])

        if has_brand and has_ing:
            base["method"] = "brand_and_ingredient"
        elif has_brand:
            base["method"] = "brand"
        else:
            base["method"] = "ingredient"

        if focus_status == "review":
            return {**base, "status": "review", "reason": "focus_needs_review"}
        if sig["form_conflict"]:
            return {**base, "status": "review", "reason": "dosage_form_conflict"}
        if not has_brand:
            return {**base, "status": "review", "reason": "ingredient_match_only"}

        runner_up = scored[1] if len(scored) > 1 else None
        if runner_up is not None and (top["score"] - runner_up["score"]) < cfg.auto_match_margin:
            return {**base, "status": "review", "reason": "multiple_close_candidates"}

        strong_match = (
            (sig["zh_exact"] and (sig["trade_exact"] or has_ing or has_strength))
            or (sig["trade_exact"] and has_ing and has_strength)
            or (sig["zh_fuzzy"] and has_ing and has_strength)
        )
        if strong_match:
            return {**base, "status": "matched", "reason": "unique_corroborated_match"}
        return {**base, "status": "review", "reason": "partial_name_evidence"}
