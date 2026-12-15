"""Offline unit tests for clean printed return-form parser (MRN, deskew, cell_crop ablation)."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from src.core.catalog.catalog import DrugCatalog
from src.core.models import TextToken
from src.core.return_form.config import ReturnFormConfig
from src.core.return_form.parser import ReturnFormParser


def box_token(text: str, x1: float, y1: float, x2: float, y2: float, score: float = 0.99) -> TextToken:
    return TextToken(text, score, ((x1, y1), (x2, y1), (x2, y2), (x1, y2)))


class StubOcrEngine:
    name = "stub"

    def __init__(self, tokens: list[TextToken], crop_reply: tuple[str, float] | None = ("1", 0.97)):
        self._tokens = tokens
        self._crop_reply = crop_reply
        self.crop_calls = 0

    def read(self, _image: np.ndarray, *, min_score: float = 0.0) -> list[TextToken]:
        return [t for t in self._tokens if t.score >= min_score]

    def read_crop(self, _crop_bgr: np.ndarray) -> tuple[str, float] | None:
        self.crop_calls += 1
        return self._crop_reply


def make_dot_matrix_tokens(*, merged_mrn: bool = True, include_actual_line2: bool = True) -> list[TextToken]:
    tokens = [
        box_token("退藥申請單", 160, 120, 420, 165),
        box_token("開單日期：115-11-12", 160, 220, 480, 255),
        box_token("表單序號：0000012345", 160, 295, 500, 330),
        # Merged header token tests Token.span splitting!
        box_token("處置代碼", 240, 360, 360, 392),
        box_token("處置名稱", 440, 360, 560, 392),
        box_token("數量", 970, 360, 1060, 392),
        box_token("單位", 1090, 360, 1150, 392),
        box_token("實際退藥量備註", 1195, 360, 1440, 392),
        # Line 1: quantity mismatch (declared 2 vs actual 3)
        box_token("LASII", 245, 410, 330, 440),
        box_token("(針)Lasix 20mg 2mL inj(Rasitol)", 445, 410, 840, 442),
        box_token("2", 1005, 410, 1025, 438),
        box_token("支", 1102, 410, 1140, 442),
        box_token("3", 1255, 410, 1278, 438),
        # Line 2: optionally omit actual_quantity to test cell_crop ablation
        box_token("THROT", 245, 490, 350, 520),
        box_token("Through 20mg tab", 445, 490, 670, 522),
        box_token("1", 1008, 490, 1024, 516),
        box_token("粒", 1102, 490, 1140, 522),
        # Footer marker
        box_token("退藥數量不符原因", 160, 650, 400, 680),
        # Random non-table noise below footer should be ignored without hardcoded brand lists
        box_token("RANDOM_PEN_BRAND_9999", 500, 800, 750, 830),
    ]
    if merged_mrn:
        tokens.append(box_token("病歷號：00002345", 1100, 220, 1380, 255))
    else:
        tokens.append(box_token("病歷號：", 1100, 220, 1220, 255))
        tokens.append(box_token("00002345", 1228, 220, 1380, 255))
    if include_actual_line2:
        tokens.append(box_token("1", 1260, 490, 1275, 516))
    return tokens


class ReturnFormParserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = DrugCatalog()

    def test_parses_mrn_date_form_number_and_items_with_merged_mrn(self):
        img = np.full((1080, 1920, 3), 245, dtype=np.uint8)
        ocr = StubOcrEngine(make_dot_matrix_tokens(merged_mrn=True, include_actual_line2=True))
        cfg = ReturnFormConfig(enable_auto_rotate=False, enable_cell_crop=False)
        manifest = ReturnFormParser(ocr, self.catalog, cfg).parse(img, source_name="test.png")

        self.assertEqual(manifest.layout_type, "dot_matrix")
        self.assertEqual(manifest.mrn.value, "00002345")
        self.assertEqual(manifest.issued_date.value, "2026-11-12")
        self.assertEqual(manifest.form_number.value, "0000012345")
        self.assertEqual(len(manifest.items), 2)
        self.assertEqual(manifest.items[0].catalog["resolved"]["formulary_number"], "4105I")
        self.assertIn("quantity_mismatch", manifest.items[0].review)
        self.assertEqual(manifest.items[1].catalog["resolved"]["formulary_number"], "5313T")

    def test_parses_split_mrn_label_and_value_tokens(self):
        img = np.full((1080, 1920, 3), 245, dtype=np.uint8)
        ocr = StubOcrEngine(make_dot_matrix_tokens(merged_mrn=False, include_actual_line2=True))
        cfg = ReturnFormConfig(enable_auto_rotate=False, enable_cell_crop=False)
        manifest = ReturnFormParser(ocr, self.catalog, cfg).parse(img)
        self.assertIsNotNone(manifest.mrn)
        self.assertEqual(manifest.mrn.value, "00002345")

    def test_cell_crop_ablation_switch_rescues_missing_digit(self):
        # Draw a dark thin vertical stroke ('1') at the exact Line 2 actual_dot cell position
        img = np.full((1080, 1920, 3), 245, dtype=np.uint8)
        cv2.line(img, (1266, 492), (1266, 520), (140, 40, 20), 3)

        tokens = make_dot_matrix_tokens(merged_mrn=True, include_actual_line2=False)

        # With cell_crop OFF -> Line 2 actual_quantity stays unread
        ocr_off = StubOcrEngine(tokens)
        manifest_off = ReturnFormParser(
            ocr_off, self.catalog, ReturnFormConfig(enable_auto_rotate=False, enable_cell_crop=False)
        ).parse(img)
        self.assertIsNone(manifest_off.items[1].actual_quantity)
        self.assertEqual(manifest_off.items[1].actual_quantity_status, "unread")
        self.assertEqual(ocr_off.crop_calls, 0)

        # With cell_crop ON -> Line 2 actual_quantity rescued via read_crop!
        ocr_on = StubOcrEngine(tokens, crop_reply=("1", 0.97))
        manifest_on = ReturnFormParser(
            ocr_on, self.catalog, ReturnFormConfig(enable_auto_rotate=False, enable_cell_crop=True)
        ).parse(img)
        self.assertEqual(ocr_on.crop_calls, 1)
        self.assertEqual(manifest_on.items[1].actual_quantity.value, 1)
        self.assertEqual(manifest_on.items[1].actual_quantity.method, "cell_crop")


if __name__ == "__main__":
    unittest.main()
