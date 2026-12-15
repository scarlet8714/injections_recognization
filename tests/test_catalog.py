"""Offline unit tests for the unified CYCH DrugCatalog (both form and bottle lookup)."""

from __future__ import annotations

import unittest

from src.core.catalog.catalog import (
    BottleLookupConfig,
    DrugCatalog,
    extract_strengths,
    extract_zh_stems,
    split_en_tokens,
)


def make_lines(pairs: list[tuple[str, float]]) -> list[dict]:
    return [{"text": text, "confidence": conf} for text, conf in pairs]


class CatalogHelperTests(unittest.TestCase):
    def test_strength_unit_normalization(self):
        self.assertIn(("mg", 750.0), extract_strengths("(as sodium) salt 750mg (potency)"))
        self.assertIn(("mg", 600.0), extract_strengths("600 毫克"))
        self.assertIn(("mg", 1200.0), extract_strengths("1.2 g"))
        self.assertIn(("mg", 5.0), extract_strengths("靜脈輸液 5 毫克/毫升"))
        self.assertEqual(extract_strengths("保存於 25°C 以下，3小時內使用"), set())

    def test_zh_stem_stripping(self):
        self.assertEqual(extract_zh_stems("賜福樂信注射劑")[0], "賜福樂信")
        self.assertEqual(extract_zh_stems("佐淨菌靜脈輸液")[0], "佐淨菌")
        self.assertEqual(extract_zh_stems("專案進口無中文名"), [])

    def test_camelcase_english_splitting(self):
        self.assertIn("cefuroxime", split_en_tokens("CefuroximeInjectia"))
        self.assertNotIn("injection", split_en_tokens("Powder for Injection"))


class UnifiedCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = DrugCatalog()

    # --- Bottle-side lookup ---
    def test_bottle_exact_brand_ingredient_strength_cefuroxime(self):
        res = self.catalog.match_bottle(make_lines([
            ("賜福樂信注射劑", 0.97),
            ("CefuroximeInjectia", 0.95),
            ("(as sodium) salt 750mg (potency)", 0.95),
        ]))
        self.assertEqual(res["status"], "matched")
        self.assertEqual(res["candidates"][0]["drug_serial1"], "0609I")

    def test_bottle_fuzzy_zh_typo_with_ingredient_and_form_filters_out_tablet(self):
        lines = make_lines([
            ("佐浮菌®青", 0.88),
            ("靜脈輸液 5 毫克/毫升 Leflo", 0.85),
            ("Each ml contains : Levofloxacin hemihydrate 5.1", 0.96),
            ("(eq. to Levofloxacin 5 mg)", 0.95),
        ])
        res = self.catalog.match_bottle(lines)
        self.assertEqual(res["status"], "matched")
        self.assertEqual(res["candidates"][0]["drug_serial1"], "14141")

        # Ablation: disabling fuzzy zh + en prefix drops brand confirmation -> review (ingredient_match_only)
        ablated = self.catalog.match_bottle(
            lines, config=BottleLookupConfig(enable_zh_fuzzy=False, enable_en_prefix=False)
        )
        self.assertEqual(ablated["status"], "review")
        self.assertEqual(ablated["reason"], "ingredient_match_only")

    def test_bottle_midline_english_trade_matches_without_zh_brand(self):
        res = self.catalog.match_bottle(make_lines([
            ("靜脈輸液 5 毫克/毫升 Leflodal", 0.95),
            ("(eq. to Levofloxacin 5 mg)", 0.98),
        ]))
        self.assertEqual(res["status"], "matched")
        self.assertEqual(res["candidates"][0]["drug_serial1"], "14141")

    def test_bottle_different_brand_combo_ingredients_flags_review(self):
        res = self.catalog.match_bottle(make_lines([
            ("艾莫斯克", 1.0),
            ("AmoClav IV Powder for Injection", 0.93),
            ("Amoxicillin....", 0.90),
            ("500mg", 0.99),
            ("Clavulanic acid 100mg", 0.96),
        ]))
        self.assertEqual(res["status"], "review")
        self.assertEqual(res["reason"], "ingredient_match_only")
        self.assertEqual(res["candidates"][0]["drug_serial1"], "0710I")

    def test_bottle_bilingual_brand_dynastat(self):
        res = self.catalog.match_bottle(make_lines([
            ("得術泰", 0.96),
            ("Dynastat", 0.98),
            ("Powder for Solution for Injection", 0.95),
        ]))
        self.assertEqual(res["status"], "matched")
        self.assertEqual(res["candidates"][0]["drug_serial1"], "2746I")

    def test_bottle_backside_lot_only_returns_not_found(self):
        res = self.catalog.match_bottle(make_lines([
            ("1 Vial", 0.97), ("600", 1.0), ("毫克", 0.99),
            ("Lot No.: P31-0051", 0.97), ("中國化學製藥股份有限公司", 0.99),
        ]))
        self.assertEqual(res["status"], "not_found")

    def test_bottle_focus_review_blocks_auto_match(self):
        res = self.catalog.match_bottle(
            make_lines([("賜福樂信注射劑", 0.97), ("Cefuroxime", 0.95), ("750mg", 0.95)]),
            focus_status="review",
        )
        self.assertEqual(res["status"], "review")
        self.assertEqual(res["reason"], "focus_needs_review")

    # --- Return-form lookup ---
    def test_form_printed_code_cross_checks_name_and_resolves(self):
        res = self.catalog.match_form_item(
            "(針)Lasix 20mg 2mL inj(Rasitol)",
            code_value="LASII",
            code_score=0.999,
            dosage_value="支",
            dosage_score=0.999,
        )
        self.assertEqual(res["status"], "matched_code")
        self.assertEqual(res["resolved"]["formulary_number"], "4105I")

    def test_form_code_name_conflict_blocks_auto_resolve(self):
        res = self.catalog.match_form_item(
            "Gaster 20mg tab",  # Wrong drug name for LASII code!
            code_value="LASII",
            code_score=0.999,
        )
        self.assertEqual(res["status"], "code_name_conflict")
        self.assertIsNone(res["resolved"])

    def test_form_name_only_never_auto_resolves(self):
        res = self.catalog.match_form_item("Lasix 20mg 2mL inj", code_value=None)
        self.assertEqual(res["status"], "name_candidates")
        self.assertIsNone(res["resolved"])
        self.assertGreaterEqual(res["candidate_count"], 1)


if __name__ == "__main__":
    unittest.main()
