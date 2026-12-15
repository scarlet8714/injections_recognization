"""OCR-only bottle recognition strategy backed by PPOCRv6Engine + DrugCatalog."""

from __future__ import annotations

from pathlib import Path

from src.core.catalog.catalog import BottleLookupConfig, DrugCatalog
from src.core.models import BottleEvidence, BottleView
from src.core.ocr.engine import PPOCRv6Engine
from src.hardware.camera import read_image
from src.strategies.recognition.base import RecognitionStrategy


class OcrOnlyRecognition(RecognitionStrategy):
    """Identify a bottle by aggregating PP-OCRv6 text across 1..N views and querying DrugCatalog."""

    name = "ocr_only"

    def __init__(
        self,
        ocr_engine: PPOCRv6Engine,
        lookup_config: BottleLookupConfig | None = None,
        *,
        include_focus_review: bool = False,
    ):
        self.ocr = ocr_engine
        self.lookup_config = lookup_config or BottleLookupConfig()
        self.include_focus_review = include_focus_review

    def identify(
        self,
        views: list[BottleView],
        catalog: DrugCatalog,
        *,
        artifact_dir: Path | None = None,
    ) -> BottleEvidence:
        if not views:
            raise ValueError("At least one BottleView is required for bottle identification.")

        bottle_id = views[0].bottle_id
        eligible = [v for v in views if v.focus_status == "passed" or self.include_focus_review]
        if not eligible:
            return BottleEvidence(
                bottle_id=bottle_id,
                status="skipped",
                reason="focus_needs_review",
                method=None,
                strategy=self.name,
                views=views,
            )

        all_lines: list[dict] = []
        any_focus_review = any(v.focus_status == "review" for v in eligible)
        for v_idx, view in enumerate(eligible):
            image = read_image(view.image_path)
            save_sub = (artifact_dir / f"bottle_{bottle_id:02d}_v{v_idx:02d}") if artifact_dir else None
            tokens = self.ocr.read(image, min_score=0.0, artifact_dir=save_sub)
            for tok in tokens:
                all_lines.append({
                    "text": tok.text,
                    "confidence": tok.score,
                    "polygon": [[round(x, 1), round(y, 1)] for x, y in tok.points],
                    "view_index": view.view_index,
                })

        if not all_lines:
            return BottleEvidence(
                bottle_id=bottle_id,
                status="not_found",
                reason="no_ocr_text",
                method=None,
                strategy=self.name,
                views=views,
            )

        focus_status = "review" if any_focus_review else "passed"
        match = catalog.match_bottle(
            all_lines,
            ocr_status="recognized",
            focus_status=focus_status,
            config=self.lookup_config,
        )
        return BottleEvidence(
            bottle_id=bottle_id,
            status=match["status"],
            reason=match["reason"],
            method=match["method"],
            strategy=self.name,
            views=views,
            ocr_lines=all_lines,
            ocr_dosage_form=match["ocr_dosage_form"],
            ocr_strengths=match["ocr_strengths"],
            candidates=match["candidates"],
        )
