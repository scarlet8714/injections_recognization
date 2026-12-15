"""Abstract interface for bottle recognition strategies (OCR-only, DINO-only, OCR+DINO)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from src.core.catalog.catalog import DrugCatalog
from src.core.models import BottleEvidence, BottleView


class RecognitionStrategy(ABC):
    name: str

    @abstractmethod
    def identify(
        self,
        views: list[BottleView],
        catalog: DrugCatalog,
        *,
        artifact_dir: Path | None = None,
    ) -> BottleEvidence:
        """Identify one physical bottle from one or more captured BottleViews."""
        ...
