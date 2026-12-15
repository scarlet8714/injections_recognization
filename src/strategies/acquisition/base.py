"""Abstract interface for bottle image acquisition strategies.

All physical acquisition mechanisms (static platform, manual rotation, 360-deg
roller sweep, RL active positioning) implement this interface and return
standard BottleView records so downstream recognition and reconciliation remain
completely unchanged across experiments.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from src.core.models import BottleView


class AcquisitionStrategy(ABC):
    name: str

    @abstractmethod
    def capture(self, expected: int, output_dir: Path) -> list[BottleView]:
        """Acquire focused views for all bottles on the platform."""
        ...
