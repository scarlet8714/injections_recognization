"""Centralized parameters and ablation switches for printed return-form parsing."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ReturnFormConfig:
    """Explainable geometric/confidence parameters and ablation switches."""

    # --- Ablation switches ---
    enable_auto_rotate: bool = True  # Try 0/90/180/270 deg when orientation is unknown
    enable_deskew: bool = True  # Use row_y = y - slope * x to align tilted tables
    enable_cell_crop: bool = True  # Two-stage crop+zoom rescue when page OCR misses a short digit
    enable_catalog_verify: bool = True  # Cross-check extracted items against CYCH SQLite catalog

    # --- Image normalization ---
    min_long_edge: int = 1450  # Upscale small photos so thin digits remain legible
    max_long_edge: int = 2400  # Cap oversized photos to keep OCR latency bounded

    # --- Layout & geometry ---
    min_token_score: float = 0.38  # Minimum page OCR confidence to keep a token
    early_stop_layout_strength: float = 5.8  # Stop rotation search once table headers are confident
    max_table_slope: float = 0.23  # Reject extreme angles (~13 deg) from slope median
    header_band_ratio: float = 0.022  # Max vertical deviation (fraction of height) for same header row
    row_cluster_height_ratio: float = 0.034  # Max vertical gap (fraction of height) within one item row
    narrow_col_half_ratio: float = 0.055  # Half-width cap (fraction of width) for qty/unit columns

    # --- Confidence & review thresholds ---
    min_drug_name_score: float = 0.78  # Below this, flag drug_name_review
    min_quantity_score: float = 0.80  # Below this, flag quantity review
    min_cell_crop_score: float = 0.82  # Minimum rec-only confidence to accept a rescued digit

    def to_dict(self) -> dict:
        return asdict(self)
