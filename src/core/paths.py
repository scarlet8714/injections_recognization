"""Project-wide canonical filesystem paths."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DATABASE_PATH = DATA_DIR / "database" / "medicines.sqlite3"
MODELS_DIR = DATA_DIR / "models"
DATASET_DIR = DATA_DIR / "dataset"
RUNS_DIR = PROJECT_ROOT / "runs"
DOCS_DIR = PROJECT_ROOT / "docs"
DEFAULT_YOLO_CHECKPOINT = MODELS_DIR / "yolo11n_bottles.pt"
