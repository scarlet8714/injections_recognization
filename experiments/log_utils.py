"""Cross-host conflict-free lightweight experiment summary logger.

Writes one small JSON summary per experiment into a categorized subfolder:
    experiments/logs/<category>/YYYYMMDD_HHMMSS_<sanitized-hostname>_<tag>.json

Categories map 1-to-1 to thesis experimental sections:
    - return_form : return-form parsing & ablation (deskew, cell_crop, MRN, catalog)
    - acquisition : localization, focus scanning, platform vs roller vs RL
    - recognition : bottle OCR, catalog lookup, DINO, OCR+DINO fusion
    - end_to_end  : full pipeline benchmarks & cross-strategy system comparison
"""

from __future__ import annotations

import json
import platform
import re
import socket
from datetime import datetime
from pathlib import Path
from typing import Any

LOGS_DIR = Path(__file__).resolve().parent / "logs"
EXPERIMENT_CATEGORIES = ("return_form", "acquisition", "recognition", "end_to_end")


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "-", value.strip()).strip("-")
    return cleaned or "unknown"


def save_experiment_log(
    category: str,
    tag: str,
    *,
    config: dict[str, Any],
    metrics: dict[str, Any],
    notes: str = "",
    timestamp: datetime | None = None,
    logs_dir: Path = LOGS_DIR,
) -> Path:
    """Save a lightweight, Git-friendly experiment summary JSON under its category folder."""
    if category not in EXPERIMENT_CATEGORIES:
        raise ValueError(f"Unknown category '{category}'. Expected one of: {EXPERIMENT_CATEGORIES}")
    now = timestamp or datetime.now().astimezone()
    host = _slug(socket.gethostname())
    safe_tag = _slug(tag)
    target_dir = logs_dir / category
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / f"{now.strftime('%Y%m%d_%H%M%S')}_{host}_{safe_tag}.json"

    payload = {
        "category": category,
        "timestamp": now.isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "platform": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "tag": tag,
        "config": config,
        "metrics": metrics,
        "notes": notes,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path
