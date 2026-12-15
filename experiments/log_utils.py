"""Cross-host conflict-free lightweight experiment summary logger.

Writes one small JSON summary per experiment into experiments/logs/ using:
    YYYYMMDD_HHMMSS_<sanitized-hostname>_<tag>.json

Because each host/run produces its own unique filename, multiple machines
(Windows dev PC, laptop, Jetson) can commit and push logs without merge conflicts.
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


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "-", value.strip()).strip("-")
    return cleaned or "unknown"


def save_experiment_log(
    tag: str,
    *,
    config: dict[str, Any],
    metrics: dict[str, Any],
    notes: str = "",
    timestamp: datetime | None = None,
    logs_dir: Path = LOGS_DIR,
) -> Path:
    """Save a lightweight, Git-friendly experiment summary JSON."""
    now = timestamp or datetime.now().astimezone()
    host = _slug(socket.gethostname())
    safe_tag = _slug(tag)
    filename = f"{now.strftime('%Y%m%d_%H%M%S')}_{host}_{safe_tag}.json"
    logs_dir.mkdir(parents=True, exist_ok=True)
    path = logs_dir / filename

    payload = {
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
