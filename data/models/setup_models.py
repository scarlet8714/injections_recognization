"""Download and verify required local model weights in canonical data/models/ paths.

Usage:
    python data/models/setup_models.py          # Download missing official models
    python data/models/setup_models.py --check  # Verify all expected files without downloading
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent

YOLO_PRETRAINED_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"
PADDLE_BASE_URL = "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0"
PADDLE_MODELS = ("PP-OCRv6_small_det", "PP-OCRv6_small_rec")
PADDLE_REQUIRED_FILES = ("inference.json", "inference.pdiparams", "inference.yml")


def sha256_prefix(path: Path, length: int = 12) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:length]


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".download")
    print(f"Downloading {url} -> {dest.name} ...", flush=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out)
        tmp.replace(dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def ensure_yolo_pretrained(check_only: bool) -> bool:
    target = MODELS_DIR / "yolo11n.pt"
    if target.is_file():
        print(f"[OK]   {target.name} ({target.stat().st_size / 1e6:.2f} MB, sha256={sha256_prefix(target)})")
        return True
    if check_only:
        print(f"[MISS] {target.name} (official COCO pretrained base)")
        return False
    download_file(YOLO_PRETRAINED_URL, target)
    print(f"[OK]   {target.name} downloaded.")
    return True


def ensure_paddle_model(name: str, check_only: bool) -> bool:
    target_dir = MODELS_DIR / f"{name}_infer"
    if all((target_dir / f).is_file() for f in PADDLE_REQUIRED_FILES):
        params = target_dir / "inference.pdiparams"
        print(f"[OK]   {target_dir.name}/ ({params.stat().st_size / 1e6:.2f} MB, sha256={sha256_prefix(params)})")
        return True
    if check_only:
        print(f"[MISS] {target_dir.name}/")
        return False
    archive = MODELS_DIR / f"{name}_infer.tar"
    try:
        download_file(f"{PADDLE_BASE_URL}/{name}_infer.tar", archive)
        print(f"Extracting {archive.name} ...", flush=True)
        with tarfile.open(archive, "r:*") as tf:
            tf.extractall(MODELS_DIR)
    finally:
        archive.unlink(missing_ok=True)
    if not all((target_dir / f).is_file() for f in PADDLE_REQUIRED_FILES):
        raise RuntimeError(f"Extraction succeeded but required files missing in {target_dir}")
    print(f"[OK]   {target_dir.name}/ ready.")
    return True


def check_custom_detector() -> bool:
    custom = MODELS_DIR / "yolo11n_bottles.pt"
    if custom.is_file():
        print(f"[OK]   {custom.name} ({custom.stat().st_size / 1e6:.2f} MB, sha256={sha256_prefix(custom)})")
        return True
    print(
        f"[MISS] {custom.name} (project fine-tuned bottle detector)\n"
        "       -> Copy yolo11n_bottles.pt from your training machine into data/models/,\n"
        "          OR train locally via: python -m experiments.train_yolo"
    )
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify model files without downloading")
    args = parser.parse_args()

    ok = True
    ok &= ensure_yolo_pretrained(args.check)
    for name in PADDLE_MODELS:
        ok &= ensure_paddle_model(name, args.check)
    custom_ok = check_custom_detector()
    if not ok:
        return 1
    if not custom_ok:
        print("\nOfficial models ready. Provide data/models/yolo11n_bottles.pt before running live bottle detection.")
        return 2 if args.check else 0
    print("\nAll models are installed in canonical locations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
