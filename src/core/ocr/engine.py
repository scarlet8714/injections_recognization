"""Unified local PP-OCRv6 engine serving both bottle labels and return forms.

Supports automatic GPU/CPU device selection (device="auto") and keeps a single
warm model pair in memory. Provides both full-image OCR (det + rec) and
recognition-only single-cell OCR (rec only) for two-stage cell_crop rescue.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from src.core.models import TextToken
from src.core.paths import MODELS_DIR
from src.hardware.camera import save_image

DETECTION_MODEL = "PP-OCRv6_small_det"
RECOGNITION_MODEL = "PP-OCRv6_small_rec"


def ensure_windows_torch_before_paddle() -> None:
    """Import Torch before Paddle on Windows to avoid shm.dll WinError 127."""
    if sys.platform == "win32" and importlib.util.find_spec("torch") is not None:
        import torch  # noqa: F401


def resolve_ocr_device(requested: str = "auto") -> str:
    """Resolve 'auto' to 'gpu:0' when Paddle CUDA GPU is available, else 'cpu'."""
    ensure_windows_torch_before_paddle()
    if requested != "auto":
        return requested
    import paddle

    try:
        if paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0:
            return "gpu:0"
    except Exception:
        pass
    return "cpu"


class PPOCRv6Engine:
    """Warm reusable PP-OCRv6 small engine for detection+recognition and rec-only crops."""

    name = "ppocrv6"

    def __init__(
        self,
        device: str = "auto",
        models_dir: Path = MODELS_DIR,
        cpu_threads: int = 4,
    ):
        self.models_dir = Path(models_dir)
        self.det_dir = self.models_dir / f"{DETECTION_MODEL}_infer"
        self.rec_dir = self.models_dir / f"{RECOGNITION_MODEL}_infer"
        for path in (self.det_dir, self.rec_dir):
            if not all((path / f).is_file() for f in ("inference.json", "inference.pdiparams", "inference.yml")):
                raise FileNotFoundError(f"Missing PP-OCRv6 inference files in {path}")

        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(self.models_dir / "paddlex_cache"))

        self.device = resolve_ocr_device(device)
        self.cpu_threads = cpu_threads
        from paddleocr import PaddleOCR, TextRecognition

        self._ocr = PaddleOCR(
            text_detection_model_name=DETECTION_MODEL,
            text_detection_model_dir=str(self.det_dir),
            text_recognition_model_name=RECOGNITION_MODEL,
            text_recognition_model_dir=str(self.rec_dir),
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            device=self.device,
            cpu_threads=cpu_threads,
            enable_mkldnn=False,
        )
        self._rec_only = TextRecognition(
            model_name=RECOGNITION_MODEL,
            model_dir=str(self.rec_dir),
            device=self.device,
            cpu_threads=cpu_threads,
            enable_mkldnn=False,
        )

    def warmup(self) -> None:
        """Run one tiny dummy pass so first live inference has no JIT/graph overhead."""
        dummy = np.full((64, 160, 3), 255, dtype=np.uint8)
        _ = self._ocr.predict(dummy, text_rec_score_thresh=0.0)
        _ = list(self._rec_only.predict(dummy))

    def read(
        self,
        image: np.ndarray,
        *,
        min_score: float = 0.0,
        artifact_dir: Path | None = None,
    ) -> list[TextToken]:
        """Run full detection + recognition and return TextTokens."""
        (result,) = self._ocr.predict(image, text_rec_score_thresh=min_score)
        data = result.json["res"]
        tokens: list[TextToken] = []
        for text, score, poly in zip(data["rec_texts"], data["rec_scores"], data["rec_polys"], strict=True):
            cleaned = text.strip()
            if not cleaned or float(score) < min_score:
                continue
            pts = tuple((float(pt[0]), float(pt[1])) for pt in poly)
            tokens.append(TextToken(cleaned, float(score), pts, method="page_ocr"))

        if artifact_dir is not None:
            artifact_dir.mkdir(parents=True, exist_ok=True)
            result.save_to_json(str(artifact_dir / "paddle_result.json"), ensure_ascii=False)
            annotated = image.copy()
            for idx, tok in enumerate(tokens, 1):
                polygon = np.asarray(tok.points, dtype=np.int32)
                cv2.polylines(annotated, [polygon], True, (0, 190, 255), 2, cv2.LINE_AA)
                x, y = map(int, polygon[0])
                cv2.putText(
                    annotated,
                    str(idx),
                    (max(0, x), max(12, y)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (255, 130, 0),
                    1,
                    cv2.LINE_AA,
                )
            save_image(artifact_dir / "annotated.png", annotated)
            (artifact_dir / "recognized.txt").write_text(
                "\n".join(f"{idx}\t{tok.score:.3f}\t{tok.text}" for idx, tok in enumerate(tokens, 1)),
                encoding="utf-8",
            )
        return tokens

    def read_crop(self, crop_bgr: np.ndarray) -> tuple[str, float] | None:
        """Recognition-only inference on a pre-cropped single text cell (for cell_crop rescue)."""
        outputs = list(self._rec_only.predict(crop_bgr))
        if not outputs:
            return None
        res = outputs[0].json["res"]
        text = str(res.get("rec_text", "")).strip()
        score = float(res.get("rec_score", 0.0))
        if not text:
            return None
        return text, score
