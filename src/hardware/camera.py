"""Cross-platform USB camera capture and image I/O helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROTATE_CODES = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def rotate_frame(frame: np.ndarray, angle: int) -> np.ndarray:
    """Rotate frame clockwise by 0, 90, 180, or 270 degrees."""
    if angle == 0:
        return frame
    code = ROTATE_CODES.get(angle)
    if code is None:
        raise ValueError(f"Unsupported rotation angle: {angle}. Use 0, 90, 180, or 270.")
    return cv2.rotate(frame, code)


def read_image(path: Path | str) -> np.ndarray:
    """Read an image file supporting Unicode paths on Windows and Linux."""
    path = Path(path)
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


def save_image(path: Path | str, image: np.ndarray) -> None:
    """Save an image file supporting Unicode paths on Windows and Linux."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Cannot encode image: {path}")
    data.tofile(path)


class UsbCamera:
    """Reusable USB webcam reader with optional rotation and cross-platform backend selection."""

    def __init__(self, index: int = 0, width: int = 1920, height: int = 1080, rotate: int = 0):
        if rotate not in (0, *ROTATE_CODES):
            raise ValueError(f"Unsupported rotation angle: {rotate}. Use 0, 90, 180, or 270.")
        self.index = index
        self.rotate = rotate
        if sys.platform == "win32":
            backend = cv2.CAP_DSHOW
        elif sys.platform.startswith("linux"):
            backend = cv2.CAP_V4L2
        else:
            backend = cv2.CAP_ANY
        self.capture = cv2.VideoCapture(index, backend)
        if not self.capture.isOpened():
            self.capture.release()
            raise RuntimeError(
                f"Cannot open USB camera index {index}. "
                "Close other camera applications or try --camera-index 1."
            )
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(
            f"USB camera {index}: {self.width}x{self.height}"
            + (f" (rotate={rotate})" if rotate else ""),
            flush=True,
        )

    def read(self) -> np.ndarray | None:
        ok, frame = self.capture.read()
        if not ok or frame is None:
            return None
        return rotate_frame(frame, self.rotate)

    def close(self) -> None:
        self.capture.release()

    def __enter__(self) -> UsbCamera:
        return self

    def __exit__(self, *_args) -> None:
        self.close()
