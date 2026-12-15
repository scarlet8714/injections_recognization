"""Camera focus controller abstraction and Windows DirectShow implementation.

Future Linux/Jetson deployments can implement FocusController via V4L2 without
modifying upstream focus scanning or acquisition strategies.
"""

from __future__ import annotations

import json
import queue
import subprocess
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

HELPER_EXE = Path(__file__).resolve().parent / "native" / "build" / "Release" / "focus_control.exe"
AUTOFOCUS_METHODS = ("autofocus", "fast-autofocus")
FOCUS_SEARCH_METHODS = ("full", "range", *AUTOFOCUS_METHODS)


@dataclass(frozen=True)
class FocusRange:
    """Discrete focus range reported by the camera driver (device units)."""

    minimum: int
    maximum: int
    step: int

    def __post_init__(self) -> None:
        if self.step <= 0 or self.maximum < self.minimum:
            raise ValueError("Camera reports an invalid focus range or step.")

    @property
    def count(self) -> int:
        return (self.maximum - self.minimum) // self.step + 1

    def value(self, index: int) -> int:
        return self.minimum + max(0, min(self.count - 1, index)) * self.step


class FocusController(ABC):
    """Hardware-agnostic interface for camera focus control."""

    focus_range: FocusRange
    initial: dict

    @abstractmethod
    def get(self) -> dict:
        ...

    @abstractmethod
    def set_manual(self, value: int) -> dict:
        ...

    @abstractmethod
    def set_auto(self, value: int) -> dict:
        ...

    def restore(self, state: dict) -> dict:
        if state["flags"] & 1:
            return self.set_auto(state["value"])
        return self.set_manual(state["value"])

    @abstractmethod
    def close(self) -> None:
        ...

    def __enter__(self) -> FocusController:
        return self

    def __exit__(self, *_args) -> None:
        self.close()


class DirectShowFocusController(FocusController):
    """Windows DirectShow focus controller via bundled native helper process."""

    def __init__(self, index: int = 0, helper_path: Path = HELPER_EXE):
        if not helper_path.is_file():
            raise RuntimeError(f"Missing {helper_path}. Build src/hardware/native first.")
        self.process = subprocess.Popen(
            [str(helper_path), str(index)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        self.responses: queue.Queue = queue.Queue()

        def receive() -> None:
            try:
                assert self.process.stdout is not None
                for line in self.process.stdout:
                    self.responses.put(line)
            finally:
                self.responses.put(None)

        self.receiver = threading.Thread(target=receive, daemon=True)
        self.receiver.start()
        try:
            self.initial = self._response()
            self.focus_range = FocusRange(
                self.initial["minimum"], self.initial["maximum"], self.initial["step"]
            )
        except BaseException:
            self.close()
            raise

    def _response(self) -> dict:
        try:
            line = self.responses.get(timeout=8)
        except queue.Empty as exc:
            raise RuntimeError("Focus control helper timed out.") from exc
        if line is None:
            raise RuntimeError("Focus control helper exited without a response.")
        reply = json.loads(line)
        if not reply.get("ok"):
            raise RuntimeError(reply.get("error", "Focus control failed"))
        return reply

    def _request(self, command: str) -> dict:
        try:
            assert self.process.stdin is not None
            self.process.stdin.write(command + "\n")
            self.process.stdin.flush()
        except (OSError, ValueError) as exc:
            raise RuntimeError("Focus control helper is no longer available.") from exc
        return self._response()

    def get(self) -> dict:
        return self._request("GET")

    def set_manual(self, value: int) -> dict:
        result = self._request(f"SET {value} 2")
        if result["value"] != value or result["flags"] != 2:
            raise RuntimeError(
                f"Focus readback mismatch: requested {value}, "
                f"received {result['value']}, flags={result['flags']}"
            )
        return result

    def set_auto(self, value: int) -> dict:
        result = self._request(f"SET {value} 1")
        if not result["flags"] & 1:
            raise RuntimeError("Camera did not enter autofocus mode.")
        return result

    def close(self) -> None:
        if self.process.poll() is None:
            try:
                assert self.process.stdin is not None
                self.process.stdin.write("QUIT\n")
                self.process.stdin.flush()
                self.process.wait(timeout=2)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                self.process.terminate()
                self.process.wait(timeout=2)
        if self.process.stdin:
            self.process.stdin.close()
        self.receiver.join(timeout=1)
        if self.process.stdout:
            self.process.stdout.close()
