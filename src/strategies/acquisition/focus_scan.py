"""Coarse-to-fine focus scan with shared frames and independent per-bottle scoring."""

from __future__ import annotations

import csv
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.hardware.focus import AUTOFOCUS_METHODS, FocusRange

Box = tuple[int, int, int, int]

AUTOFOCUS_WAIT_SECONDS = 1.0
AUTOFOCUS_RADIUS = 55  # Device focus units around autofocus readback (autofocus mode)
FAST_AUTOFOCUS_RADIUS = 72  # Device focus units around autofocus readback (fast-autofocus mode)


class ScanCancelled(RuntimeError):
    pass


@dataclass(frozen=True)
class FocusScanConfig:
    """Centralized focus-scan parameters (decoupled from CLI argparse)."""

    focus_search: str = "fast-autofocus"  # full | range | autofocus | fast-autofocus
    focus_range: tuple[int, int] | None = None
    focus_metric: str = "laplacian_variance"  # laplacian_variance | tenengrad
    focus_region: tuple[float, float, float, float] = (0.15, 0.45, 0.85, 0.90)
    scan_samples: int | None = None  # Fast default 9, otherwise 17
    focus_settle: float | None = None  # Fast default 0.15s, otherwise 0.25s
    focus_discard: int | None = None  # Fast default 1, otherwise 3
    focus_samples: int = 3
    focus_retries: int | None = None  # Fast default 0, otherwise 2
    focus_stability: float = 0.20

    def resolved(self) -> FocusScanConfig:
        fast = self.focus_search == "fast-autofocus"
        return FocusScanConfig(
            focus_search=self.focus_search,
            focus_range=self.focus_range,
            focus_metric=self.focus_metric,
            focus_region=self.focus_region,
            scan_samples=self.scan_samples if self.scan_samples is not None else (9 if fast else 17),
            focus_settle=self.focus_settle if self.focus_settle is not None else (0.15 if fast else 0.25),
            focus_discard=self.focus_discard if self.focus_discard is not None else (1 if fast else 3),
            focus_samples=self.focus_samples,
            focus_retries=self.focus_retries if self.focus_retries is not None else (0 if fast else 2),
            focus_stability=self.focus_stability,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def focus_box(box: Box, region: tuple[float, float, float, float]) -> Box:
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    left, top, right, bottom = region
    return (
        x1 + int(left * width),
        y1 + int(top * height),
        x1 + int(right * width),
        y1 + int(bottom * height),
    )


def focus_scores(patch: np.ndarray) -> dict[str, float]:
    """Compute Laplacian variance and Tenengrad on raw pixels (excluding 1-px border)."""
    if patch.size == 0 or min(patch.shape[:2]) < 5:
        raise ValueError("Focus patch must be at least 5 x 5 pixels.")
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F, ksize=1)[1:-1, 1:-1]
    dx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)[1:-1, 1:-1]
    dy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)[1:-1, 1:-1]
    return {
        "laplacian_variance": float(laplacian.var()),
        "tenengrad": float(np.mean(dx * dx + dy * dy)),
    }


def measure_rois(frame: np.ndarray, boxes: list[Box], region: tuple[float, float, float, float]) -> list[dict]:
    results = []
    for idx, box in enumerate(boxes, 1):
        inner = focus_box(box, region)
        x1, y1, x2, y2 = inner
        scores = focus_scores(frame[y1:y2, x1:x2])
        results.append({"id": idx, "box": list(box), "focus_box": list(inner), **scores})
    return results


def assess_focus_quality(scan: dict, item: dict) -> dict:
    """Assess per-bottle focus curve quality and flag ambiguous focus peaks as 'review'."""
    coarse_scores = [
        entry["score"] for entry in item["curve"]
        if entry["phase"] == 0 and entry["stable"]
    ]
    coarse_median = statistics.median(coarse_scores) if coarse_scores else None
    peak = item["best_scan_score"]
    verified = item["verified_score"]
    reasons = []
    if peak <= 0 or coarse_median is None or peak <= coarse_median * 1.1:
        reasons.append("weak_focus_peak")
    if item.get("best_at_range_edge"):
        reasons.append("focus_range_edge")
    if verified < peak * 0.8:
        reasons.append("verification_below_peak")
    return {
        "status": "review" if reasons else "passed",
        "reasons": reasons,
        "metric": scan["metric"],
        "best_focus": item["best_focus"],
        "coarse_median": coarse_median,
        "scan_peak": peak,
        "verified_score": verified,
        "verification_spread": item["verification_spread"],
        "laplacian_variance": item["laplacian_variance"],
        "tenengrad": item["tenengrad"],
    }


def grid_indices(low: int, high: int, samples: int) -> list[int]:
    if low == high:
        return [low]
    return sorted(set(int(round(v)) for v in np.linspace(low, high, min(samples, high - low + 1))))


def write_report(path: Path, report: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for attempt in range(5):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.02 * (attempt + 1))


def capture_settled(
    reader,
    expected_shape: tuple,
    settle: float,
    discard: int,
    samples: int,
    progress,
    info: dict,
) -> list[np.ndarray]:
    """Drain frames while the focus motor settles, drop buffered frames, then collect samples."""
    deadline = time.monotonic() + settle
    timeout = time.monotonic() + settle + 8.0
    discarded = 0
    frames: list[np.ndarray] = []
    while len(frames) < samples:
        if time.monotonic() > timeout:
            raise RuntimeError("Timed out waiting for fresh focus-scan frames.")
        frame = reader.read()
        if frame is None:
            time.sleep(0.005)
            continue
        if frame.shape != expected_shape:
            raise RuntimeError("Camera resolution changed during focus scan.")
        if progress is not None:
            progress(frame, info)
        if time.monotonic() < deadline:
            continue
        if discarded < discard:
            discarded += 1
            continue
        frames.append(frame.copy())
    return frames


def evaluate_rois(reader, frame_shape, boxes: list[Box], cfg: FocusScanConfig, measure_fn, progress, info):
    """Score all ROIs from shared exposures and retry only unstable ROIs."""
    cfg = cfg.resolved()
    assert cfg.focus_retries is not None and cfg.focus_settle is not None and cfg.focus_discard is not None
    pending = list(enumerate(boxes))
    outcomes: list[Any] = [None] * len(boxes)
    for attempt in range(cfg.focus_retries + 1):
        frames = capture_settled(
            reader, frame_shape, cfg.focus_settle, cfg.focus_discard, cfg.focus_samples, progress, info
        )
        retry = []
        for idx, box in pending:
            measurements = [measure_fn(frame, [box], cfg.focus_region)[0] for frame in frames]
            values = [row[cfg.focus_metric] for row in measurements]
            score = float(np.median(values))
            spread = float(np.ptp(values) / max(abs(score), 50.0))
            stable = spread <= cfg.focus_stability
            if stable or attempt == cfg.focus_retries:
                outcomes[idx] = (frames, measurements, score, spread, attempt, stable)
            else:
                retry.append((idx, box))
        if not retry:
            break
        pending = retry
    return outcomes


def median_frame(frames, measurements, metric: str):
    order = np.argsort([m[metric] for m in measurements])
    idx = int(order[len(order) // 2])
    return frames[idx], measurements[idx]


def scan_bottles(
    reader,
    controller,
    boxes: list[Box],
    expected: int,
    result_dir: Path,
    cfg: FocusScanConfig,
    frame_shape: tuple,
    measure_fn=measure_rois,
    save_fn=None,
    progress=None,
    roi_source: str = "yolo",
    detections: list[dict] | None = None,
    detector_meta: dict | None = None,
    reference_frame: np.ndarray | None = None,
) -> Path:
    """Execute per-bottle focus scan and always restore the original camera focus state."""
    from src.hardware.camera import save_image

    save_fn = save_fn or save_image
    cfg = cfg.resolved()
    assert cfg.scan_samples is not None

    if len(boxes) != expected:
        raise ValueError(f"Focus scan requires {expected} verified ROIs; found {len(boxes)}.")
    initial = controller.get()
    if not initial["capabilities"] & 2:
        raise RuntimeError("This camera does not report manual focus support.")
    focus_range: FocusRange = controller.focus_range
    if focus_range.count < 2:
        raise RuntimeError("Camera focus range has fewer than two positions.")

    fast = cfg.focus_search == "fast-autofocus"
    use_autofocus = cfg.focus_search in AUTOFOCUS_METHODS
    if use_autofocus and not initial["capabilities"] & 1:
        raise RuntimeError("This camera does not report autofocus support.")

    scan_low, scan_high = 0, focus_range.count - 1
    first_index: int | None = None
    if cfg.focus_search == "range":
        if not cfg.focus_range:
            raise ValueError("focus_search='range' requires focus_range=(min, max).")
        req_low, req_high = cfg.focus_range
        scan_low = max(scan_low, math.ceil((req_low - focus_range.minimum) / focus_range.step))
        scan_high = min(scan_high, (req_high - focus_range.minimum) // focus_range.step)
        if scan_high <= scan_low:
            raise ValueError("The requested window contains fewer than two camera focus positions.")
        first_index = (scan_low + scan_high) // 2

    for x1, y1, x2, y2 in boxes:
        l, t, r, b = cfg.focus_region
        if int(r * (x2 - x1)) - int(l * (x2 - x1)) < 5 or int(b * (y2 - y1)) - int(t * (y2 - y1)) < 5:
            raise ValueError("A focus measurement ROI is smaller than 5 x 5 pixels.")

    run_dir = result_dir / datetime.now().strftime("scan_%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)
    report_path = run_dir / "focus_scan.json"
    started = time.perf_counter()
    report: dict[str, Any] = {
        "started_at": datetime.now().astimezone().isoformat(),
        "status": "scanning",
        "camera": initial,
        "image_size": [frame_shape[1], frame_shape[0]],
        "roi_source": roi_source,
        "detections": detections,
        "boxes": [list(b) for b in boxes],
        "focus_region": list(cfg.focus_region),
        "metric": cfg.focus_metric,
        "search": {
            "strategy": "shared_sparse_frames" if fast else "shared_frames",
            "method": cfg.focus_search,
            "scan_focus_commands": 0,
            "verification_focus_commands": 0,
            "reused_scores": 0,
            "coarse_samples": cfg.scan_samples,
            "settle_seconds": cfg.focus_settle,
            "discard_frames": cfg.focus_discard,
            "samples_per_value": cfg.focus_samples,
            "max_sample_spread": cfg.focus_stability,
            "max_retries": cfg.focus_retries,
        },
        "rois": [],
        "restored": False,
    }
    if detector_meta:
        report["detector"] = detector_meta
    write_report(report_path, report)
    if reference_frame is not None:
        save_fn(run_dir / "detection_frame.png", reference_frame)
    (run_dir / "roi_config.json").write_text(
        json.dumps({"image_size": report["image_size"], "boxes": [list(b) for b in boxes]}, indent=2),
        encoding="utf-8",
    )

    failure = None
    search = report["search"]
    shared_scores: dict[int, list[dict]] = {}
    best_captures: dict[int, tuple] = {}
    try:
        if cfg.focus_search == "range":
            search["requested_range"] = list(cfg.focus_range)  # type: ignore[arg-type]
        if use_autofocus:
            auto_started = time.perf_counter()
            controller.set_auto(initial["value"])
            info = {"bottle_id": 1, "bottle_count": len(boxes), "focus": initial["value"], "phase": "autofocus"}
            capture_settled(reader, frame_shape, AUTOFOCUS_WAIT_SECONDS, 0, 1, progress, info)
            auto = controller.get()
            if not auto["flags"] & 1:
                raise RuntimeError("Camera left autofocus mode before its focus value could be read.")
            first_index = min(scan_high, max(scan_low, round((auto["value"] - focus_range.minimum) / focus_range.step)))
            radius = FAST_AUTOFOCUS_RADIUS if fast else AUTOFOCUS_RADIUS
            radius_steps = max(1, radius // focus_range.step)
            scan_low = max(scan_low, first_index - radius_steps)
            scan_high = min(scan_high, first_index + radius_steps)
            search["autofocus"] = {
                "value": auto["value"],
                "elapsed_seconds": time.perf_counter() - auto_started,
                "radius_steps": radius_steps,
            }
        search["initial_range"] = [focus_range.value(scan_low), focus_range.value(scan_high)]
        search["start_focus"] = focus_range.value(scan_low if first_index is None else first_index)

        for bottle_id, box in enumerate(boxes, 1):
            item: dict[str, Any] = {"id": bottle_id, "box": list(box), "status": "scanning", "curve": []}
            report["rois"].append(item)
            seen: set[int] = set()
            best_index: int | None = None
            best_score = -math.inf
            lower_limit, upper_limit = scan_low, scan_high
            low, high = lower_limit, upper_limit
            phase = 0
            while True:
                indices = grid_indices(low, high, cfg.scan_samples)
                scan_order = indices
                if phase == 0 and first_index is not None:
                    scan_order = [first_index, *(i for i in indices if i != first_index)]
                for index in scan_order:
                    if index in seen:
                        continue
                    reused = index in shared_scores
                    if reused:
                        search["reused_scores"] += 1
                    else:
                        value = focus_range.value(index)
                        readback = controller.set_manual(value)
                        search["scan_focus_commands"] += 1
                        info = {
                            "bottle_id": bottle_id, "bottle_count": len(boxes),
                            "focus": value, "phase": phase,
                            "best_focus": None if best_index is None else focus_range.value(best_index),
                            "best_score": None if best_index is None else best_score,
                        }
                        samples = evaluate_rois(reader, frame_shape, boxes, cfg, measure_fn, progress, info)
                        shared_scores[index] = [
                            {
                                "focus": value, "readback": readback["value"], "score": score,
                                "sample_scores": [row[cfg.focus_metric] for row in measurements],
                                "sample_spread": spread, "retries": retries, "stable": stable,
                            }
                            for _, measurements, score, spread, retries, stable in samples
                        ]
                        if fast:
                            for roi_idx, (frames, measurements, score, spread, retries, stable) in enumerate(samples):
                                prev = best_captures.get(roi_idx)
                                if stable and (prev is None or score > prev[0]):
                                    frame, measurement = median_frame(frames, measurements, cfg.focus_metric)
                                    best_captures[roi_idx] = (score, spread, retries, frame, measurement)
                    entry = {**shared_scores[index][bottle_id - 1], "phase": phase, "reused": reused}
                    seen.add(index)
                    item["curve"].append(entry)
                    if entry["stable"] and entry["score"] > best_score:
                        best_index, best_score = index, entry["score"]
                    write_report(report_path, report)
                if best_index is None:
                    raise RuntimeError("Focus scores did not stabilize. Check lighting/motion or increase focus_settle.")
                if fast:
                    break
                if cfg.focus_search == "autofocus":
                    if best_index == lower_limit and lower_limit > 0:
                        high = lower_limit
                        low = lower_limit = max(0, lower_limit - radius_steps)
                        phase += 1
                        continue
                    if best_index == upper_limit and upper_limit < focus_range.count - 1:
                        low = upper_limit
                        high = upper_limit = min(focus_range.count - 1, upper_limit + radius_steps)
                        phase += 1
                        continue
                spacing = max((b - a for a, b in zip(indices, indices[1:])), default=1)
                if spacing <= 1:
                    break
                low, high = max(lower_limit, best_index - spacing), min(upper_limit, best_index + spacing)
                phase += 1

            best_focus = focus_range.value(best_index)
            if fast:
                _, spread, retries, frame, measurement = best_captures.pop(bottle_id - 1)
            else:
                controller.set_manual(best_focus)
                search["verification_focus_commands"] += 1
                info = {
                    "bottle_id": bottle_id, "bottle_count": len(boxes), "focus": best_focus,
                    "phase": "verify", "best_focus": best_focus, "best_score": best_score,
                }
                frames, measurements, _, spread, retries, stable = evaluate_rois(
                    reader, frame_shape, [box], cfg, measure_fn, progress, info
                )[0]
                if not stable:
                    raise RuntimeError(f"Bottle {bottle_id} did not stabilize at selected focus.")
                frame, measurement = median_frame(frames, measurements, cfg.focus_metric)

            x1, y1, x2, y2 = box
            a, b, c, d = measurement["focus_box"]
            item.update({
                "status": "completed",
                "best_focus": best_focus,
                "best_scan_score": best_score,
                "verified_score": measurement[cfg.focus_metric],
                "laplacian_variance": measurement["laplacian_variance"],
                "tenengrad": measurement["tenengrad"],
                "focus_box": measurement["focus_box"],
                "verification_spread": spread,
                "verification_retries": retries,
                "capture_method": "scan_frame" if fast else "verification_recapture",
                "image": f"rois/{bottle_id:02d}.png",
                "focus_image": f"focus/{bottle_id:02d}.png",
                "frame": f"frames/{bottle_id:02d}.png",
                "searched_range": [focus_range.value(lower_limit), focus_range.value(upper_limit)],
                "best_at_range_edge": best_index in (lower_limit, upper_limit),
            })
            save_fn(run_dir / item["image"], frame[y1:y2, x1:x2])
            save_fn(run_dir / item["focus_image"], frame[b:d, a:c])
            save_fn(run_dir / item["frame"], frame)
            write_report(report_path, report)
            print(
                f"Bottle {bottle_id}/{len(boxes)}: best focus={best_focus}, "
                f"{cfg.focus_metric}={measurement[cfg.focus_metric]:.2f}",
                flush=True,
            )
        report["status"] = "completed"
    except BaseException as exc:
        failure = exc
        report["status"] = "cancelled" if isinstance(exc, (ScanCancelled, KeyboardInterrupt)) else "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            report["restored_state"] = controller.restore(initial)
            report["restored"] = True
        except Exception as exc:
            report["restore_error"] = str(exc)
            if failure is None:
                report["status"] = "restore_failed"
                failure = RuntimeError(f"Images saved, but original focus mode could not be restored: {exc}")
        report["finished_at"] = datetime.now().astimezone().isoformat()
        report["elapsed_seconds"] = time.perf_counter() - started
        write_report(report_path, report)
        with (run_dir / "focus_curve.csv").open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["bottle_id", "focus", "phase", cfg.focus_metric])
            for item in report["rois"]:
                for entry in item["curve"]:
                    writer.writerow([item["id"], entry["focus"], entry["phase"], entry["score"]])
        print(f"Focus scan {report['status']}: {report_path}", flush=True)
    if failure is not None:
        raise failure
    return report_path
