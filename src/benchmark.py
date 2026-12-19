"""OpenCV baseline pipeline and benchmarking utilities.

This module is explicitly permitted by ``RULES.md`` to import OpenCV (``cv2``)
for ground-truth comparison, accuracy evaluation, and runtime benchmarking.
"""

from __future__ import annotations

import math
import time
from typing import Any

import cv2
import numpy as np

from src.pipeline import DEFAULT_MORPH_OPS, run_pipeline

_CV_MORPH_SHAPES: dict[str, int] = {
    "rect": cv2.MORPH_RECT,
    "cross": cv2.MORPH_CROSS,
    "ellipse": cv2.MORPH_ELLIPSE,
}

_CV_MORPH_OPS: dict[str, int] = {
    "erode": cv2.MORPH_ERODE,
    "erosion": cv2.MORPH_ERODE,
    "dilate": cv2.MORPH_DILATE,
    "dilation": cv2.MORPH_DILATE,
    "open": cv2.MORPH_OPEN,
    "opening": cv2.MORPH_OPEN,
    "close": cv2.MORPH_CLOSE,
    "closing": cv2.MORPH_CLOSE,
    "gradient": cv2.MORPH_GRADIENT,
    "morphological_gradient": cv2.MORPH_GRADIENT,
}

_TIMING_KEYS: tuple[str, ...] = (
    "grayscale",
    "threshold",
    "morphology",
    "ccl",
    "shape_analysis",
    "total",
)


def _normalize_cv_morph_ops(
    morph_ops: list[tuple[str, str, int]] | None,
) -> list[tuple[str, str, int]]:
    """Validate and normalize morphology specs for OpenCV execution."""
    if morph_ops is None:
        return list(DEFAULT_MORPH_OPS)

    normalized: list[tuple[str, str, int]] = []
    for idx, item in enumerate(morph_ops):
        if isinstance(item, (str, bytes)) or not isinstance(item, (tuple, list)) or len(item) != 3:
            raise ValueError(
                f"morph_ops[{idx}] must be a 3-tuple (op_name, kernel_shape, ksize), got {item!r}."
            )
        op_name, kernel_shape, ksize = item
        if not isinstance(op_name, str):
            raise ValueError(
                f"morph_ops[{idx}] op_name must be a string, got {type(op_name).__name__}."
            )
        if not isinstance(kernel_shape, str):
            raise ValueError(
                f"morph_ops[{idx}] kernel_shape must be a string, got {type(kernel_shape).__name__}."
            )
        if isinstance(ksize, bool) or not isinstance(ksize, (int, np.integer)):
            raise ValueError(
                f"morph_ops[{idx}] ksize must be an integer, got {type(ksize).__name__}."
            )

        op_key = op_name.lower().strip()
        shape_key = kernel_shape.lower().strip()
        size = int(ksize)

        if op_key not in _CV_MORPH_OPS:
            raise ValueError(
                f"Unsupported morphological operation {op_name!r} at morph_ops[{idx}]. "
                f"Expected one of {sorted(_CV_MORPH_OPS)}."
            )
        if shape_key not in _CV_MORPH_SHAPES:
            raise ValueError(
                f"Unsupported structuring element shape {kernel_shape!r} at morph_ops[{idx}]. "
                f"Expected one of {sorted(_CV_MORPH_SHAPES)}."
            )
        if size < 1 or size % 2 == 0:
            raise ValueError(
                f"morph_ops[{idx}] ksize must be a positive odd integer, got {size}."
            )

        normalized.append((op_key, shape_key, size))

    return normalized


def _to_uint8_array(arr: np.ndarray) -> np.ndarray:
    """Convert an array to ``uint8`` (rounding and clipping if needed)."""
    if arr.dtype == np.uint8:
        return arr
    return np.clip(np.round(arr), 0, 255).astype(np.uint8)


def _match_objects_mae(
    scratch_objs: list[dict[str, Any]],
    opencv_objs: list[dict[str, Any]],
) -> tuple[int, float | None, float | None]:
    """Greedily match detected objects by nearest centroid and compute area/centroid MAE.

    Edge cases:
        - Both lists empty -> ``(0, 0.0, 0.0)``.
        - Exactly one list empty -> ``(0, None, None)`` (no pairs available).

    Returns
    -------
    tuple[int, float | None, float | None]
        ``(matched_count, area_mae, centroid_mae)``.
    """
    n_s = len(scratch_objs)
    n_cv = len(opencv_objs)
    if n_s == 0 and n_cv == 0:
        return 0, 0.0, 0.0
    if n_s == 0 or n_cv == 0:
        return 0, None, None

    pairs: list[tuple[float, int, int]] = []
    for i, s_obj in enumerate(scratch_objs):
        sx, sy = s_obj["centroid"]
        for j, cv_obj in enumerate(opencv_objs):
            cx, cy = cv_obj["centroid"]
            dist = math.hypot(float(sx) - float(cx), float(sy) - float(cy))
            pairs.append((dist, i, j))

    pairs.sort(key=lambda item: item[0])

    used_s: set[int] = set()
    used_cv: set[int] = set()
    target = min(n_s, n_cv)
    area_errors: list[float] = []
    centroid_errors: list[float] = []

    for dist, i, j in pairs:
        if i in used_s or j in used_cv:
            continue
        used_s.add(i)
        used_cv.add(j)
        area_errors.append(abs(float(scratch_objs[i]["area"]) - float(opencv_objs[j]["area"])))
        centroid_errors.append(dist)
        if len(used_s) == target:
            break

    matched = len(area_errors)
    area_mae = float(sum(area_errors) / matched)
    centroid_mae = float(sum(centroid_errors) / matched)
    return matched, area_mae, centroid_mae


def _average_timings(timings_list: list[dict[str, float]]) -> dict[str, float]:
    """Compute arithmetic mean across repeated timing dictionaries."""
    n = float(len(timings_list))
    return {
        key: float(sum(t[key] for t in timings_list) / n)
        for key in _TIMING_KEYS
    }


def run_opencv_baseline(
    img: np.ndarray,
    *,
    thresh: int | None = None,
    invert: bool | None = None,
    morph_ops: list[tuple[str, str, int]] | None = None,
    connectivity: int = 8,
    min_area: int = 20,
) -> dict[str, Any]:
    """Run the equivalent object-counting pipeline using OpenCV primitives.

    Uses ``cv2.cvtColor`` (``COLOR_RGB2GRAY`` / ``COLOR_RGBA2GRAY``),
    ``cv2.threshold`` (with ``cv2.THRESH_OTSU`` when ``thresh is None``),
    ``cv2.morphologyEx`` (constant zero border padding), and
    ``cv2.connectedComponentsWithStats``.

    Parameters
    ----------
    img:
        Input 2D grayscale or 3D RGB/RGBA/single-channel image array.
    thresh:
        Optional manual integer threshold in ``[0, 255]``. If ``None``, uses
        Otsu's method via ``cv2.THRESH_OTSU``.
    invert:
        Whether to invert polarity. If ``None``, auto-detects bright background
        (``gray.mean() > 127``).
    morph_ops:
        Optional list of ``(op_name, kernel_shape, ksize)`` tuples. Defaults to
        ``[("opening", "ellipse", 3), ("closing", "ellipse", 3)]``. Pass ``[]``
        to disable morphology.
    connectivity:
        CCL pixel connectivity: ``4`` or ``8`` (default ``8``).
    min_area:
        Minimum pixel area required to retain a component (default ``20``).

    Returns
    -------
    dict[str, Any]
        Dictionary matching :func:`src.pipeline.run_pipeline`'s schema:
        ``gray``, ``binary``, ``cleaned``, ``labels``, ``objects``, ``count``,
        ``threshold_used``, ``inverted``, and ``timings_ms``.

    Raises
    ------
    ValueError
        If input shape or any option value is invalid.
    """
    if isinstance(connectivity, bool) or connectivity not in (4, 8):
        raise ValueError(
            f"connectivity must be 4 or 8, got {connectivity!r}."
        )
    if isinstance(min_area, bool) or not isinstance(min_area, (int, np.integer)) or min_area < 0:
        raise ValueError(
            f"min_area must be a non-negative integer, got {min_area!r}."
        )
    if invert is not None and not isinstance(invert, (bool, np.bool_)):
        raise ValueError(
            f"invert must be bool or None, got {type(invert).__name__}."
        )
    if thresh is not None:
        if isinstance(thresh, bool) or not isinstance(thresh, (int, np.integer)):
            raise ValueError(
                f"Expected integer threshold or None, got {type(thresh).__name__}."
            )
        thresh_int = int(thresh)
        if thresh_int < 0 or thresh_int > 255:
            raise ValueError(f"Threshold must be in [0, 255], got {thresh_int}.")
    else:
        thresh_int = None

    ops = _normalize_cv_morph_ops(morph_ops)
    min_area_int = int(min_area)

    arr = np.asarray(img)
    t_total_start = time.perf_counter()

    # Stage 1: Grayscale conversion
    t0 = time.perf_counter()
    if arr.ndim == 2:
        gray = _to_uint8_array(arr).copy()
    elif arr.ndim == 3 and arr.shape[2] == 1:
        gray = _to_uint8_array(arr[:, :, 0]).copy()
    elif arr.ndim == 3 and arr.shape[2] == 3:
        gray = cv2.cvtColor(_to_uint8_array(arr), cv2.COLOR_RGB2GRAY)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        gray = cv2.cvtColor(_to_uint8_array(arr), cv2.COLOR_RGBA2GRAY)
    else:
        raise ValueError(
            f"Expected 2D (H, W) or 3D (H, W, 1|3|4) image array, got shape {arr.shape}."
        )
    t_gray = (time.perf_counter() - t0) * 1000.0

    # Stage 2: Polarity detection + Thresholding
    t0 = time.perf_counter()
    if invert is None:
        inverted = bool(float(gray.mean()) > 127.0) if gray.size > 0 else False
    else:
        inverted = bool(invert)

    if gray.size == 0:
        binary = np.empty(gray.shape, dtype=np.uint8)
        threshold_used = 0 if thresh_int is None else thresh_int
    else:
        flag = cv2.THRESH_BINARY_INV if inverted else cv2.THRESH_BINARY
        if thresh_int is None:
            t_val, binary = cv2.threshold(gray, 0, 255, flag | cv2.THRESH_OTSU)
        else:
            t_val, binary = cv2.threshold(gray, thresh_int, 255, flag)
        threshold_used = int(round(float(t_val)))
    t_thresh = (time.perf_counter() - t0) * 1000.0

    # Stage 3: Binary morphology
    t0 = time.perf_counter()
    cleaned = binary.copy()
    if cleaned.size > 0:
        for op_key, shape_key, ksize in ops:
            kernel = cv2.getStructuringElement(_CV_MORPH_SHAPES[shape_key], (ksize, ksize))
            cleaned = cv2.morphologyEx(
                cleaned,
                _CV_MORPH_OPS[op_key],
                kernel,
                borderType=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
    t_morph = (time.perf_counter() - t0) * 1000.0

    # Stage 4: Connected-Component Labeling with stats
    t0 = time.perf_counter()
    if cleaned.size == 0:
        num_labels = 1
        labels = np.empty(cleaned.shape, dtype=np.int32)
        stats = np.zeros((1, 5), dtype=np.int32)
        centroids = np.zeros((1, 2), dtype=np.float64)
    else:
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            cleaned, connectivity=connectivity
        )
    t_ccl = (time.perf_counter() - t0) * 1000.0

    # Stage 5: Extract component statistics (matching Scratch dict keys)
    t0 = time.perf_counter()
    objects: list[dict[str, Any]] = []
    for comp_id in range(1, int(num_labels)):
        area = int(stats[comp_id, cv2.CC_STAT_AREA])
        if area < min_area_int:
            continue
        x = int(stats[comp_id, cv2.CC_STAT_LEFT])
        y = int(stats[comp_id, cv2.CC_STAT_TOP])
        w = int(stats[comp_id, cv2.CC_STAT_WIDTH])
        h = int(stats[comp_id, cv2.CC_STAT_HEIGHT])
        cx = float(centroids[comp_id][0])
        cy = float(centroids[comp_id][1])
        aspect_ratio = float(max(w, h)) / float(min(w, h))
        extent = float(area) / float(w * h)
        objects.append(
            {
                "id": comp_id,
                "area": area,
                "centroid": (cx, cy),
                "bbox": (x, y, w, h),
                "aspect_ratio": aspect_ratio,
                "extent": extent,
            }
        )
    t_shape = (time.perf_counter() - t0) * 1000.0

    t_total = (time.perf_counter() - t_total_start) * 1000.0

    return {
        "gray": gray,
        "binary": binary,
        "cleaned": cleaned,
        "labels": labels,
        "objects": objects,
        "count": len(objects),
        "threshold_used": threshold_used,
        "inverted": inverted,
        "timings_ms": {
            "grayscale": t_gray,
            "threshold": t_thresh,
            "morphology": t_morph,
            "ccl": t_ccl,
            "shape_analysis": t_shape,
            "total": t_total,
        },
    }


def compare_single_image(
    img: np.ndarray,
    true_count: int | None = None,
    runs: int = 3,
    **kwargs: Any,
) -> dict[str, Any]:
    """Compare Scratch (Two-Pass & BFS) pipelines against the OpenCV baseline.

    Runs each implementation ``runs`` times on ``img``, averages per-stage and
    total runtimes, checks object-count agreement, and computes area/centroid
    mean absolute errors (MAE) between Scratch (Two-Pass) and OpenCV using
    greedy nearest-centroid matching.

    Parameters
    ----------
    img:
        Input image array.
    true_count:
        Optional ground-truth object count for computing signed count errors.
    runs:
        Number of timed repetitions per method (must be an integer ``>= 1``).
    **kwargs:
        Additional keyword arguments forwarded to :func:`src.pipeline.run_pipeline`
        and :func:`run_opencv_baseline` (e.g. ``thresh``, ``invert``,
        ``morph_ops``, ``connectivity``, ``min_area``).

    Returns
    -------
    dict[str, Any]
        Comparison summary including counts, count differences/errors, average
        runtimes (ms), per-stage average timings, speedup ratios
        (``scratch_ms / opencv_ms``), and area/centroid MAE.

    Raises
    ------
    ValueError
        If ``runs < 1`` or ``ccl_method`` is supplied in ``kwargs`` (since both
        ``"two_pass"`` and ``"bfs"`` are benchmarked automatically).
    """
    if isinstance(runs, bool) or not isinstance(runs, (int, np.integer)) or runs < 1:
        raise ValueError(f"runs must be an integer >= 1, got {runs!r}.")
    if "ccl_method" in kwargs:
        raise ValueError(
            "Do not pass 'ccl_method' to compare_single_image; both 'two_pass' "
            "and 'bfs' are benchmarked automatically."
        )

    runs_int = int(runs)

    tp_timings: list[dict[str, float]] = []
    bfs_timings: list[dict[str, float]] = []
    cv_timings: list[dict[str, float]] = []

    tp_res: dict[str, Any] = {}
    bfs_res: dict[str, Any] = {}
    cv_res: dict[str, Any] = {}

    for _ in range(runs_int):
        tp_res = run_pipeline(img, ccl_method="two_pass", **kwargs)
        tp_timings.append(tp_res["timings_ms"])

        bfs_res = run_pipeline(img, ccl_method="bfs", **kwargs)
        bfs_timings.append(bfs_res["timings_ms"])

        cv_res = run_opencv_baseline(img, **kwargs)
        cv_timings.append(cv_res["timings_ms"])

    avg_tp = _average_timings(tp_timings)
    avg_bfs = _average_timings(bfs_timings)
    avg_cv = _average_timings(cv_timings)

    tp_ms = avg_tp["total"]
    bfs_ms = avg_bfs["total"]
    cv_ms = avg_cv["total"]

    speedup_vs_two_pass = (tp_ms / cv_ms) if cv_ms > 0.0 else float("inf")
    speedup_vs_bfs = (bfs_ms / cv_ms) if cv_ms > 0.0 else float("inf")

    tp_count = int(tp_res["count"])
    bfs_count = int(bfs_res["count"])
    cv_count = int(cv_res["count"])

    matched_objects, area_mae, centroid_mae = _match_objects_mae(
        tp_res["objects"], cv_res["objects"]
    )

    return {
        "true_count": true_count,
        "scratch_two_pass_count": tp_count,
        "scratch_bfs_count": bfs_count,
        "opencv_count": cv_count,
        "count_diff_two_pass_vs_opencv": tp_count - cv_count,
        "count_diff_bfs_vs_opencv": bfs_count - cv_count,
        "count_diff_two_pass_vs_bfs": tp_count - bfs_count,
        "count_error_two_pass_vs_true": (tp_count - true_count) if true_count is not None else None,
        "count_error_bfs_vs_true": (bfs_count - true_count) if true_count is not None else None,
        "count_error_opencv_vs_true": (cv_count - true_count) if true_count is not None else None,
        "runs": runs_int,
        "scratch_two_pass_ms": tp_ms,
        "scratch_bfs_ms": bfs_ms,
        "opencv_ms": cv_ms,
        "scratch_two_pass_timings_ms": avg_tp,
        "scratch_bfs_timings_ms": avg_bfs,
        "opencv_timings_ms": avg_cv,
        "speedup_ratio": speedup_vs_two_pass,
        "speedup_vs_two_pass": speedup_vs_two_pass,
        "speedup_vs_bfs": speedup_vs_bfs,
        "matched_objects": matched_objects,
        "area_mae": area_mae,
        "centroid_mae": centroid_mae,
        "scratch_threshold": int(tp_res["threshold_used"]),
        "opencv_threshold": int(cv_res["threshold_used"]),
        "inverted": bool(tp_res["inverted"]),
    }
