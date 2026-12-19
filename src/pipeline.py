"""End-to-end binary object counting and shape analysis pipeline (from scratch).

Strictly uses only the Python standard library, NumPy, and the project's
from-scratch core modules. No OpenCV, SciPy, or scikit-image imports are used.
"""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np

from src.ccl import ccl_bfs, ccl_two_pass
from src.io_utils import to_grayscale
from src.morphology import (
    closing,
    dilate,
    erode,
    make_structuring_element,
    morphological_gradient,
    opening,
)
from src.shape_analyzer import analyze_shapes
from src.threshold import binarize

DEFAULT_MORPH_OPS: tuple[tuple[str, str, int], ...] = (
    ("opening", "ellipse", 3),
    ("closing", "ellipse", 3),
)

_MORPH_OPS: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "erode": erode,
    "erosion": erode,
    "dilate": dilate,
    "dilation": dilate,
    "open": opening,
    "opening": opening,
    "close": closing,
    "closing": closing,
    "gradient": morphological_gradient,
    "morphological_gradient": morphological_gradient,
}


def _normalize_morph_ops(
    morph_ops: list[tuple[str, str, int]] | None,
) -> list[tuple[str, str, int]]:
    """Validate and normalize a sequence of ``(op_name, kernel_shape, ksize)`` specs."""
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
        op_key = op_name.lower().strip()
        if op_key not in _MORPH_OPS:
            raise ValueError(
                f"Unsupported morphological operation {op_name!r} at morph_ops[{idx}]. "
                f"Expected one of {sorted(_MORPH_OPS)}."
            )
        normalized.append((op_key, kernel_shape, ksize))

    return normalized


def run_pipeline(
    img: np.ndarray,
    *,
    thresh: int | None = None,
    invert: bool | None = None,
    morph_ops: list[tuple[str, str, int]] | None = None,
    connectivity: int = 8,
    ccl_method: str = "two_pass",
    min_area: int = 20,
) -> dict[str, Any]:
    """Run the full from-scratch object counting and shape analysis pipeline.

    Pipeline stages:
        1. ``grayscale``: ITU-R BT.601 luma conversion via :func:`src.io_utils.to_grayscale`.
        2. ``threshold``: Auto-polarity detection (if ``invert is None``, inverts when
           ``gray.mean() > 127`` so foreground objects are white ``255``) followed by
           global or Otsu thresholding via :func:`src.threshold.binarize`.
        3. ``morphology``: Sequential binary morphological operations specified by
           ``morph_ops`` (defaults to 3x3 ellipse opening then closing; pass ``[]`` to
           disable morphology for ablation experiments).
        4. ``ccl``: Connected-component labeling via :func:`src.ccl.ccl_two_pass` or
           :func:`src.ccl.ccl_bfs`.
        5. ``shape_analysis``: Per-component geometry extraction and rule-based
           classification via :func:`src.shape_analyzer.analyze_shapes`.

    Edge cases:
        - Empty arrays (e.g. shape ``(0, 0)``) default to ``inverted=False`` when
          ``invert is None`` without emitting empty-slice warnings.
        - All-zero foreground masks return ``count=0`` and ``objects=[]``.
        - Passing ``morph_ops=[]`` skips morphology and sets ``cleaned`` to a copy
          of ``binary``.

    Parameters
    ----------
    img:
        Input 2D grayscale or 3D RGB/RGBA/single-channel image array.
    thresh:
        Optional manual threshold in ``[0, 255]``. If ``None``, uses Otsu's method.
    invert:
        Whether to invert foreground/background polarity. If ``None``, auto-detects
        bright background (``gray.mean() > 127``).
    morph_ops:
        Optional list of ``(op_name, kernel_shape, ksize)`` tuples. If ``None``,
        uses ``[("opening", "ellipse", 3), ("closing", "ellipse", 3)]``.
        Pass ``[]`` to skip morphological filtering.
    connectivity:
        CCL pixel connectivity: ``4`` or ``8`` (default ``8``).
    ccl_method:
        CCL implementation to use: ``"two_pass"`` or ``"bfs"`` (default ``"two_pass"``).
    min_area:
        Minimum pixel area required to retain a detected object (default ``20``).

    Returns
    -------
    dict[str, Any]
        Dictionary containing:
        - ``gray``: 2D ``uint8`` grayscale image.
        - ``binary``: 2D ``uint8`` thresholded mask in ``{0, 255}``.
        - ``cleaned``: 2D ``uint8`` post-morphology mask in ``{0, 255}``.
        - ``labels``: 2D ``int32`` connected-component label map.
        - ``objects``: List of shape feature dicts for components with ``area >= min_area``.
        - ``count``: Number of retained objects (``len(objects)``).
        - ``threshold_used``: Integer threshold applied in ``[0, 255]``.
        - ``inverted``: Boolean indicating whether polarity was inverted.
        - ``timings_ms``: Dict of wall-clock durations (ms) for ``grayscale``,
          ``threshold``, ``morphology``, ``ccl``, ``shape_analysis``, and ``total``.

    Raises
    ------
    ValueError
        If any option (``ccl_method``, ``connectivity``, ``min_area``, ``invert``,
        ``morph_ops``, or ``thresh``) or input array shape is invalid.
    """
    if not isinstance(ccl_method, str) or ccl_method not in ("two_pass", "bfs"):
        raise ValueError(
            f"ccl_method must be 'two_pass' or 'bfs', got {ccl_method!r}."
        )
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

    ops = _normalize_morph_ops(morph_ops)
    min_area_int = int(min_area)

    t_total_start = time.perf_counter()

    # Stage 1: Grayscale conversion
    t0 = time.perf_counter()
    gray = to_grayscale(img)
    t_gray = (time.perf_counter() - t0) * 1000.0

    # Stage 2: Polarity detection + Thresholding
    t0 = time.perf_counter()
    if invert is None:
        inverted = bool(float(gray.mean()) > 127.0) if gray.size > 0 else False
    else:
        inverted = bool(invert)
    binary, threshold_used = binarize(gray, thresh=thresh, invert=inverted)
    t_thresh = (time.perf_counter() - t0) * 1000.0

    # Stage 3: Binary morphology
    t0 = time.perf_counter()
    cleaned = binary.copy()
    for op_name, kernel_shape, ksize in ops:
        kernel = make_structuring_element(shape=kernel_shape, ksize=ksize)
        cleaned = _MORPH_OPS[op_name](cleaned, kernel)
    t_morph = (time.perf_counter() - t0) * 1000.0

    # Stage 4: Connected-Component Labeling
    t0 = time.perf_counter()
    if ccl_method == "two_pass":
        labels, _ = ccl_two_pass(cleaned, connectivity=connectivity)
    else:
        labels, _ = ccl_bfs(cleaned, connectivity=connectivity)
    t_ccl = (time.perf_counter() - t0) * 1000.0

    # Stage 5: Shape feature extraction & classification
    t0 = time.perf_counter()
    objects = analyze_shapes(labels, min_area=min_area_int)
    t_shape = (time.perf_counter() - t0) * 1000.0

    t_total = (time.perf_counter() - t_total_start) * 1000.0

    return {
        "gray": gray,
        "binary": binary,
        "cleaned": cleaned,
        "labels": labels,
        "objects": objects,
        "count": len(objects),
        "threshold_used": int(threshold_used),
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
