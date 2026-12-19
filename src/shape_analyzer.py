"""Shape feature extraction and rule-based shape classification from scratch.

Strictly uses only the Python standard library and NumPy.
Provides:
    - :func:`extract_boundary_perimeter`: Discrete outer-boundary perimeter via
      Moore-Neighbor tracing with Jacob's stopping criterion.
    - :func:`classify_shape`: Deterministic rule-based shape classifier
      (``"circle"``, ``"square"``, ``"rectangle"``, ``"triangle"``, ``"other"``).
    - :func:`analyze_shapes`: Per-component geometric feature extraction and
      classification from a labeled component map.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

_SQRT2 = math.sqrt(2.0)

# Clockwise 8-connected neighbor offsets starting from West (left):
# 0: W, 1: NW, 2: N, 3: NE, 4: E, 5: SE, 6: S, 7: SW
_MOORE_OFFSETS: tuple[tuple[int, int], ...] = (
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
)
_MOORE_STEP_LENGTHS: tuple[float, ...] = (
    1.0,
    _SQRT2,
    1.0,
    _SQRT2,
    1.0,
    _SQRT2,
    1.0,
    _SQRT2,
)


def _exposed_edge_perimeter(padded: np.ndarray) -> float:
    """Fallback perimeter counting exposed 4-connected pixel edges."""
    core = padded[1:-1, 1:-1]
    edges = (
        int(np.count_nonzero(core & ~padded[:-2, 1:-1]))
        + int(np.count_nonzero(core & ~padded[2:, 1:-1]))
        + int(np.count_nonzero(core & ~padded[1:-1, :-2]))
        + int(np.count_nonzero(core & ~padded[1:-1, 2:]))
    )
    return float(edges)


def extract_boundary_perimeter(component_mask: np.ndarray) -> float:
    """Compute the discrete outer-boundary perimeter of a single component from scratch.

    Uses Moore-Neighbor boundary tracing with Jacob's stopping criterion on a
    1-pixel zero-padded tight crop of the component. Each cardinal contour step
    contributes ``1.0`` and each diagonal step contributes ``sqrt(2)``, matching
    the 8-connected chain-code arc length (equivalent to ``cv2.arcLength`` on
    outer contours).

    Edge cases:
        - Empty masks (all zeros or zero-sized arrays) return ``0.0``.
        - Single-pixel components (``area == 1``) have no foreground neighbors
          to trace and return ``4.0`` (the four unit edges of a 1x1 pixel).
        - Thin 1D lines (horizontal, vertical, or diagonal) are traced out and
          back cleanly via Jacob's stopping criterion so perimeter is always
          strictly positive.
        - If a non-empty mask cannot be traced from its top-leftmost pixel
          (e.g., an isolated pixel in a disconnected input mask), falls back to
          the exposed 4-connected pixel-edge perimeter (guaranteed ``>= 4.0``).

    Parameters
    ----------
    component_mask:
        2D binary/boolean mask of a single connected component (non-zero pixels
        are treated as foreground).

    Returns
    -------
    float
        Estimated boundary perimeter in pixels (``0.0`` for empty masks;
        strictly ``> 0.0`` for any non-empty mask).

    Raises
    ------
    ValueError
        If ``component_mask`` is not a 2D array.
    """
    arr = np.asarray(component_mask)
    if arr.ndim != 2:
        raise ValueError(
            f"Expected 2D component mask (H, W), got shape {arr.shape}."
        )

    if arr.size == 0:
        return 0.0

    fg = arr > 0
    ys, xs = np.nonzero(fg)
    area = int(ys.size)
    if area == 0:
        return 0.0
    if area == 1:
        # 1x1 pixel square has four unit-length boundary edges.
        return 4.0

    y_min = int(ys.min())
    y_max = int(ys.max())
    x_min = int(xs.min())
    x_max = int(xs.max())

    crop_h = y_max - y_min + 1
    crop_w = x_max - x_min + 1

    # Pad tight crop with a 1-pixel False border so neighbor lookups never go out of bounds.
    padded = np.zeros((crop_h + 2, crop_w + 2), dtype=bool)
    padded[1:-1, 1:-1] = fg[y_min : y_max + 1, x_min : x_max + 1]
    grid = padded.tolist()

    # Top-leftmost foreground pixel in row 1 is guaranteed to have W, NW, N, NE as False.
    sr = 1
    sc = int(np.argmax(padded[1]))
    start = (sr, sc)

    # Search clockwise starting after West (index 0 -> search begins at index 1 = NW).
    first_dir = -1
    first_next = (-1, -1)
    for offset in range(1, 9):
        d = offset & 7
        dr, dc = _MOORE_OFFSETS[d]
        nr, nc = sr + dr, sc + dc
        if grid[nr][nc]:
            first_dir = d
            first_next = (nr, nc)
            break

    if first_dir == -1:
        # Fallback if the top-leftmost foreground pixel is isolated (e.g., disconnected mask).
        return _exposed_edge_perimeter(padded)

    perimeter = _MOORE_STEP_LENGTHS[first_dir]
    curr = first_next
    # Backtrack direction from `curr` pointing to the background pixel immediately
    # preceding `curr` in the clockwise sweep around the previous pixel.
    back_dir = (first_dir + 6) & 7 if (first_dir & 1) == 0 else (first_dir + 5) & 7

    # Upper bound on contour steps prevents infinite loops on malformed inputs.
    max_steps = 8 * area + 8
    for _ in range(max_steps):
        cr, cc = curr
        next_dir = -1
        nxt = (-1, -1)
        for step in range(1, 9):
            d = (back_dir + step) & 7
            dr, dc = _MOORE_OFFSETS[d]
            nr, nc = cr + dr, cc + dc
            if grid[nr][nc]:
                next_dir = d
                nxt = (nr, nc)
                break

        if next_dir == -1:
            return _exposed_edge_perimeter(padded)

        # Jacob's stopping criterion: re-entering `start` and taking the same first edge.
        if curr == start and nxt == first_next:
            break

        perimeter += _MOORE_STEP_LENGTHS[next_dir]
        curr = nxt
        back_dir = (next_dir + 6) & 7 if (next_dir & 1) == 0 else (next_dir + 5) & 7

    return perimeter if perimeter > 0.0 else _exposed_edge_perimeter(padded)


def classify_shape(
    circularity: float, aspect_ratio: float, extent: float
) -> str:
    """Classify a 2D shape deterministically from geometric descriptors.

    Descriptors:
        - ``circularity = 4 * pi * area / (perimeter ** 2)``
          (continuous values: circle ``1.0``, square ``~0.785``,
          equilateral triangle ``~0.605``).
        - ``aspect_ratio``: Normalized bounding-box ratio
          ``max(bbox_w, bbox_h) / min(bbox_w, bbox_h) >= 1.0``. If a positive
          ratio ``< 1.0`` (raw ``w / h``) is supplied, it is automatically
          inverted to ``>= 1.0``.
        - ``extent = area / (bbox_w * bbox_h)``
          (axis-aligned square/rectangle ``~1.0``, circle ``~0.785``,
          triangle ``~0.50``).

    Decision rules:
        1. Non-positive or non-finite inputs -> ``"other"``.
        2. High rectangular fill (``extent >= 0.87``):
           - ``ar <= 1.20`` -> ``"square"``
           - ``ar > 1.20`` -> ``"rectangle"``
        3. Compact circular fill (``0.70 <= extent < 0.87``,
           ``circularity >= 0.78``, ``ar <= 1.25``) -> ``"circle"``.
        4. Triangular fill (``0.38 <= extent <= 0.65``,
           ``0.42 <= circularity <= 0.72``, ``ar <= 2.20``) -> ``"triangle"``.
        5. All other geometries -> ``"other"``.

    Parameters
    ----------
    circularity:
        Isoperimetric quotient ``4 * pi * area / perimeter^2``.
    aspect_ratio:
        Bounding-box aspect ratio (normalized ``>= 1.0`` preferred).
    extent:
        Ratio of component area to bounding-box area in ``(0, 1]``.

    Returns
    -------
    str
        One of ``"circle"``, ``"square"``, ``"rectangle"``, ``"triangle"``,
        or ``"other"``.
    """
    if (
        not math.isfinite(circularity)
        or not math.isfinite(aspect_ratio)
        or not math.isfinite(extent)
    ):
        return "other"
    if circularity <= 0.0 or aspect_ratio <= 0.0 or extent <= 0.0:
        return "other"

    ar = aspect_ratio if aspect_ratio >= 1.0 else (1.0 / aspect_ratio)

    if extent >= 0.87:
        if ar <= 1.20:
            return "square"
        return "rectangle"

    if 0.70 <= extent < 0.87 and circularity >= 0.78 and ar <= 1.25:
        return "circle"

    if 0.38 <= extent <= 0.65 and 0.42 <= circularity <= 0.72 and ar <= 2.20:
        return "triangle"

    return "other"


def analyze_shapes(
    labels: np.ndarray, min_area: int = 20
) -> list[dict[str, Any]]:
    """Extract geometric descriptors and shape classifications for labeled components.

    For each unique positive label in ``labels`` whose pixel count is at least
    ``min_area``, computes:
        - ``id`` (``int``): Component label ID from ``labels``.
        - ``area`` (``int``): Pixel count of the component.
        - ``perimeter`` (``float``): Discrete boundary perimeter via
          :func:`extract_boundary_perimeter`.
        - ``centroid`` (``tuple[float, float]``): Center of mass ``(cx, cy)``
          in ``(x, y)`` column/row image coordinates.
        - ``bbox`` (``tuple[int, int, int, int]``): Tight bounding box
          ``(x, y, w, h)``.
        - ``aspect_ratio`` (``float``): Normalized bounding-box ratio
          ``max(w, h) / min(w, h) >= 1.0``.
        - ``extent`` (``float``): ``area / (w * h)``.
        - ``circularity`` (``float``): ``4 * pi * area / (perimeter ** 2)``
          (returns ``0.0`` if perimeter is ``0.0``).
        - ``shape_label`` (``str``): Classification from :func:`classify_shape`.

    Results are sorted deterministically by component ``id`` ascending.

    Edge cases:
        - Empty or all-zero ``labels`` arrays return ``[]``.
        - Components with ``area < min_area`` are excluded.

    Parameters
    ----------
    labels:
        2D integer label array where ``0`` is background and positive integers
        represent connected components.
    min_area:
        Minimum pixel area required for a component to be included (default ``20``).

    Returns
    -------
    list[dict[str, Any]]
        Deterministically sorted list of per-component feature dictionaries.

    Raises
    ------
    ValueError
        If ``labels`` is not 2D or ``min_area`` is negative.
    """
    arr = np.asarray(labels)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D label array (H, W), got shape {arr.shape}.")
    if isinstance(min_area, bool) or not isinstance(min_area, (int, np.integer)) or min_area < 0:
        raise ValueError(f"min_area must be a non-negative integer, got {min_area!r}.")

    if arr.size == 0:
        return []

    fg_ys, fg_xs = np.nonzero(arr > 0)
    if fg_ys.size == 0:
        return []

    fg_labels = arr[fg_ys, fg_xs]
    order = np.argsort(fg_labels, kind="stable")
    sorted_labels = fg_labels[order]
    sorted_ys = fg_ys[order]
    sorted_xs = fg_xs[order]

    unique_ids, start_indices, counts = np.unique(
        sorted_labels, return_index=True, return_counts=True
    )

    results: list[dict[str, Any]] = []
    min_area_int = int(min_area)

    for comp_id, start_idx, count in zip(unique_ids, start_indices, counts):
        area = int(count)
        if area < min_area_int:
            continue

        end_idx = int(start_idx) + area
        ys = sorted_ys[int(start_idx) : end_idx]
        xs = sorted_xs[int(start_idx) : end_idx]

        x_min = int(xs.min())
        x_max = int(xs.max())
        y_min = int(ys.min())
        y_max = int(ys.max())
        w = x_max - x_min + 1
        h = y_max - y_min + 1

        cx = float(xs.mean())
        cy = float(ys.mean())

        # Build tight local component mask for fast boundary tracing.
        local_mask = np.zeros((h, w), dtype=bool)
        local_mask[ys - y_min, xs - x_min] = True
        perimeter = extract_boundary_perimeter(local_mask)

        aspect_ratio = float(max(w, h)) / float(min(w, h))
        extent = float(area) / float(w * h)
        circularity = (
            (4.0 * math.pi * float(area)) / (perimeter * perimeter)
            if perimeter > 0.0
            else 0.0
        )
        shape_label = classify_shape(circularity, aspect_ratio, extent)

        results.append(
            {
                "id": int(comp_id),
                "area": area,
                "perimeter": float(perimeter),
                "centroid": (cx, cy),
                "bbox": (x_min, y_min, w, h),
                "aspect_ratio": aspect_ratio,
                "extent": extent,
                "circularity": circularity,
                "shape_label": shape_label,
            }
        )

    # unique_ids from np.unique is already sorted ascending by component id.
    return results
