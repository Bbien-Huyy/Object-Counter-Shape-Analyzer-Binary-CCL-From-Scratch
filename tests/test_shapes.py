"""Unit tests for src/shape_analyzer.py (perimeter, classification & metadata verification)."""

from __future__ import annotations

import ast
import csv
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.ccl import ccl_two_pass
from src.io_utils import load_image, to_grayscale
from src.shape_analyzer import (
    analyze_shapes,
    classify_shape,
    extract_boundary_perimeter,
)
from src.threshold import binarize

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_KEYS = {
    "id",
    "area",
    "perimeter",
    "centroid",
    "bbox",
    "aspect_ratio",
    "extent",
    "circularity",
    "shape_label",
}


def test_extract_boundary_perimeter_small_hand_computed() -> None:
    """Verify hand-computed discrete perimeters on small and degenerate masks."""
    # Empty mask -> 0.0
    assert extract_boundary_perimeter(np.zeros((5, 5), dtype=np.uint8)) == 0.0
    assert extract_boundary_perimeter(np.empty((0, 0), dtype=np.uint8)) == 0.0

    # 1-pixel component -> clean fallback (4.0 > 0)
    one_px = np.zeros((5, 5), dtype=np.uint8)
    one_px[2, 2] = 255
    assert extract_boundary_perimeter(one_px) == pytest.approx(4.0)

    # Thin 1D horizontal bar of length 5 -> 4 steps right + 4 steps left = 8.0
    h_line = np.zeros((5, 5), dtype=np.uint8)
    h_line[2, :] = 255
    assert extract_boundary_perimeter(h_line) == pytest.approx(8.0)

    # Thin 1D vertical bar of length 5 -> 8.0
    v_line = np.zeros((5, 5), dtype=np.uint8)
    v_line[:, 2] = 255
    assert extract_boundary_perimeter(v_line) == pytest.approx(8.0)

    # Thin 1D diagonal line of 5 pixels -> 4*sqrt(2) out + 4*sqrt(2) back
    diag = np.eye(5, dtype=np.uint8) * 255
    assert extract_boundary_perimeter(diag) == pytest.approx(8.0 * math.sqrt(2.0))

    # 2x2 square -> 4.0, 3x3 square -> 8.0, 5x5 square -> 16.0
    for side in (2, 3, 5):
        sq = np.zeros((8, 8), dtype=np.uint8)
        sq[1 : 1 + side, 1 : 1 + side] = 255
        expected = 4.0 * (side - 1)
        assert extract_boundary_perimeter(sq) == pytest.approx(expected)


def test_extract_boundary_perimeter_matches_opencv_arclength() -> None:
    """Cross-check Moore-Neighbor perimeter against cv2.arcLength on diverse shapes."""
    canvas_shapes: list[np.ndarray] = []

    # Circle
    m_circle = np.zeros((128, 128), dtype=np.uint8)
    cv2.circle(m_circle, (64, 64), 30, 255, thickness=-1)
    canvas_shapes.append(m_circle)

    # Rectangle
    m_rect = np.zeros((128, 128), dtype=np.uint8)
    cv2.rectangle(m_rect, (20, 40), (105, 80), 255, thickness=-1)
    canvas_shapes.append(m_rect)

    # Triangle
    m_tri = np.zeros((128, 128), dtype=np.uint8)
    pts = np.array([[64, 20], [24, 100], [104, 100]], dtype=np.int32)
    cv2.fillPoly(m_tri, [pts], 255)
    canvas_shapes.append(m_tri)

    # Concave U-shape
    m_u = np.zeros((16, 16), dtype=np.uint8)
    m_u[2:14, 2:5] = 255
    m_u[2:14, 11:14] = 255
    m_u[11:14, 2:14] = 255
    canvas_shapes.append(m_u)

    for mask in canvas_shapes:
        p_ours = extract_boundary_perimeter(mask)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        p_cv = cv2.arcLength(contours[0], closed=True)
        assert p_ours == pytest.approx(p_cv, abs=1e-4)


def test_classify_shape_rules_and_edge_cases() -> None:
    """Verify deterministic rule-based classifier for all five shape labels."""
    # Canonical continuous / discrete values
    assert classify_shape(circularity=0.92, aspect_ratio=1.0, extent=0.785) == "circle"
    assert classify_shape(circularity=0.81, aspect_ratio=1.0, extent=1.0) == "square"
    assert classify_shape(circularity=0.70, aspect_ratio=2.2, extent=1.0) == "rectangle"
    # Un-normalized aspect_ratio (< 1.0) is normalized automatically
    assert classify_shape(circularity=0.70, aspect_ratio=0.45, extent=1.0) == "rectangle"
    assert classify_shape(circularity=0.56, aspect_ratio=1.15, extent=0.50) == "triangle"

    # Non-standard / irregular / invalid values -> "other"
    assert classify_shape(circularity=0.25, aspect_ratio=1.2, extent=0.30) == "other"
    assert classify_shape(circularity=0.60, aspect_ratio=2.0, extent=0.72) == "other"
    assert classify_shape(circularity=0.0, aspect_ratio=1.0, extent=0.8) == "other"
    assert classify_shape(circularity=-0.5, aspect_ratio=1.0, extent=0.8) == "other"
    assert classify_shape(circularity=float("nan"), aspect_ratio=1.0, extent=0.8) == "other"
    assert classify_shape(circularity=float("inf"), aspect_ratio=1.0, extent=0.8) == "other"


def test_analyze_shapes_synthetic_primitives_and_min_area() -> None:
    """Verify analyze_shapes on clean synthetic circle, square, rectangles, triangle, and noise."""
    canvas = np.zeros((320, 420), dtype=np.uint8)

    # 1. Circle (top-left)
    cv2.circle(canvas, (70, 70), 30, 255, thickness=-1)
    # 2. Square (top-middle)
    cv2.rectangle(canvas, (150, 40), (209, 99), 255, thickness=-1)  # 60x60
    # 3. Horizontal rectangle (top-right)
    cv2.rectangle(canvas, (260, 50), (379, 99), 255, thickness=-1)  # 120x50
    # 4. Vertical rectangle (bottom-left)
    cv2.rectangle(canvas, (45, 160), (84, 279), 255, thickness=-1)  # 40x120
    # 5. Triangle (bottom-right)
    tri_pts = np.array([[260, 160], [210, 260], [310, 260]], dtype=np.int32)
    cv2.fillPoly(canvas, [tri_pts], 255)
    # 6. Tiny 3x3 noise speck (area=9 < min_area=20 -> must be filtered out)
    canvas[300:303, 390:393] = 255

    labels, num_raw = ccl_two_pass(canvas, connectivity=8)
    assert num_raw == 6

    shapes = analyze_shapes(labels, min_area=20)
    assert len(shapes) == 5

    # Verify schema, deterministic ascending id ordering, and invariants.
    ids = [s["id"] for s in shapes]
    assert ids == sorted(ids)
    for s in shapes:
        assert set(s.keys()) == EXPECTED_KEYS
        assert s["area"] >= 20
        assert s["perimeter"] > 0.0
        assert s["aspect_ratio"] >= 1.0
        assert 0.0 < s["extent"] <= 1.0
        assert s["circularity"] > 0.0

    # Match each expected shape by centroid proximity.
    expected_specs = [
        ("circle", (70.0, 70.0)),
        ("square", (179.5, 69.5)),
        ("rectangle", (319.5, 74.5)),
        ("rectangle", (64.5, 219.5)),
        ("triangle", (260.0, 226.7)),
    ]
    for exp_label, (ex, ey) in expected_specs:
        nearest = min(
            shapes,
            key=lambda s: (s["centroid"][0] - ex) ** 2 + (s["centroid"][1] - ey) ** 2,
        )
        assert nearest["shape_label"] == exp_label
        assert abs(nearest["centroid"][0] - ex) < 2.0
        assert abs(nearest["centroid"][1] - ey) < 2.0

    # Check exact square area and bbox.
    sq_obj = next(s for s in shapes if s["shape_label"] == "square")
    assert sq_obj["area"] == 3600
    assert sq_obj["bbox"] == (150, 40, 60, 60)
    assert sq_obj["aspect_ratio"] == pytest.approx(1.0)
    assert sq_obj["extent"] == pytest.approx(1.0)


def test_analyze_shapes_matches_synthetic_metadata_csv() -> None:
    """Verify counts, areas, centroids, and shape_label against data/synthetic_metadata.csv."""
    meta_path = PROJECT_ROOT / "data" / "synthetic_metadata.csv"
    assert meta_path.is_file()

    by_image: dict[str, list[dict[str, str]]] = defaultdict(list)
    with meta_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            by_image[row["filename"]].append(row)

    assert len(by_image) == 4
    total_checked = 0

    for rel_path, gt_rows in sorted(by_image.items()):
        img_path = PROJECT_ROOT / rel_path
        binary, _ = binarize(to_grayscale(load_image(img_path)))

        labels, num_objects = ccl_two_pass(binary, connectivity=8)
        shapes = analyze_shapes(labels, min_area=20)

        assert num_objects == len(gt_rows), f"Count mismatch on {rel_path}"
        assert len(shapes) == len(gt_rows), f"Filtered shape count mismatch on {rel_path}"

        # Also cross-check area, bbox, and centroids against OpenCV connectedComponentsWithStats.
        cv_n, _, cv_stats, cv_centroids = cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )
        assert cv_n - 1 == len(shapes)

        used_ids: set[int] = set()
        for gt in gt_rows:
            gt_x = float(gt["center_x"])
            gt_y = float(gt["center_y"])
            gt_area = int(gt["approx_area"])
            gt_type = gt["shape_type"]

            matched = min(
                shapes,
                key=lambda s: (s["centroid"][0] - gt_x) ** 2
                + (s["centroid"][1] - gt_y) ** 2,
            )
            assert matched["id"] not in used_ids, f"Duplicate match on {rel_path}"
            used_ids.add(matched["id"])

            dist = math.hypot(matched["centroid"][0] - gt_x, matched["centroid"][1] - gt_y)
            assert dist < 0.05, f"Centroid mismatch on {rel_path}: dist={dist}"
            assert matched["area"] == gt_area, f"Area mismatch on {rel_path}"
            assert matched["shape_label"] == gt_type, (
                f"Misclassified {gt_type} as {matched['shape_label']} on {rel_path} "
                f"(circ={matched['circularity']:.3f}, ar={matched['aspect_ratio']:.3f}, "
                f"ext={matched['extent']:.3f})"
            )

            # Verify agreement with OpenCV stats for the matching component.
            cv_idx = min(
                range(1, cv_n),
                key=lambda i: (cv_centroids[i][0] - gt_x) ** 2
                + (cv_centroids[i][1] - gt_y) ** 2,
            )
            assert matched["area"] == int(cv_stats[cv_idx, cv2.CC_STAT_AREA])
            assert matched["bbox"] == (
                int(cv_stats[cv_idx, cv2.CC_STAT_LEFT]),
                int(cv_stats[cv_idx, cv2.CC_STAT_TOP]),
                int(cv_stats[cv_idx, cv2.CC_STAT_WIDTH]),
                int(cv_stats[cv_idx, cv2.CC_STAT_HEIGHT]),
            )
            assert matched["centroid"][0] == pytest.approx(float(cv_centroids[cv_idx][0]), abs=1e-6)
            assert matched["centroid"][1] == pytest.approx(float(cv_centroids[cv_idx][1]), abs=1e-6)

            total_checked += 1

    assert total_checked == 36


def test_shape_analyzer_edge_cases_and_validation() -> None:
    """Verify empty masks, all-zero labels, and invalid argument validation."""
    assert analyze_shapes(np.zeros((16, 16), dtype=np.int32)) == []
    assert analyze_shapes(np.empty((0, 0), dtype=np.int32)) == []

    # Single pixel with min_area=1 produces valid finite metrics.
    single_lbl = np.zeros((5, 5), dtype=np.int32)
    single_lbl[2, 2] = 1
    out = analyze_shapes(single_lbl, min_area=1)
    assert len(out) == 1
    assert out[0]["area"] == 1
    assert out[0]["perimeter"] == pytest.approx(4.0)
    assert out[0]["centroid"] == (2.0, 2.0)
    assert out[0]["bbox"] == (2, 2, 1, 1)
    assert out[0]["aspect_ratio"] == pytest.approx(1.0)
    assert out[0]["extent"] == pytest.approx(1.0)
    assert out[0]["circularity"] == pytest.approx(math.pi / 4.0)

    with pytest.raises(ValueError):
        extract_boundary_perimeter(np.zeros((4, 4, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        analyze_shapes(np.zeros((4, 4, 3), dtype=np.int32))
    with pytest.raises(ValueError):
        analyze_shapes(single_lbl, min_area=-1)
    with pytest.raises(ValueError):
        analyze_shapes(single_lbl, min_area=True)  # type: ignore[arg-type]


def test_shape_analyzer_module_uses_no_forbidden_imports() -> None:
    """Enforce RULES.md constraint: src/shape_analyzer.py must not import cv2/scipy/skimage."""
    source = (PROJECT_ROOT / "src" / "shape_analyzer.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden = {"cv2", "scipy", "skimage"}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden
