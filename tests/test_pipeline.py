"""Unit and integration tests for src/pipeline.py and src/benchmark.py."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from src.benchmark import compare_single_image, run_opencv_baseline
from src.io_utils import load_image, to_grayscale
from src.pipeline import run_pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_KEYS = {
    "gray",
    "binary",
    "cleaned",
    "labels",
    "objects",
    "count",
    "threshold_used",
    "inverted",
    "timings_ms",
}
EXPECTED_TIMING_KEYS = {
    "grayscale",
    "threshold",
    "morphology",
    "ccl",
    "shape_analysis",
    "total",
}


def test_pipeline_module_uses_no_forbidden_imports() -> None:
    """Enforce RULES.md constraint: src/pipeline.py must not import cv2, scipy, or skimage."""
    source = (PROJECT_ROOT / "src" / "pipeline.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden = {"cv2", "scipy", "skimage"}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden, (
                    f"Forbidden import {alias.name!r} found in src/pipeline.py"
                )
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden, (
                f"Forbidden import from {node.module!r} found in src/pipeline.py"
            )


def test_run_pipeline_structure_timings_and_auto_invert() -> None:
    """Verify output schema, non-negative timings, auto-invert, and BFS agreement."""
    img = load_image(PROJECT_ROOT / "data" / "synthetic" / "synth_easy_01.png")

    res_tp = run_pipeline(img, ccl_method="two_pass")
    res_bfs = run_pipeline(img, ccl_method="bfs")

    assert set(res_tp.keys()) == EXPECTED_KEYS
    assert set(res_tp["timings_ms"].keys()) == EXPECTED_TIMING_KEYS
    assert all(val >= 0.0 for val in res_tp["timings_ms"].values())
    assert res_tp["inverted"] is False
    assert res_tp["count"] == 6
    assert len(res_tp["objects"]) == 6
    assert res_tp["gray"].dtype == np.uint8
    assert res_tp["binary"].dtype == np.uint8
    assert res_tp["cleaned"].dtype == np.uint8
    assert res_tp["labels"].dtype == np.int32

    # Two-pass and BFS must produce identical results on the same image.
    assert res_bfs["count"] == res_tp["count"]
    np.testing.assert_array_equal(res_bfs["labels"], res_tp["labels"])
    assert res_bfs["objects"] == res_tp["objects"]

    # Bright-background version should auto-invert to keep foreground white (255).
    bright_bg_img = (255 - img).astype(np.uint8)
    res_bright = run_pipeline(bright_bg_img, ccl_method="two_pass")
    assert res_bright["inverted"] is True
    assert res_bright["count"] == res_tp["count"]

    # Explicit overrides for thresh and invert.
    res_manual = run_pipeline(img, thresh=100, invert=False, morph_ops=[])
    assert res_manual["threshold_used"] == 100
    assert res_manual["inverted"] is False
    np.testing.assert_array_equal(res_manual["cleaned"], res_manual["binary"])


@pytest.mark.parametrize(
    ("filename", "expected_count"),
    [
        ("synth_easy_01.png", 6),
        ("synth_easy_02.png", 8),
        ("synth_easy_03.png", 10),
        ("synth_easy_04.png", 12),
    ],
)
def test_run_pipeline_clean_synthetic_images(filename: str, expected_count: int) -> None:
    """End-to-end pipeline should recover exact object counts on clean synthetic images."""
    img = load_image(PROJECT_ROOT / "data" / "synthetic" / filename)
    result = run_pipeline(img)

    assert result["inverted"] is False
    assert result["count"] == expected_count
    assert len(result["objects"]) == expected_count


def test_run_pipeline_noisy_morphology_ablation() -> None:
    """Morphology (opening + closing) should eliminate Salt & Pepper noise components."""
    img = load_image(PROJECT_ROOT / "data" / "synthetic" / "synth_medium_02.png")

    without_morph = run_pipeline(img, morph_ops=[], min_area=1)
    with_morph_no_filter = run_pipeline(img, min_area=1)
    with_morph_default = run_pipeline(img)

    # Disabling morphology leaves raw binary unchanged and yields hundreds of noise specks.
    np.testing.assert_array_equal(without_morph["cleaned"], without_morph["binary"])
    assert without_morph["count"] > 100

    # Default morphology (opening + closing with 3x3 ellipse) removes specks cleanly.
    assert not np.array_equal(with_morph_no_filter["cleaned"], with_morph_no_filter["binary"])
    assert with_morph_no_filter["count"] == 9
    assert with_morph_default["count"] == 9


def test_run_pipeline_coins_standard_image() -> None:
    """Standard coins.png benchmark image should yield 24 coins for both CCL methods."""
    img = load_image(PROJECT_ROOT / "data" / "standard" / "coins.png")

    res_tp = run_pipeline(img, ccl_method="two_pass")
    res_bfs = run_pipeline(img, ccl_method="bfs")

    assert res_tp["inverted"] is False
    assert res_tp["count"] == 24
    assert res_bfs["count"] == 24
    np.testing.assert_array_equal(res_bfs["labels"], res_tp["labels"])


@pytest.mark.parametrize(
    ("rel_path", "true_count"),
    [
        ("data/synthetic/synth_easy_01.png", 6),
        ("data/synthetic/synth_easy_02.png", 8),
        ("data/standard/coins.png", 24),
    ],
)
def test_compare_single_image_clean_synthetic_and_coins(
    rel_path: str, true_count: int
) -> None:
    """Scratch (Two-Pass & BFS) and OpenCV baseline should agree exactly on counts and geometry."""
    img = load_image(PROJECT_ROOT / rel_path)
    report = compare_single_image(img, true_count=true_count, runs=2)

    assert report["true_count"] == true_count
    assert report["runs"] == 2
    assert report["scratch_two_pass_count"] == true_count
    assert report["scratch_bfs_count"] == true_count
    assert report["opencv_count"] == true_count
    assert report["count_diff_two_pass_vs_opencv"] == 0
    assert report["count_diff_bfs_vs_opencv"] == 0
    assert report["count_diff_two_pass_vs_bfs"] == 0
    assert report["count_error_two_pass_vs_true"] == 0
    assert report["count_error_bfs_vs_true"] == 0
    assert report["count_error_opencv_vs_true"] == 0

    assert report["matched_objects"] == true_count
    assert report["area_mae"] == 0.0
    assert report["centroid_mae"] is not None
    assert report["centroid_mae"] < 1e-6

    assert report["scratch_two_pass_ms"] > 0.0
    assert report["scratch_bfs_ms"] > 0.0
    assert report["opencv_ms"] > 0.0
    assert report["speedup_ratio"] > 0.0
    assert report["speedup_vs_two_pass"] == report["speedup_ratio"]
    assert report["speedup_vs_bfs"] > 0.0


def test_pipeline_and_benchmark_edge_cases() -> None:
    """Check empty foreground masks, 2D grayscale inputs, and invalid arguments."""
    zeros = np.zeros((64, 64, 3), dtype=np.uint8)
    report = compare_single_image(zeros, true_count=0, runs=1)
    assert report["scratch_two_pass_count"] == 0
    assert report["opencv_count"] == 0
    assert report["matched_objects"] == 0
    assert report["area_mae"] == 0.0
    assert report["centroid_mae"] == 0.0

    # Empty 2D image should not crash or warn.
    empty = np.empty((0, 0), dtype=np.uint8)
    empty_s = run_pipeline(empty)
    empty_cv = run_opencv_baseline(empty)
    assert empty_s["count"] == 0 and empty_cv["count"] == 0
    assert empty_s["inverted"] is False and empty_cv["inverted"] is False

    # 2D grayscale input works identically in both Scratch and OpenCV.
    rgb = load_image(PROJECT_ROOT / "data" / "synthetic" / "synth_easy_01.png")
    gray = to_grayscale(rgb)
    res_s = run_pipeline(gray)
    res_cv = run_opencv_baseline(gray)
    assert res_s["count"] == 6
    assert res_cv["count"] == 6
    assert res_s["threshold_used"] == res_cv["threshold_used"]

    # Invalid arguments raise ValueError.
    with pytest.raises(ValueError):
        run_pipeline(zeros, ccl_method="dfs")
    with pytest.raises(ValueError):
        run_pipeline(zeros, connectivity=6)
    with pytest.raises(ValueError):
        run_pipeline(zeros, morph_ops=[("blur", "rect", 3)])
    with pytest.raises(ValueError):
        compare_single_image(zeros, runs=0)
    with pytest.raises(ValueError):
        compare_single_image(zeros, ccl_method="bfs")
