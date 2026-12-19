"""Unit tests for src/threshold.py (including OpenCV cross-checks)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.io_utils import load_image, to_grayscale
from src.threshold import binarize, compute_histogram, otsu_threshold


def test_compute_histogram_known_values() -> None:
    """Verify 256-bin histogram counts on a small hand-checked image."""
    gray = np.array(
        [
            [0, 40, 40, 200],
            [40, 200, 255, 255],
        ],
        dtype=np.uint8,
    )
    hist = compute_histogram(gray)

    assert hist.shape == (256,)
    assert hist.dtype == np.int64
    assert int(hist.sum()) == gray.size
    assert hist[0] == 1
    assert hist[40] == 3
    assert hist[200] == 2
    assert hist[255] == 2
    assert int(hist[100]) == 0


def test_compute_histogram_empty_image() -> None:
    """Verify empty 2D array returns an all-zero 256-bin histogram."""
    empty = np.empty((0, 0), dtype=np.uint8)
    hist = compute_histogram(empty)

    assert hist.shape == (256,)
    assert hist.dtype == np.int64
    assert int(hist.sum()) == 0


def test_compute_histogram_validation() -> None:
    """Verify invalid shapes, dtypes, and out-of-range integers raise ValueError."""
    with pytest.raises(ValueError):
        compute_histogram(np.zeros((4, 4, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        compute_histogram(np.zeros((4, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        compute_histogram(np.array([[-1, 10]], dtype=np.int32))
    with pytest.raises(ValueError):
        compute_histogram(np.array([[0, 256]], dtype=np.int32))


def test_otsu_synthetic_bimodal_exact() -> None:
    """Verify Otsu threshold cleanly separates synthetic bimodal (40 vs 200) image."""
    gray = np.full((64, 64), 40, dtype=np.uint8)
    gray[16:48, 16:48] = 200

    thresh = otsu_threshold(gray)
    cv_thresh, cv_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    assert 40 <= thresh < 200
    assert thresh == int(cv_thresh)

    binary, used_thresh = binarize(gray)
    assert used_thresh == thresh
    assert binary.dtype == np.uint8
    assert set(np.unique(binary)).issubset({0, 255})
    np.testing.assert_array_equal(binary, cv_mask)

    expected_fg = np.zeros_like(gray)
    expected_fg[16:48, 16:48] = 255
    np.testing.assert_array_equal(binary, expected_fg)


@pytest.mark.parametrize("constant_val", [0, 40, 128, 255])
def test_otsu_uniform_image_edge_case(constant_val: int) -> None:
    """Verify constant/uniform images do not divide by zero and match OpenCV."""
    gray = np.full((32, 32), constant_val, dtype=np.uint8)

    thresh = otsu_threshold(gray)
    cv_thresh, cv_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    assert thresh == 0
    assert thresh == int(cv_thresh)

    binary, used_thresh = binarize(gray)
    assert used_thresh == 0
    assert binary.dtype == np.uint8
    np.testing.assert_array_equal(binary, cv_mask)


def test_otsu_noisy_bimodal_matches_opencv() -> None:
    """Cross-check Otsu threshold and binary mask on a noisy bimodal image."""
    rng = np.random.default_rng(42)
    bg = rng.normal(loc=50.0, scale=15.0, size=(128, 64))
    fg = rng.normal(loc=190.0, scale=20.0, size=(128, 64))
    gray = np.clip(np.round(np.hstack([bg, fg])), 0, 255).astype(np.uint8)

    thresh = otsu_threshold(gray)
    binary, used_thresh = binarize(gray)
    cv_thresh, cv_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    assert used_thresh == thresh
    assert thresh == int(cv_thresh)
    np.testing.assert_array_equal(binary, cv_mask)


def test_binarize_manual_and_invert() -> None:
    """Verify manual thresholding and invert=True match OpenCV THRESH_BINARY(_INV)."""
    gray = np.array(
        [
            [0, 50, 100],
            [101, 150, 255],
        ],
        dtype=np.uint8,
    )

    binary, used_t = binarize(gray, thresh=100, invert=False)
    _, cv_bin = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY)
    assert used_t == 100
    assert binary.dtype == np.uint8
    np.testing.assert_array_equal(binary, cv_bin)

    inv_binary, used_t_inv = binarize(gray, thresh=100, invert=True)
    _, cv_inv = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)
    assert used_t_inv == 100
    assert inv_binary.dtype == np.uint8
    np.testing.assert_array_equal(inv_binary, cv_inv)

    # Normal and inverted masks are exact complements in {0, 255}.
    np.testing.assert_array_equal(binary + inv_binary, np.full_like(gray, 255))


def test_binarize_invalid_threshold_raises() -> None:
    """Verify invalid manual thresholds raise ValueError."""
    gray = np.zeros((4, 4), dtype=np.uint8)
    with pytest.raises(ValueError):
        binarize(gray, thresh=-1)
    with pytest.raises(ValueError):
        binarize(gray, thresh=256)
    with pytest.raises(ValueError):
        binarize(gray, thresh=True)  # type: ignore[arg-type]


def test_otsu_matches_opencv_on_project_dataset() -> None:
    """Cross-check Otsu threshold against OpenCV on available project images."""
    data_dir = Path(__file__).resolve().parents[1] / "data"
    image_paths = sorted((data_dir / "synthetic").glob("*.png")) + sorted(
        (data_dir / "standard").glob("*.png")
    )
    assert len(image_paths) > 0

    for img_path in image_paths:
        gray = to_grayscale(load_image(img_path))
        thresh = otsu_threshold(gray)
        binary, used_t = binarize(gray)
        cv_thresh, cv_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        assert used_t == thresh == int(cv_thresh), f"Mismatch on {img_path.name}"
        np.testing.assert_array_equal(binary, cv_mask)
