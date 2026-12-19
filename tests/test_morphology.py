"""Unit tests for src/morphology.py (5x5 report examples & OpenCV cross-checks)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.morphology import (
    closing,
    dilate,
    erode,
    make_structuring_element,
    morphological_gradient,
    opening,
)


def _bin255(matrix: list[list[int]]) -> np.ndarray:
    """Helper converting a {0, 1} nested list into a {0, 255} uint8 array."""
    return (np.array(matrix, dtype=np.uint8) * np.uint8(255))


def test_make_structuring_element_shapes_and_sizes() -> None:
    """Verify rect, cross, and ellipse structuring elements for odd kernel sizes."""
    np.testing.assert_array_equal(
        make_structuring_element("rect", 3),
        np.ones((3, 3), dtype=np.uint8),
    )
    np.testing.assert_array_equal(
        make_structuring_element("cross", 3),
        np.array(
            [
                [0, 1, 0],
                [1, 1, 1],
                [0, 1, 0],
            ],
            dtype=np.uint8,
        ),
    )
    np.testing.assert_array_equal(
        make_structuring_element("ellipse", 3),
        np.array(
            [
                [0, 1, 0],
                [1, 1, 1],
                [0, 1, 0],
            ],
            dtype=np.uint8,
        ),
    )
    np.testing.assert_array_equal(
        make_structuring_element("ellipse", 5),
        np.array(
            [
                [0, 0, 1, 0, 0],
                [0, 1, 1, 1, 0],
                [1, 1, 1, 1, 1],
                [0, 1, 1, 1, 0],
                [0, 0, 1, 0, 0],
            ],
            dtype=np.uint8,
        ),
    )
    for shape in ("rect", "cross", "ellipse"):
        k1 = make_structuring_element(shape, 1)
        assert k1.dtype == np.uint8
        np.testing.assert_array_equal(k1, np.array([[1]], dtype=np.uint8))


def test_make_structuring_element_validation() -> None:
    """Verify invalid ksize and unknown shapes raise ValueError."""
    with pytest.raises(ValueError):
        make_structuring_element("rect", 4)
    with pytest.raises(ValueError):
        make_structuring_element("rect", 0)
    with pytest.raises(ValueError):
        make_structuring_element("rect", -3)
    with pytest.raises(ValueError):
        make_structuring_element("rect", True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        make_structuring_element("diamond", 3)


def test_erode_5x5_hand_computed() -> None:
    """Verify 5x5 binary erosion against hand-computed expected outputs."""
    kernel_rect = make_structuring_element("rect", 3)
    img = _bin255(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ]
    )
    expected = _bin255(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ]
    )

    out = erode(img, kernel_rect)
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out, expected)

    # Also verify 3x3 cross erosion on a 5x5 plus-extended block.
    kernel_cross = make_structuring_element("cross", 3)
    img_plus = _bin255(
        [
            [0, 0, 1, 0, 0],
            [0, 1, 1, 1, 0],
            [1, 1, 1, 1, 1],
            [0, 1, 1, 1, 0],
            [0, 0, 1, 0, 0],
        ]
    )
    expected_cross = _bin255(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
        ]
    )
    np.testing.assert_array_equal(erode(img_plus, kernel_cross), expected_cross)


def test_dilate_5x5_hand_computed() -> None:
    """Verify 5x5 binary dilation against hand-computed expected outputs."""
    img = _bin255(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ]
    )

    expected_rect = _bin255(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ]
    )
    out_rect = dilate(img, make_structuring_element("rect", 3))
    assert out_rect.dtype == np.uint8
    np.testing.assert_array_equal(out_rect, expected_rect)

    expected_cross = _bin255(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
        ]
    )
    out_cross = dilate(img, make_structuring_element("cross", 3))
    assert out_cross.dtype == np.uint8
    np.testing.assert_array_equal(out_cross, expected_cross)


def test_opening_5x5_removes_isolated_white_noise_speck() -> None:
    """Verify 5x5 opening removes an isolated 1-pixel white speck while keeping a 3x3 block."""
    kernel = make_structuring_element("rect", 3)
    img = _bin255(
        [
            [1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 1, 1, 1],
            [0, 0, 1, 1, 1],
            [0, 0, 1, 1, 1],
        ]
    )
    expected = _bin255(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 1, 1, 1],
            [0, 0, 1, 1, 1],
            [0, 0, 1, 1, 1],
        ]
    )

    out = opening(img, kernel)
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out, expected)


def test_closing_5x5_fills_isolated_black_hole() -> None:
    """Verify 5x5 closing fills an isolated 1-pixel black hole inside a 3x3 block."""
    img = _bin255(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 0, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ]
    )
    expected = _bin255(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ]
    )

    for shape in ("rect", "cross"):
        out = closing(img, make_structuring_element(shape, 3))
        assert out.dtype == np.uint8
        np.testing.assert_array_equal(out, expected)


def test_morphological_gradient_5x5_hand_computed() -> None:
    """Verify 5x5 morphological gradient (dilate - erode) extracts boundary."""
    kernel = make_structuring_element("rect", 3)
    img = _bin255(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ]
    )
    expected = _bin255(
        [
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 0, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
        ]
    )

    grad = morphological_gradient(img, kernel)
    assert grad.dtype == np.uint8
    np.testing.assert_array_equal(grad, expected)


@pytest.mark.parametrize("shape", ["rect", "cross", "ellipse"])
@pytest.mark.parametrize("ksize", [3, 5])
def test_erode_and_dilate_match_opencv_interior(shape: str, ksize: int) -> None:
    """Cross-check erode, dilate, opening, closing, gradient against OpenCV on interior masks."""
    rng = np.random.default_rng(123)
    pad = ksize
    img = np.zeros((64, 64), dtype=np.uint8)
    # Keep foreground away from borders so default cv2 border handling matches zero-padding.
    img[pad:-pad, pad:-pad] = (rng.random((64 - 2 * pad, 64 - 2 * pad)) > 0.45).astype(np.uint8) * 255
    kernel = make_structuring_element(shape, ksize)

    np.testing.assert_array_equal(erode(img, kernel), cv2.erode(img, kernel))
    np.testing.assert_array_equal(dilate(img, kernel), cv2.dilate(img, kernel))
    np.testing.assert_array_equal(
        opening(img, kernel), cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
    )
    np.testing.assert_array_equal(
        closing(img, kernel), cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)
    )
    np.testing.assert_array_equal(
        morphological_gradient(img, kernel),
        cv2.morphologyEx(img, cv2.MORPH_GRADIENT, kernel),
    )


@pytest.mark.parametrize("shape", ["rect", "cross", "ellipse"])
def test_erode_and_dilate_match_opencv_zero_padding_on_512x512(shape: str) -> None:
    """Cross-check erode and dilate on a 512x512 mask (including border pixels) against OpenCV."""
    rng = np.random.default_rng(7)
    img = (rng.random((512, 512)) > 0.5).astype(np.uint8) * 255
    kernel = make_structuring_element(shape, 5)

    cv_eroded = cv2.erode(img, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    cv_dilated = cv2.dilate(img, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)

    np.testing.assert_array_equal(erode(img, kernel), cv_eroded)
    np.testing.assert_array_equal(dilate(img, kernel), cv_dilated)


def test_morphology_edge_cases() -> None:
    """Verify empty foreground, empty arrays, boolean inputs, and invalid arguments."""
    kernel = make_structuring_element("rect", 3)

    # Empty foreground mask (all zeros)
    zeros = np.zeros((16, 16), dtype=np.uint8)
    for fn in (erode, dilate, opening, closing, morphological_gradient):
        res = fn(zeros, kernel)
        assert res.dtype == np.uint8
        np.testing.assert_array_equal(res, zeros)

    # Empty 2D array
    empty = np.empty((0, 0), dtype=np.uint8)
    assert erode(empty, kernel).shape == (0, 0)
    assert dilate(empty, kernel).shape == (0, 0)

    # Boolean input is normalized to uint8 {0, 255}
    bool_img = np.zeros((5, 5), dtype=bool)
    bool_img[2, 2] = True
    out = dilate(bool_img, kernel)
    assert out.dtype == np.uint8
    assert set(np.unique(out)) == {0, 255}

    # Invalid kernel / image dimensions raise ValueError
    with pytest.raises(ValueError):
        erode(np.zeros((4, 4, 3), dtype=np.uint8), kernel)
    with pytest.raises(ValueError):
        erode(zeros, np.ones((2, 2), dtype=np.uint8))
    with pytest.raises(ValueError):
        dilate(zeros, np.zeros((3, 3), dtype=np.uint8))
