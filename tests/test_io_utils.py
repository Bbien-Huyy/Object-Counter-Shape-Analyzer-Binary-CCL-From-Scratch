"""Unit tests for src/io_utils.py."""

from __future__ import annotations

import numpy as np
import pytest

from src.io_utils import load_image, save_image, to_grayscale


def test_to_grayscale_known_rgb_pixels() -> None:
    """Verify ITU-R BT.601 grayscale formula on known RGB pixels."""
    rgb = np.array(
        [
            [[255, 0, 0], [0, 255, 0], [0, 0, 255]],
            [[0, 0, 0], [255, 255, 255], [100, 150, 200]],
        ],
        dtype=np.uint8,
    )
    expected = np.array(
        [
            [76, 150, 29],
            [0, 255, 141],
        ],
        dtype=np.uint8,
    )

    gray = to_grayscale(rgb)

    assert gray.shape == (2, 3)
    assert gray.dtype == np.uint8
    np.testing.assert_array_equal(gray, expected)


def test_to_grayscale_2d_passthrough() -> None:
    """Verify 2D grayscale arrays pass through safely as a uint8 copy."""
    gray_in = np.array([[0, 64, 128], [192, 220, 255]], dtype=np.uint8)
    gray_out = to_grayscale(gray_in)

    assert gray_out.shape == gray_in.shape
    assert gray_out.dtype == np.uint8
    np.testing.assert_array_equal(gray_out, gray_in)
    assert gray_out is not gray_in


def test_to_grayscale_single_channel_and_rgba() -> None:
    """Verify (H, W, 1) and (H, W, 4) inputs are handled cleanly."""
    single = np.array([[[10], [200]]], dtype=np.uint8)
    np.testing.assert_array_equal(to_grayscale(single), np.array([[10, 200]], dtype=np.uint8))

    rgba = np.array([[[100, 150, 200, 128]]], dtype=np.uint8)
    np.testing.assert_array_equal(to_grayscale(rgba), np.array([[141]], dtype=np.uint8))


def test_to_grayscale_invalid_shape_raises() -> None:
    """Verify unsupported array shapes raise ValueError."""
    with pytest.raises(ValueError):
        to_grayscale(np.zeros((4,), dtype=np.uint8))
    with pytest.raises(ValueError):
        to_grayscale(np.zeros((4, 4, 2), dtype=np.uint8))


def test_save_and_load_rgb_roundtrip(tmp_path) -> None:
    """Verify saving and loading an RGB image preserves exact pixel values."""
    img = np.array(
        [
            [[10, 20, 30], [40, 50, 60]],
            [[70, 80, 90], [200, 210, 220]],
        ],
        dtype=np.uint8,
    )
    out_file = tmp_path / "nested" / "rgb_test.png"
    save_image(img, out_file)

    assert out_file.is_file()
    loaded = load_image(out_file)
    assert loaded.shape == (2, 2, 3)
    assert loaded.dtype == np.uint8
    np.testing.assert_array_equal(loaded, img)


def test_save_and_load_grayscale_roundtrip(tmp_path) -> None:
    """Verify saving a 2D grayscale image and loading as RGB round-trips cleanly."""
    gray = np.array([[0, 85], [170, 255]], dtype=np.uint8)
    out_file = tmp_path / "gray_test.png"
    save_image(gray, out_file)

    loaded_rgb = load_image(out_file)
    assert loaded_rgb.shape == (2, 2, 3)
    assert loaded_rgb.dtype == np.uint8
    np.testing.assert_array_equal(to_grayscale(loaded_rgb), gray)


def test_load_image_missing_file_raises(tmp_path) -> None:
    """Verify loading a nonexistent file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "does_not_exist.png")


def test_save_image_validation(tmp_path) -> None:
    """Verify save_image rejects non-uint8 dtypes and unsupported shapes."""
    with pytest.raises(ValueError):
        save_image(np.zeros((4, 4), dtype=np.float32), tmp_path / "bad_dtype.png")
    with pytest.raises(ValueError):
        save_image(np.zeros((4, 4, 2), dtype=np.uint8), tmp_path / "bad_shape.png")
