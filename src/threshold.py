"""Thresholding algorithms implemented from scratch using NumPy.

Strictly uses only the Python standard library and NumPy.
"""

from __future__ import annotations

import numpy as np


def _validate_grayscale(gray: np.ndarray) -> np.ndarray:
    """Validate and normalize a 2D grayscale image to ``uint8``."""
    arr = np.asarray(gray)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image (H, W), got shape {arr.shape}.")

    if arr.dtype == np.uint8:
        return arr

    if np.issubdtype(arr.dtype, np.integer):
        if arr.size > 0 and (int(arr.min()) < 0 or int(arr.max()) > 255):
            raise ValueError(
                "Grayscale integer values must be within [0, 255], "
                f"got range [{int(arr.min())}, {int(arr.max())}]."
            )
        return arr.astype(np.uint8)

    raise ValueError(
        f"Expected 2D uint8 (or integer in [0, 255]) grayscale image, got dtype {arr.dtype}."
    )


def compute_histogram(gray: np.ndarray) -> np.ndarray:
    """Compute a 256-bin intensity histogram from scratch using NumPy.

    Mathematical definition:
        ``h[k] = |{(r, c) : gray[r, c] == k}|`` for ``k in {0, 1, ..., 255}``.

    Edge cases:
        - Empty 2D arrays (e.g. shape ``(0, 0)``) return an all-zero length-256
          histogram.

    Parameters
    ----------
    gray:
        2D grayscale image array with shape ``(H, W)`` and values in ``[0, 255]``.

    Returns
    -------
    np.ndarray
        1D integer array of shape ``(256,)`` and dtype ``np.int64`` containing
        exact pixel counts for each intensity level ``0..255``.

    Raises
    ------
    ValueError
        If ``gray`` is not a 2D array with valid integer intensities in ``[0, 255]``.
    """
    arr = _validate_grayscale(gray)
    if arr.size == 0:
        return np.zeros(256, dtype=np.int64)
    return np.bincount(arr.ravel(), minlength=256).astype(np.int64)


def otsu_threshold(gray: np.ndarray) -> int:
    """Compute the optimal global threshold using Otsu's method from scratch.

    Maximizes the between-class variance over candidate thresholds ``t in [0, 255]``
    partitioning intensities into background ``C0 = {i <= t}`` and foreground
    ``C1 = {i > t}``:

        ``sigma_B^2(t) = w0(t) * w1(t) * (mu0(t) - mu1(t))^2``

    where ``w0(t), w1(t)`` are class probabilities and ``mu0(t), mu1(t)`` are
    class mean intensities. When multiple thresholds achieve the exact same
    maximum variance (e.g. clean two-level bimodal images), the smallest such
    threshold is returned, matching OpenCV's ``cv2.THRESH_OTSU`` convention.

    Edge cases:
        - Empty arrays or constant/uniform images have zero between-class
          variance for every split (one class is always empty). Division by zero
          is avoided by masking valid splits where ``w0 > 0`` and ``w1 > 0``,
          and ``0`` is returned safely.

    Parameters
    ----------
    gray:
        2D grayscale image array with shape ``(H, W)`` and values in ``[0, 255]``.

    Returns
    -------
    int
        Optimal threshold ``t`` in ``[0, 255]``.

    Raises
    ------
    ValueError
        If ``gray`` is not a valid 2D grayscale image.
    """
    hist = compute_histogram(gray).astype(np.float64)
    total_pixels = float(hist.sum())
    if total_pixels == 0.0:
        return 0

    bins = np.arange(256, dtype=np.float64)

    # Use exact integer-valued cumulative counts to prevent float drift in w1.
    w0_counts = np.cumsum(hist)
    w1_counts = total_pixels - w0_counts

    sum0 = np.cumsum(hist * bins)
    total_sum = sum0[-1]
    sum1 = total_sum - sum0

    valid = (w0_counts > 0.0) & (w1_counts > 0.0)
    if not np.any(valid):
        # Uniform/constant image: only one intensity exists, so no split has both classes.
        return 0

    w0 = w0_counts[valid] / total_pixels
    w1 = w1_counts[valid] / total_pixels
    mu0 = sum0[valid] / w0_counts[valid]
    mu1 = sum1[valid] / w1_counts[valid]

    sigma_b2 = np.zeros(256, dtype=np.float64)
    sigma_b2[valid] = w0 * w1 * (mu0 - mu1) ** 2

    if not np.any(sigma_b2 > 0.0):
        return 0

    return int(np.argmax(sigma_b2))


def binarize(
    gray: np.ndarray,
    thresh: int | None = None,
    invert: bool = False,
) -> tuple[np.ndarray, int]:
    """Convert a 2D grayscale image into a binary ``{0, 255}`` mask.

    Thresholding rule (matching OpenCV ``THRESH_BINARY`` / ``THRESH_BINARY_INV``):
        - ``invert=False``: output is ``255`` where ``gray > thresh``, else ``0``.
        - ``invert=True``: output is ``255`` where ``gray <= thresh``, else ``0``.

    Edge cases:
        - If ``thresh is None``, computes the threshold automatically via
          :func:`otsu_threshold`.
        - Empty 2D arrays return an empty ``uint8`` array and the threshold used.

    Parameters
    ----------
    gray:
        2D grayscale image array with shape ``(H, W)`` and values in ``[0, 255]``.
    thresh:
        Optional manual integer threshold in ``[0, 255]``. If ``None``, Otsu's
        method is used.
    invert:
        If ``True``, invert the resulting foreground/background assignment.

    Returns
    -------
    tuple[np.ndarray, int]
        ``(binary_mask, used_thresh)`` where ``binary_mask`` has shape ``(H, W)``,
        dtype ``np.uint8``, and values strictly in ``{0, 255}``.

    Raises
    ------
    ValueError
        If ``gray`` is invalid or ``thresh`` is outside ``[0, 255]``.
    """
    arr = _validate_grayscale(gray)

    if thresh is None:
        used_thresh = otsu_threshold(arr)
    else:
        if isinstance(thresh, bool) or not isinstance(thresh, (int, np.integer)):
            raise ValueError(f"Expected integer threshold or None, got {type(thresh).__name__}.")
        used_thresh = int(thresh)
        if used_thresh < 0 or used_thresh > 255:
            raise ValueError(f"Threshold must be in [0, 255], got {used_thresh}.")

    mask = (arr <= used_thresh) if invert else (arr > used_thresh)
    binary = np.where(mask, np.uint8(255), np.uint8(0))
    return binary, used_thresh
