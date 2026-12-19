"""Binary morphological operations implemented from scratch using NumPy.

Strictly uses only the Python standard library and NumPy.
All morphological operations treat non-zero pixels as foreground (``True``),
apply zero-padding at image borders, and return ``uint8`` binary masks with
values strictly in ``{0, 255}``.
"""

from __future__ import annotations

import numpy as np


def _validate_binary_image(binary: np.ndarray) -> np.ndarray:
    """Validate a 2D binary image and return a boolean foreground mask."""
    arr = np.asarray(binary)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D binary image (H, W), got shape {arr.shape}.")
    return arr > 0


def _validate_kernel(kernel: np.ndarray) -> np.ndarray:
    """Validate a 2D odd-sized structuring element and return a boolean mask."""
    k = np.asarray(kernel)
    if k.ndim != 2:
        raise ValueError(f"Expected 2D structuring element (kh, kw), got shape {k.shape}.")

    kh, kw = k.shape
    if kh == 0 or kw == 0 or kh % 2 == 0 or kw % 2 == 0:
        raise ValueError(
            f"Structuring element must have positive odd dimensions, got shape {k.shape}."
        )

    k_bool = k > 0
    if not np.any(k_bool):
        raise ValueError("Structuring element must contain at least one non-zero entry.")
    return k_bool


def make_structuring_element(shape: str = "rect", ksize: int = 3) -> np.ndarray:
    """Create an odd-sized binary structuring element of ``{0, 1}`` from scratch.

    Supported shapes:
        - ``"rect"``: Full ``ksize x ksize`` block of ones.
        - ``"cross"``: Center row and center column set to ``1``.
        - ``"ellipse"``: Discrete Euclidean disk/ellipse defined by
          ``(y - r)^2 + (x - r)^2 <= r^2`` where ``r = ksize // 2``.

    Edge cases:
        - ``ksize == 1`` returns ``np.array([[1]], dtype=np.uint8)`` for all
          valid shapes (no division by zero in ``"ellipse"``).
        - Even or non-positive ``ksize`` values raise ``ValueError``.

    Parameters
    ----------
    shape:
        Structuring element shape: ``"rect"``, ``"cross"``, or ``"ellipse"``.
    ksize:
        Positive odd integer side length of the square kernel (e.g. 3, 5, 7).

    Returns
    -------
    np.ndarray
        2D ``uint8`` array of shape ``(ksize, ksize)`` with values in ``{0, 1}``.

    Raises
    ------
    ValueError
        If ``ksize`` is not a positive odd integer or ``shape`` is unknown.
    """
    if isinstance(ksize, bool) or not isinstance(ksize, (int, np.integer)):
        raise ValueError(f"Expected integer ksize, got {type(ksize).__name__}.")
    size = int(ksize)
    if size < 1 or size % 2 == 0:
        raise ValueError(f"ksize must be a positive odd integer, got {size}.")

    kind = shape.lower().strip()
    radius = size // 2

    if kind == "rect":
        return np.ones((size, size), dtype=np.uint8)

    if kind == "cross":
        kernel = np.zeros((size, size), dtype=np.uint8)
        kernel[radius, :] = 1
        kernel[:, radius] = 1
        return kernel

    if kind == "ellipse":
        y, x = np.ogrid[:size, :size]
        mask = (y - radius) ** 2 + (x - radius) ** 2 <= radius**2
        return mask.astype(np.uint8)

    raise ValueError(
        f"Unsupported structuring element shape {shape!r}. "
        "Expected one of 'rect', 'cross', or 'ellipse'."
    )


def erode(binary: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Perform binary erosion from scratch using zero-padding and shifted slices.

    Mathematical definition:
        ``(A erode B)(r, c) = 1  iff  for all (dy, dx) in B, A(r + dy, c + dx) = 1``

    Boundary & edge-case handling:
        - Borders outside the image are padded with ``0`` (background), which
          matches ``cv2.erode(..., borderType=cv2.BORDER_CONSTANT, borderValue=0)``.
        - Empty foreground masks (all zeros) return an all-zero ``uint8`` array.
        - Empty 2D arrays (shape ``(0, 0)``) return an empty ``uint8`` array.

    Parameters
    ----------
    binary:
        2D binary input image (non-zero treated as foreground).
    kernel:
        2D odd-sized structuring element (non-zero entries define active support).

    Returns
    -------
    np.ndarray
        Eroded 2D binary image of dtype ``np.uint8`` with values in ``{0, 255}``.
    """
    fg = _validate_binary_image(binary)
    k_bool = _validate_kernel(kernel)

    h, w = fg.shape
    if h == 0 or w == 0:
        return np.empty((h, w), dtype=np.uint8)
    if not np.any(fg):
        return np.zeros((h, w), dtype=np.uint8)

    kh, kw = k_bool.shape
    pad_y, pad_x = kh // 2, kw // 2

    padded = np.zeros((h + 2 * pad_y, w + 2 * pad_x), dtype=bool)
    padded[pad_y : pad_y + h, pad_x : pad_x + w] = fg

    out = np.ones((h, w), dtype=bool)
    for ky, kx in np.argwhere(k_bool):
        out &= padded[ky : ky + h, kx : kx + w]

    return np.where(out, np.uint8(255), np.uint8(0))


def dilate(binary: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Perform binary dilation from scratch using zero-padding and shifted slices.

    Mathematical definition:
        ``(A dilate B)(r, c) = 1  iff  exists (dy, dx) in B_hat with A(r + dy, c + dx) = 1``
    where ``B_hat`` is the reflection of ``B`` through its center (``kernel[::-1, ::-1]``).
    For symmetric structuring elements (``"rect"``, ``"cross"``, ``"ellipse"``),
    ``B_hat == B`` and the result is identical to ``cv2.dilate``.

    Boundary & edge-case handling:
        - Borders outside the image are padded with ``0`` (background).
        - Empty foreground masks (all zeros) return an all-zero ``uint8`` array.
        - Empty 2D arrays (shape ``(0, 0)``) return an empty ``uint8`` array.

    Parameters
    ----------
    binary:
        2D binary input image (non-zero treated as foreground).
    kernel:
        2D odd-sized structuring element (non-zero entries define active support).

    Returns
    -------
    np.ndarray
        Dilated 2D binary image of dtype ``np.uint8`` with values in ``{0, 255}``.
    """
    fg = _validate_binary_image(binary)
    k_bool = _validate_kernel(kernel)

    h, w = fg.shape
    if h == 0 or w == 0:
        return np.empty((h, w), dtype=np.uint8)
    if not np.any(fg):
        return np.zeros((h, w), dtype=np.uint8)

    kh, kw = k_bool.shape
    pad_y, pad_x = kh // 2, kw // 2

    padded = np.zeros((h + 2 * pad_y, w + 2 * pad_x), dtype=bool)
    padded[pad_y : pad_y + h, pad_x : pad_x + w] = fg

    # Reflect kernel about its center for standard Minkowski dilation.
    k_reflected = k_bool[::-1, ::-1]
    out = np.zeros((h, w), dtype=bool)
    for ky, kx in np.argwhere(k_reflected):
        out |= padded[ky : ky + h, kx : kx + w]

    return np.where(out, np.uint8(255), np.uint8(0))


def opening(binary: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Perform binary morphological opening (erosion followed by dilation).

    Mathematical definition:
        ``A open B = (A erode B) dilate B``

    Useful for removing small isolated foreground noise specks while preserving
    the approximate shape and size of larger objects.

    Parameters
    ----------
    binary:
        2D binary input image.
    kernel:
        2D odd-sized structuring element.

    Returns
    -------
    np.ndarray
        Opened 2D binary image of dtype ``np.uint8`` with values in ``{0, 255}``.
    """
    return dilate(erode(binary, kernel), kernel)


def closing(binary: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Perform binary morphological closing (dilation followed by erosion).

    Mathematical definition:
        ``A close B = (A dilate B) erode B``

    Useful for filling small isolated background holes and narrow gaps inside
    foreground objects.

    Parameters
    ----------
    binary:
        2D binary input image.
    kernel:
        2D odd-sized structuring element.

    Returns
    -------
    np.ndarray
        Closed 2D binary image of dtype ``np.uint8`` with values in ``{0, 255}``.
    """
    return erode(dilate(binary, kernel), kernel)


def morphological_gradient(binary: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Compute the binary morphological gradient (``dilate - erode``).

    Mathematical definition:
        ``grad(A, B) = max((A dilate B) - (A erode B), 0)``

    Saturated subtraction prevents ``uint8`` underflow even for custom kernels
    that omit the center pixel. Highlights object boundaries/perimeters.

    Parameters
    ----------
    binary:
        2D binary input image.
    kernel:
        2D odd-sized structuring element.

    Returns
    -------
    np.ndarray
        Binary boundary mask of dtype ``np.uint8`` with values in ``{0, 255}``.
    """
    dilated = dilate(binary, kernel)
    eroded = erode(binary, kernel)
    return np.where(dilated > eroded, np.uint8(255), np.uint8(0))
