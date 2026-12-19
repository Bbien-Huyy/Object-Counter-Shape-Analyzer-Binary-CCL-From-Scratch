"""Image I/O utilities and manual grayscale conversion."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image

PathLike = Union[str, Path]


def load_image(path: PathLike) -> np.ndarray:
    """Load an image from disk as an RGB ``uint8`` NumPy array.

    Parameters
    ----------
    path:
        Filesystem path to the input image.

    Returns
    -------
    np.ndarray
        Image array with shape ``(H, W, 3)`` and dtype ``np.uint8``.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Image file not found: {file_path}")

    with Image.open(file_path) as img:
        rgb_img = img.convert("RGB")
        return np.asarray(rgb_img, dtype=np.uint8)


def to_grayscale(img: np.ndarray) -> np.ndarray:
    """Convert an RGB image to grayscale from scratch using ITU-R BT.601 luma.

    Mathematical definition:
        ``Y = round(0.299 * R + 0.587 * G + 0.114 * B)``

    Edge cases:
        - 2D ``(H, W)`` arrays are treated as already-grayscale and returned as
          ``uint8`` (clipped to ``[0, 255]`` if needed).
        - 3D ``(H, W, 1)`` arrays are squeezed to 2D ``(H, W)`` ``uint8``.
        - 3D ``(H, W, 4)`` (RGBA) arrays use the first three channels (RGB).

    Parameters
    ----------
    img:
        Input image array of shape ``(H, W)``, ``(H, W, 1)``, ``(H, W, 3)``,
        or ``(H, W, 4)``.

    Returns
    -------
    np.ndarray
        Grayscale image array with shape ``(H, W)`` and dtype ``np.uint8``.

    Raises
    ------
    ValueError
        If ``img`` does not have a supported 2D or 3D shape.
    """
    arr = np.asarray(img)

    if arr.ndim == 2:
        if arr.dtype == np.uint8:
            return arr.copy()
        return np.clip(np.round(arr), 0, 255).astype(np.uint8)

    if arr.ndim == 3:
        channels = arr.shape[2]
        if channels == 1:
            squeezed = arr[:, :, 0]
            if squeezed.dtype == np.uint8:
                return squeezed.copy()
            return np.clip(np.round(squeezed), 0, 255).astype(np.uint8)

        if channels in (3, 4):
            rgb = arr[:, :, :3].astype(np.float64)
            gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
            return np.clip(np.round(gray), 0, 255).astype(np.uint8)

    raise ValueError(
        f"Expected 2D (H, W) or 3D (H, W, 1|3|4) image array, got shape {arr.shape}."
    )


def save_image(img: np.ndarray, path: PathLike) -> None:
    """Save a 2D or 3D ``uint8`` NumPy array as an image file using ``PIL.Image``.

    Creates parent directories automatically if they do not exist.

    Parameters
    ----------
    img:
        Image array of shape ``(H, W)``, ``(H, W, 1)``, ``(H, W, 3)``,
        or ``(H, W, 4)`` with ``uint8`` values in ``[0, 255]``.
    path:
        Destination file path.

    Raises
    ------
    ValueError
        If ``img`` has an unsupported shape or non-uint8 dtype.
    """
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image array, got dtype {arr.dtype}.")

    if arr.ndim == 2:
        pil_img = Image.fromarray(arr)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        pil_img = Image.fromarray(arr[:, :, 0])
    elif arr.ndim == 3 and arr.shape[2] == 3:
        pil_img = Image.fromarray(arr)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        pil_img = Image.fromarray(arr)
    else:
        raise ValueError(
            f"Expected 2D (H, W) or 3D (H, W, 1|3|4) image array, got shape {arr.shape}."
        )

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_img.save(out_path)
