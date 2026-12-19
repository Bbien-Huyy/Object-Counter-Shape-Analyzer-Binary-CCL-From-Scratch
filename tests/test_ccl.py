"""Unit tests for src/ccl.py (5x5 & 8x8 matrices, Union-Find, BFS & OpenCV cross-checks)."""

from __future__ import annotations

import ast
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.ccl import UnionFind, ccl_bfs, ccl_two_pass
from src.io_utils import load_image, to_grayscale
from src.threshold import binarize

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _bin255(matrix: list[list[int]]) -> np.ndarray:
    """Convert a {0, 1} nested list into a {0, 255} uint8 binary array."""
    return np.array(matrix, dtype=np.uint8) * np.uint8(255)


def _assert_same_partition(labels_a: np.ndarray, labels_b: np.ndarray) -> None:
    """Assert two label maps induce the exact same foreground pixel partition."""
    assert labels_a.shape == labels_b.shape
    np.testing.assert_array_equal(labels_a == 0, labels_b == 0)

    ids_a = np.unique(labels_a)
    ids_b = np.unique(labels_b)
    assert len(ids_a) == len(ids_b)

    # Check bijection between positive label IDs.
    mapping: dict[int, int] = {}
    reverse: dict[int, int] = {}
    fg_a = labels_a[labels_a > 0]
    fg_b = labels_b[labels_b > 0]
    for a, b in zip(fg_a.tolist(), fg_b.tolist()):
        if a in mapping:
            assert mapping[a] == b
        else:
            mapping[a] = b
        if b in reverse:
            assert reverse[b] == a
        else:
            reverse[b] = a


def test_union_find_path_compression_and_min_root() -> None:
    """Verify Union-Find merges by minimum root and compresses paths on find."""
    uf = UnionFind(1)  # index 0 reserved
    labels = [uf.make_set() for _ in range(5)]
    assert labels == [1, 2, 3, 4, 5]

    # Build a chain: 5 -> 4 -> 3 -> 2 -> 1 regardless of union argument order.
    assert uf.union(5, 4) == 4
    assert uf.union(3, 4) == 3
    assert uf.union(3, 2) == 2
    assert uf.union(1, 5) == 1

    # After find(5), path compression points 5 directly to root 1.
    assert uf.find(5) == 1
    assert uf.parent[5] == 1
    for lbl in labels:
        assert uf.find(lbl) == 1
        assert uf.parent[lbl] == 1

    with pytest.raises(ValueError):
        UnionFind(-1)
    with pytest.raises(ValueError):
        UnionFind(True)  # type: ignore[arg-type]
    with pytest.raises(IndexError):
        uf.find(99)


def test_ccl_5x5_diagonal_touching_4_vs_8_connectivity() -> None:
    """Diagonal-touching pixels yield 2 components under 4-conn and 1 under 8-conn."""
    img = _bin255(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 0, 0],
            [0, 1, 1, 0, 0],
            [0, 0, 0, 1, 1],
            [0, 0, 0, 1, 1],
        ]
    )

    expected_4 = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 0, 0],
            [0, 1, 1, 0, 0],
            [0, 0, 0, 2, 2],
            [0, 0, 0, 2, 2],
        ],
        dtype=np.int32,
    )
    expected_8 = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 0, 0],
            [0, 1, 1, 0, 0],
            [0, 0, 0, 1, 1],
            [0, 0, 0, 1, 1],
        ],
        dtype=np.int32,
    )

    tp_4, n_tp_4 = ccl_two_pass(img, connectivity=4)
    bfs_4, n_bfs_4 = ccl_bfs(img, connectivity=4)
    assert n_tp_4 == n_bfs_4 == 2
    assert tp_4.dtype == np.int32 and bfs_4.dtype == np.int32
    np.testing.assert_array_equal(tp_4, expected_4)
    np.testing.assert_array_equal(bfs_4, expected_4)

    tp_8, n_tp_8 = ccl_two_pass(img, connectivity=8)
    bfs_8, n_bfs_8 = ccl_bfs(img, connectivity=8)
    assert n_tp_8 == n_bfs_8 == 1
    assert tp_8.dtype == np.int32 and bfs_8.dtype == np.int32
    np.testing.assert_array_equal(tp_8, expected_8)
    np.testing.assert_array_equal(bfs_8, expected_8)

    # Cross-check against OpenCV
    cv_n4, cv_l4, _, _ = cv2.connectedComponentsWithStats(img, connectivity=4)
    cv_n8, cv_l8, _, _ = cv2.connectedComponentsWithStats(img, connectivity=8)
    assert cv_n4 - 1 == 2
    assert cv_n8 - 1 == 1
    _assert_same_partition(tp_4, cv_l4)
    _assert_same_partition(tp_8, cv_l8)


def test_ccl_5x5_u_shape_requires_union_find_merge() -> None:
    """Concave U-shape assigns distinct Pass-1 labels to arms and merges them in Pass 2."""
    img = _bin255(
        [
            [1, 0, 0, 0, 1],
            [1, 0, 1, 0, 1],
            [1, 0, 0, 0, 1],
            [1, 0, 0, 0, 1],
            [1, 1, 1, 1, 1],
        ]
    )
    # Outer U-shape (provisional arms 1 and 2 merged at bottom row) + inner isolated dot (label 2).
    expected = np.array(
        [
            [1, 0, 0, 0, 1],
            [1, 0, 2, 0, 1],
            [1, 0, 0, 0, 1],
            [1, 0, 0, 0, 1],
            [1, 1, 1, 1, 1],
        ],
        dtype=np.int32,
    )

    for conn in (4, 8):
        tp, n_tp = ccl_two_pass(img, connectivity=conn)
        bfs, n_bfs = ccl_bfs(img, connectivity=conn)
        assert n_tp == n_bfs == 2
        np.testing.assert_array_equal(tp, expected)
        np.testing.assert_array_equal(bfs, expected)

        cv_n, cv_lbl, _, _ = cv2.connectedComponentsWithStats(img, connectivity=conn)
        assert cv_n - 1 == 2
        _assert_same_partition(tp, cv_lbl)


def test_ccl_8x8_complex_concave_and_diagonal_bridges() -> None:
    """Verify 8x8 matrix with multi-arm comb merge, nested shape, and diagonal bridge."""
    img = _bin255(
        [
            [1, 0, 1, 0, 1, 0, 0, 1],
            [1, 0, 1, 0, 1, 0, 1, 0],
            [1, 1, 1, 0, 1, 0, 0, 0],
            [0, 0, 1, 1, 1, 0, 1, 1],
            [0, 0, 0, 0, 0, 0, 1, 1],
            [1, 0, 0, 1, 0, 0, 0, 0],
            [1, 1, 0, 1, 0, 1, 0, 1],
            [0, 1, 1, 1, 0, 1, 1, 1],
        ]
    )
    # Components breakdown:
    # - Top-left 3-prong comb (rows 0-3, cols 0-4): 1 component (requires 2 merges!)
    # - Top-right diagonal pair (0,7)-(1,6): 2 components under 4-conn, 1 under 8-conn
    # - Mid-right 2x2 block (rows 3-4, cols 6-7): 1 component
    # - Bottom-left stair U-shape (rows 5-7, cols 0-3): 1 component
    # - Bottom-right small U-shape (rows 6-7, cols 5-7): 1 component
    # Total: 6 components under 4-conn, 5 components under 8-conn.
    expected_counts = {4: 6, 8: 5}

    for conn, exp_count in expected_counts.items():
        tp, n_tp = ccl_two_pass(img, connectivity=conn)
        bfs, n_bfs = ccl_bfs(img, connectivity=conn)
        cv_n, cv_lbl, _, _ = cv2.connectedComponentsWithStats(img, connectivity=conn)

        assert tp.dtype == np.int32
        assert bfs.dtype == np.int32
        assert n_tp == n_bfs == cv_n - 1 == exp_count
        assert set(np.unique(tp)) == set(range(exp_count + 1))

        # Two-Pass and BFS must agree 100% on labels and groupings.
        np.testing.assert_array_equal(tp, bfs)
        _assert_same_partition(tp, cv_lbl)


@pytest.mark.parametrize("connectivity", [4, 8])
@pytest.mark.parametrize("density", [0.15, 0.45, 0.70])
def test_ccl_random_matrices_agree_with_bfs_and_opencv(
    connectivity: int, density: float
) -> None:
    """Cross-check ccl_two_pass, ccl_bfs, and cv2.connectedComponentsWithStats on random masks."""
    rng = np.random.default_rng(int(density * 1000) + connectivity)
    mask = (rng.random((48, 48)) < density).astype(np.uint8) * 255

    tp, n_tp = ccl_two_pass(mask, connectivity=connectivity)
    bfs, n_bfs = ccl_bfs(mask, connectivity=connectivity)
    cv_n, cv_lbl, _, _ = cv2.connectedComponentsWithStats(mask, connectivity=connectivity)

    assert n_tp == n_bfs == cv_n - 1
    np.testing.assert_array_equal(tp, bfs)
    _assert_same_partition(tp, cv_lbl)


@pytest.mark.parametrize("connectivity", [4, 8])
def test_ccl_matches_opencv_on_synthetic_and_standard_images(connectivity: int) -> None:
    """Cross-check Two-Pass and BFS CCL against OpenCV on project dataset images."""
    paths = [
        PROJECT_ROOT / "data" / "synthetic" / "synth_easy_01.png",
        PROJECT_ROOT / "data" / "synthetic" / "synth_easy_04.png",
        PROJECT_ROOT / "data" / "standard" / "coins.png",
    ]
    for path in paths:
        binary, _ = binarize(to_grayscale(load_image(path)))
        tp, n_tp = ccl_two_pass(binary, connectivity=connectivity)
        bfs, n_bfs = ccl_bfs(binary, connectivity=connectivity)
        cv_n, cv_lbl, _, _ = cv2.connectedComponentsWithStats(
            binary, connectivity=connectivity
        )

        assert n_tp == n_bfs == cv_n - 1, f"Count mismatch on {path.name}"
        np.testing.assert_array_equal(tp, bfs)
        _assert_same_partition(tp, cv_lbl)


def test_ccl_edge_cases_and_validation() -> None:
    """Verify all-zero, all-one, single-pixel, empty, boolean, and invalid inputs."""
    # All-zero mask
    zeros = np.zeros((10, 12), dtype=np.uint8)
    for fn in (ccl_two_pass, ccl_bfs):
        for conn in (4, 8):
            lbl, count = fn(zeros, connectivity=conn)
            assert count == 0
            assert lbl.dtype == np.int32
            assert lbl.shape == zeros.shape
            np.testing.assert_array_equal(lbl, np.zeros_like(zeros, dtype=np.int32))

    # All-ones mask
    ones = np.full((6, 7), 255, dtype=np.uint8)
    for fn in (ccl_two_pass, ccl_bfs):
        lbl, count = fn(ones, connectivity=8)
        assert count == 1
        np.testing.assert_array_equal(lbl, np.ones((6, 7), dtype=np.int32))

    # Single pixel
    single = np.zeros((5, 5), dtype=bool)
    single[2, 3] = True
    for fn in (ccl_two_pass, ccl_bfs):
        lbl, count = fn(single, connectivity=4)
        assert count == 1
        assert int(lbl[2, 3]) == 1
        assert int(np.count_nonzero(lbl)) == 1

    # Empty 2D array
    empty = np.empty((0, 0), dtype=np.uint8)
    for fn in (ccl_two_pass, ccl_bfs):
        lbl, count = fn(empty, connectivity=8)
        assert count == 0
        assert lbl.shape == (0, 0)
        assert lbl.dtype == np.int32

    # Invalid arguments raise ValueError
    for fn in (ccl_two_pass, ccl_bfs):
        with pytest.raises(ValueError):
            fn(np.zeros((4, 4, 3), dtype=np.uint8), connectivity=8)
        with pytest.raises(ValueError):
            fn(zeros, connectivity=6)
        with pytest.raises(ValueError):
            fn(zeros, connectivity=True)  # type: ignore[arg-type]


def test_ccl_module_uses_no_forbidden_imports() -> None:
    """Enforce RULES.md constraint: src/ccl.py must not import cv2, scipy, or skimage."""
    source = (PROJECT_ROOT / "src" / "ccl.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden = {"cv2", "scipy", "skimage"}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden
