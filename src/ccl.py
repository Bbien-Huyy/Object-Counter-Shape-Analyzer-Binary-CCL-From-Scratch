"""Connected-Component Labeling (4- and 8-connectivity) implemented from scratch.

Strictly uses only the Python standard library and NumPy.
Provides:
    - :class:`UnionFind`: Disjoint Set Union with path compression and
      union-by-min-root.
    - :func:`ccl_two_pass`: Classic Two-Pass CCL using Union-Find.
    - :func:`ccl_bfs`: Secondary BFS-based CCL using ``collections.deque`` for
      algorithmic cross-verification and benchmarking.
"""

from __future__ import annotations

from collections import deque

import numpy as np


def _validate_binary_and_connectivity(
    binary: np.ndarray, connectivity: int
) -> tuple[np.ndarray, int]:
    """Validate 2D binary input mask and connectivity (4 or 8)."""
    arr = np.asarray(binary)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D binary image (H, W), got shape {arr.shape}.")

    if isinstance(connectivity, bool) or connectivity not in (4, 8):
        raise ValueError(
            f"connectivity must be 4 or 8, got {connectivity!r}."
        )

    return arr > 0, int(connectivity)


class UnionFind:
    """Disjoint Set Union (DSU) with path compression and union-by-min-root.

    Each element ``x`` is an integer label ``0 <= x < len(parent)``.
    Using union-by-min-root ensures every equivalence class is canonically
    represented by its smallest provisional label, which preserves raster-scan
    discovery order during Two-Pass Connected-Component Labeling.
    """

    def __init__(self, size: int = 0) -> None:
        """Initialize a Union-Find structure with ``size`` singleton sets ``0..size-1``.

        Parameters
        ----------
        size:
            Initial number of singleton elements (must be non-negative).
        """
        if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 0:
            raise ValueError(f"size must be a non-negative integer, got {size!r}.")
        self.parent: list[int] = list(range(int(size)))

    def make_set(self) -> int:
        """Create and return a new singleton label."""
        label = len(self.parent)
        self.parent.append(label)
        return label

    def find(self, x: int) -> int:
        """Find the canonical root of ``x`` with iterative path compression.

        Parameters
        ----------
        x:
            Element label in ``[0, len(parent) - 1]``.

        Returns
        -------
        int
            Root representative of ``x``'s equivalence class.
        """
        parent = self.parent
        if x < 0 or x >= len(parent):
            raise IndexError(f"Label {x} out of range [0, {len(parent) - 1}].")

        root = x
        while parent[root] != root:
            root = parent[root]

        # Path compression: point every visited node directly to root.
        curr = x
        while parent[curr] != root:
            nxt = parent[curr]
            parent[curr] = root
            curr = nxt

        return root

    def union(self, a: int, b: int) -> int:
        """Merge the equivalence classes of ``a`` and ``b`` using union-by-min-root.

        The smaller root always becomes the parent of the larger root.

        Parameters
        ----------
        a, b:
            Element labels to merge.

        Returns
        -------
        int
            The canonical (minimum) root of the merged set.
        """
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return ra
        if ra < rb:
            self.parent[rb] = ra
            return ra
        self.parent[ra] = rb
        return rb


def ccl_two_pass(
    binary: np.ndarray, connectivity: int = 8
) -> tuple[np.ndarray, int]:
    """Perform Two-Pass Connected-Component Labeling from scratch.

    Algorithm:
        - **Pass 1 (Provisional labeling & equivalence recording)**:
          Scan pixels in row-major order. For each foreground pixel, inspect
          already-visited neighbors:
          - 4-connectivity: top ``(r-1, c)`` and left ``(r, c-1)``.
          - 8-connectivity: top-left ``(r-1, c-1)``, top ``(r-1, c)``,
            top-right ``(r-1, c+1)``, and left ``(r, c-1)``.
          If no neighbor is foreground, allocate a new provisional label.
          Otherwise, assign the minimum neighbor label and record equivalences
          between all foreground neighbor labels in :class:`UnionFind`.
        - **Pass 2 (Label resolution & compaction)**:
          Resolve each provisional label to its canonical root and remap roots
          to consecutive integers ``1..N`` (with ``0`` preserved as background).

    Edge cases:
        - Empty 2D arrays (shape ``(0, 0)`` or zero-sized dimension) return an
          empty ``int32`` label array and ``num_objects = 0``.
        - All-zero masks return an all-zero ``int32`` array and ``num_objects = 0``.
        - Non-zero pixels of any numeric or boolean dtype are treated as foreground.

    Parameters
    ----------
    binary:
        2D binary image array (non-zero treated as foreground).
    connectivity:
        Pixel neighborhood connectivity: ``4`` or ``8`` (default ``8``).

    Returns
    -------
    tuple[np.ndarray, int]
        ``(labels, num_objects)`` where ``labels`` has shape ``(H, W)``,
        dtype ``np.int32``, background ``0``, and object IDs ``1..num_objects``.

    Raises
    ------
    ValueError
        If ``binary`` is not 2D or ``connectivity`` is not ``4`` or ``8``.
    """
    fg, conn = _validate_binary_and_connectivity(binary, connectivity)
    h, w = fg.shape

    if h == 0 or w == 0:
        return np.empty((h, w), dtype=np.int32), 0
    if not np.any(fg):
        return np.zeros((h, w), dtype=np.int32), 0

    fg_rows = fg.tolist()
    provisional: list[list[int]] = [[0] * w for _ in range(h)]

    # Index 0 is reserved for background; foreground provisional labels start at 1.
    uf = UnionFind(1)
    uf_make_set = uf.make_set
    uf_union = uf.union

    # Pass 1: Row-by-row scan with provisional label assignment.
    if conn == 4:
        for r in range(h):
            fg_row = fg_rows[r]
            curr_row = provisional[r]
            prev_row = provisional[r - 1] if r > 0 else None

            for c in range(w):
                if not fg_row[c]:
                    continue

                top = prev_row[c] if prev_row is not None else 0
                left = curr_row[c - 1] if c > 0 else 0

                if top == 0 and left == 0:
                    curr_row[c] = uf_make_set()
                elif top != 0 and left == 0:
                    curr_row[c] = top
                elif left != 0 and top == 0:
                    curr_row[c] = left
                else:
                    if top <= left:
                        curr_row[c] = top
                        if top != left:
                            uf_union(top, left)
                    else:
                        curr_row[c] = left
                        uf_union(left, top)
    else:
        w_minus_1 = w - 1
        for r in range(h):
            fg_row = fg_rows[r]
            curr_row = provisional[r]
            prev_row = provisional[r - 1] if r > 0 else None

            for c in range(w):
                if not fg_row[c]:
                    continue

                neighbors: list[int] = []
                if prev_row is not None:
                    if c > 0:
                        tl = prev_row[c - 1]
                        if tl:
                            neighbors.append(tl)
                    top = prev_row[c]
                    if top:
                        neighbors.append(top)
                    if c < w_minus_1:
                        tr = prev_row[c + 1]
                        if tr:
                            neighbors.append(tr)
                if c > 0:
                    left = curr_row[c - 1]
                    if left:
                        neighbors.append(left)

                if not neighbors:
                    curr_row[c] = uf_make_set()
                else:
                    min_label = min(neighbors)
                    curr_row[c] = min_label
                    for nb in neighbors:
                        if nb != min_label:
                            uf_union(min_label, nb)

    # Pass 2: Build root-to-consecutive-ID lookup table and remap labels.
    max_provisional = len(uf.parent) - 1
    lut = np.zeros(max_provisional + 1, dtype=np.int32)
    root_to_id: dict[int, int] = {}
    num_objects = 0

    for lbl in range(1, max_provisional + 1):
        root = uf.find(lbl)
        final_id = root_to_id.get(root)
        if final_id is None:
            num_objects += 1
            root_to_id[root] = num_objects
            final_id = num_objects
        lut[lbl] = final_id

    provisional_arr = np.asarray(provisional, dtype=np.int32)
    labels = lut[provisional_arr]
    return labels, num_objects


def ccl_bfs(
    binary: np.ndarray, connectivity: int = 8
) -> tuple[np.ndarray, int]:
    """Perform Breadth-First Search (BFS) Connected-Component Labeling from scratch.

    Uses ``collections.deque`` to flood-fill each unlabeled foreground pixel in
    row-major discovery order. Because each component is discovered at its
    top-leftmost pixel in raster order, its consecutive labels ``1..N`` match
    :func:`ccl_two_pass`.

    Edge cases:
        - Empty 2D arrays return an empty ``int32`` label array and ``0``.
        - All-zero masks return an all-zero ``int32`` array and ``0``.

    Parameters
    ----------
    binary:
        2D binary image array (non-zero treated as foreground).
    connectivity:
        Pixel neighborhood connectivity: ``4`` or ``8`` (default ``8``).

    Returns
    -------
    tuple[np.ndarray, int]
        ``(labels, num_objects)`` where ``labels`` has shape ``(H, W)``,
        dtype ``np.int32``, background ``0``, and object IDs ``1..num_objects``.

    Raises
    ------
    ValueError
        If ``binary`` is not 2D or ``connectivity`` is not ``4`` or ``8``.
    """
    fg, conn = _validate_binary_and_connectivity(binary, connectivity)
    h, w = fg.shape

    if h == 0 or w == 0:
        return np.empty((h, w), dtype=np.int32), 0
    if not np.any(fg):
        return np.zeros((h, w), dtype=np.int32), 0

    if conn == 4:
        offsets: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))
    else:
        offsets = (
            (-1, -1),
            (-1, 0),
            (-1, 1),
            (0, -1),
            (0, 1),
            (1, -1),
            (1, 0),
            (1, 1),
        )

    fg_rows = fg.tolist()
    labels_rows: list[list[int]] = [[0] * w for _ in range(h)]
    queue: deque[tuple[int, int]] = deque()
    num_objects = 0

    for r in range(h):
        fg_row = fg_rows[r]
        lbl_row = labels_rows[r]
        for c in range(w):
            if not fg_row[c] or lbl_row[c] != 0:
                continue

            num_objects += 1
            lbl_row[c] = num_objects
            queue.append((r, c))

            while queue:
                cr, cc = queue.popleft()
                for dr, dc in offsets:
                    nr = cr + dr
                    nc = cc + dc
                    if 0 <= nr < h and 0 <= nc < w:
                        if fg_rows[nr][nc] and labels_rows[nr][nc] == 0:
                            labels_rows[nr][nc] = num_objects
                            queue.append((nr, nc))

    return np.asarray(labels_rows, dtype=np.int32), num_objects
