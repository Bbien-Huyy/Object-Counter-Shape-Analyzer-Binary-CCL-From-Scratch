# Project Rules: Object Counter & Shape Analyzer (From Scratch)

## 1. Project Scope
Academic final project for Digital Image Processing (MTH10317).
Goal: Implement a complete Binary Image Processing + Connected-Component Labeling (CCL) + Shape Analysis pipeline **from scratch** using pure Python and NumPy, then benchmark it against OpenCV.

## 2. Strict "From Scratch" Constraints
- **Core modules (`src/io_utils.py`, `src/threshold.py`, `src/morphology.py`, `src/ccl.py`, `src/shape_analyzer.py`, `src/pipeline.py`):**
  - ALLOWED: Python standard library (`math`, `collections`, `typing`, `pathlib`, etc.) and `numpy`.
  - ALLOWED ONLY for file I/O in `src/io_utils.py`: `PIL.Image` or `cv2.imread` / `cv2.imwrite` (strictly for loading/saving raw arrays; grayscale conversion must be written manually).
  - FORBIDDEN: `cv2.threshold`, `cv2.cvtColor`, `cv2.morphologyEx`, `cv2.erode`, `cv2.dilate`, `cv2.connectedComponents`, `cv2.connectedComponentsWithStats`, `cv2.findContours`, `scipy.ndimage`, `skimage.measure`, `skimage.morphology`, `skimage.filters`.
- **Benchmark module (`src/benchmark.py`) & Data generator (`scripts/generate_synthetic.py`):**
  - ALLOWED: OpenCV (`cv2`), `scikit-image`, `pandas`, `matplotlib` for ground-truth comparison, visualization, and timing benchmarks.

## 3. Algorithmic & Implementation Standards
- Keep functions modular, deterministic, and easy to read for academic reporting.
- Use Python type hints (`np.ndarray`, `dict`, `list`, `tuple`) and concise docstrings describing inputs, outputs, and mathematical definitions.
- Explicitly document edge-case handling (padding modes, division by zero, empty foreground masks).
- Support both **4-connectivity** and **8-connectivity** in `src/ccl.py` (Two-Pass with Union-Find, plus optional BFS/DFS for verification).
- Shape features in `src/shape_analyzer.py` must include: `area`, `perimeter`, `centroid`, `bbox`, `aspect_ratio`, `circularity`, and rule-based `shape_label`.

## 4. Testing Requirements
- Every core module in `src/` must have corresponding unit tests in `tests/` using `pytest`.
- Include small binary matrix tests (e.g., 5x5 and 8x8 arrays) to verify manual step-by-step calculations (4-connected vs 8-connected, erosion/dilation, area/perimeter) for the final report.
- Never claim a task is complete until `pytest` passes.

## 5. Git & Workflow Discipline
- Work on one module at a time; do not modify unrelated modules.
- Do not commit large temporary files or raw cache artifacts (`__pycache__/`, `.pytest_cache/`, `.venv/`).
- Keep generated report figures in `outputs/figures/` at 300 DPI (PNG format).
