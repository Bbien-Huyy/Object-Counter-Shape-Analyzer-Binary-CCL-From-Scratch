# Object Counter & Shape Analyzer (From Scratch)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Core](https://img.shields.io/badge/Core-Pure%20NumPy%20Only-013243?logo=numpy&logoColor=white)
![Tests](https://img.shields.io/badge/Pytest-70%2F70%20Passed-brightgreen?logo=pytest&logoColor=white)
![Shape Accuracy](https://img.shields.io/badge/Shape%20Accuracy-100%25%20(36%2F36)-success)
![Course](https://img.shields.io/badge/HCMUS-MTH10317-1B365D)

> **Final Project for Image Analysis and Processing (MTH10317)** — Faculty of Mathematics and Computer Science, University of Science, VNU-HCM.  
> **Student:** Bien Nguyen Quang Huy (21110304) | **Supervisor:** Huynh Van Son

An end-to-end object counting and geometric shape analysis system implemented **100% from scratch** using pure Python and NumPy across all core modules in `src/`. Every algorithmic stage—ITU-R BT.601 grayscale conversion, Otsu thresholding, vectorized binary morphology, Two-Pass Connected-Component Labeling (CCL) with Union-Find, BFS CCL, and Moore-Neighbor shape analysis—is built without calling high-level image processing functions from OpenCV, SciPy, or scikit-image in the core pipeline.

---

## Animated 6-Stage Pipeline Demo

<table>
  <tr>
    <td align="center" width="50%">
      <img src="outputs/figures/pipeline_demo.gif" alt="Synthetic Pipeline Demo" /><br/>
      <b>Synthetic Dataset (6-Stage Progression)</b>
    </td>
    <td align="center" width="50%">
      <img src="outputs/figures/pipeline_demo_coins.gif" alt="Coins Pipeline Demo" /><br/>
      <b>Standard Real Image (<code>coins.png</code> — 24/24 Detected)</b>
    </td>
  </tr>
</table>

---

## Visual Pipeline Overview

### 1. Synthetic Dataset (512×512)
![Synthetic Pipeline](outputs/figures/fig1_pipeline_synthetic.png)

### 2. Standard Real Image (`coins.png` — 24/24 Objects Detected)
![Coins Pipeline](outputs/figures/fig2_pipeline_coins.png)

---

## System Architecture

```mermaid
flowchart LR
    A[RGB Image] --> B[Grayscale<br/>ITU-R BT.601]
    B --> C[Otsu Threshold<br/>Auto-Invert]
    C --> D[Binary Morphology<br/>Opening + Closing]
    D --> E[CCL From Scratch<br/>Two-Pass + Union-Find]
    E --> F[Shape Analyzer<br/>Area · Perimeter · Circularity · Extent]
    F --> G[Object Count & Annotated Output]
```

---

## Experimental Results

### Quantitative Benchmark (From-Scratch vs. OpenCV)

| Dataset Group | Images | Exact Match Rate | MAE (Scratch) | MAE (OpenCV) | Scratch Two-Pass (ms) | Scratch BFS (ms) | OpenCV (ms) | Speedup (CV/Scratch) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Synthetic** | 10 | 90.00% | 0.2000 | 0.2000 | 51.51 | 80.49 | 1.10 | 46.67× |
| **Standard (`coins.png`)** | 1 | 100.00% | 0.0000 | 0.0000 | 70.26 | 135.55 | 0.76 | 92.47× |
| **Overall** | **11** | **90.91%** | **0.1818** | **0.1818** | **53.21** | **85.50** | **1.07** | **49.62×** |

### Visual Analysis & Ablation Studies

<table>
  <tr>
    <td align="center" width="50%">
      <img src="outputs/figures/fig3_morphology_ablation.png" alt="Morphology Ablation" /><br/>
      <b>Morphology Ablation:</b> Salt-and-pepper noise removal &amp; <code>coins.png</code> count refinement (26 → 24)
    </td>
    <td align="center" width="50%">
      <img src="outputs/figures/fig5_shape_feature_space.png" alt="Shape Feature Space" /><br/>
      <b>Shape Feature Space:</b> 100% (36/36) cluster separation using <i>Circularity</i> &amp; <i>Extent</i>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="outputs/figures/fig6_benchmark_runtime.png" alt="Runtime Benchmark" /><br/>
      <b>Runtime Breakdown:</b> Two-Pass CCL accounts for 81.5% of total runtime and runs 1.75× faster than BFS
    </td>
    <td align="center" width="50%">
      <img src="outputs/figures/fig7_failure_cases.png" alt="Failure Cases" /><br/>
      <b>Error Analysis:</b> Under-counting on touching objects in <code>synth_hard_02.png</code> (8/10 detected)
    </td>
  </tr>
</table>

<details>
<summary><b>Click to expand: 4-Connectivity vs. 8-Connectivity CCL Walkthrough (8×8 Binary Grid)</b></summary>
<br/>
<p align="center">
  <img src="outputs/figures/fig4_connectivity_4_vs_8.png" alt="4 vs 8 Connectivity" width="85%" />
</p>
</details>

---

## Quick Start

```bash
# 1. Clone repository
git clone [https://github.com/Bbien-Huyy/Object-Counter-Shape-Analyzer-Binary-CCL-From-Scratch.git](https://github.com/Bbien-Huyy/Object-Counter-Shape-Analyzer-Binary-CCL-From-Scratch.git)
cd Object-Counter-Shape-Analyzer-Binary-CCL-From-Scratch

# 2. Setup virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Run unit tests (70/70 tests + AST import guard)
pytest -v

# 4. Reproduce all CSV tables & 300 DPI figures
python scripts/run_experiments.py
```

## Project Structure

```text
├── RULES.md                     # Strict from-scratch constraints (NumPy-only in src/)
├── src/                         # Pure Python + NumPy core modules
│   ├── io_utils.py              # Image I/O & ITU-R BT.601 grayscale conversion
│   ├── threshold.py             # Histogram & Otsu thresholding
│   ├── morphology.py            # Vectorized Erosion, Dilation, Opening, Closing
│   ├── ccl.py                   # Two-Pass + Union-Find & BFS (4/8-connectivity)
│   ├── shape_analyzer.py        # Moore-Neighbor perimeter & rule-based classifier
│   ├── pipeline.py              # End-to-end 6-stage pipeline with stage timers
│   └── benchmark.py             # OpenCV comparison baseline
├── scripts/                     # Synthetic generator, experiment runner, GIF & report builders
├── tests/                       # 70 unit tests (OpenCV cross-checks + AST import guards)
└── outputs/                     # Exported CSV tables, 300 DPI figures & demo GIFs
```
