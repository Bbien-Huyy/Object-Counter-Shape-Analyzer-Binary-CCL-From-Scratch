# Object Counter & Shape Analyzer (From Scratch)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Core](https://img.shields.io/badge/Core-Pure%20NumPy%20Only-013243?logo=numpy&logoColor=white)
![Tests](https://img.shields.io/badge/Pytest-70%2F70%20Passed-brightgreen?logo=pytest&logoColor=white)
![Shape Accuracy](https://img.shields.io/badge/Shape%20Accuracy-100%25%20(36%2F36)-success)
![Course](https://img.shields.io/badge/HCMUS-MTH10317-1B365D)

> **Final Project for the Image Analysis and Processing Course (MTH10317)** — Faculty of Mathematics and Computer Science, University of Science, Vietnam National University, Ho Chi Minh City (VNU-HCM).  
> **Student:** Bien Nguyen Quang Huy (21110304) | **Supervisor:** Huynh Van Son

The object counting and shape analysis system was implemented 100% from scratch using pure Python and NumPy throughout the core src/ directory. This includes custom implementations of Otsu Thresholding, Binary Morphology, Two-Pass Connected Component Labeling (CCL) with Union-Find, BFS-based CCL, and a Moore-Neighbor Shape Analyzer — without relying on high-level image processing functions from OpenCV, SciPy, or scikit-image in the core implementation.

---
<table>
  <tr>
    <td align="center" width="50%">
      <img src="outputs/figures/pipeline_demo.gif" alt="Synthetic Pipeline Demo" /><br/>
      <b>Synthetic Pipeline (6 Stages)</b>
    </td>
    <td align="center" width="50%">
      <img src="outputs/figures/pipeline_demo_coins.gif" alt="Coins Pipeline Demo" /><br/>
      <b>Real Image Demo (<code>coins.png</code> — 24/24)</b>
    </td>
  </tr>
</table>

## Visual Pipeline Demo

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
    F --> G[Count & Annotated Output]
```

---

## Experimental Results

### Quantitative Benchmark (Scratch vs. OpenCV)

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
      <b>Morphology Ablation:</b> Khử nhiễu trên ảnh nhiễu & <code>coins.png</code> (26 → 24)
    </td>
    <td align="center" width="50%">
      <img src="outputs/figures/fig5_shape_feature_space.png" alt="Shape Feature Space" /><br/>
      <b>Shape Feature Space:</b> Phân tách 100% (36/36) theo <i>Circularity</i> & <i>Extent</i>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="outputs/figures/fig6_benchmark_runtime.png" alt="Runtime Benchmark" /><br/>
      <b>Runtime Breakdown:</b> CCL Two-Pass chiếm 81.5% thời gian, nhanh hơn BFS 1.75×
    </td>
    <td align="center" width="50%">
      <img src="outputs/figures/fig7_failure_cases.png" alt="Failure Cases" /><br/>
      <b>Error Analysis:</b> Ca lỗi vật thể dính nhau trên <code>synth_hard_02.png</code> (8/10)
    </td>
  </tr>
</table>

<details>
<summary><b>Xem thêm: Minh họa 4-Connectivity vs. 8-Connectivity trên lưới 8×8</b></summary>
<br/>
<p align="center">
  <img src="outputs/figures/fig4_connectivity_4_vs_8.png" alt="4 vs 8 Connectivity" width="85%" />
</p>
</details>

---

## Quick Start

```bash
# 1. Clone repository
git clone [https://github.com/Bbien-Huyy/Object-Counter-Shape-Analyzer-Binary-CCL-From-Scratch-.git](https://github.com/Bbien-Huyy/Object-Counter-Shape-Analyzer-Binary-CCL-From-Scratch-.git)
cd Object-Counter-Shape-Analyzer-Binary-CCL-From-Scratch-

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
├── scripts/                     # Synthetic generator, experiment runner & report builder
├── tests/                       # 70 unit tests (OpenCV cross-checks + AST guards)
└── outputs/                     # Exported CSV tables & 300 DPI figures
```
