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


## Real-World Dataset Evaluation

### Dataset Description

The real-world dataset contains 15 manually annotated images
(E1–E15), stored in `data/real/`. Ground-truth object counts
and difficulty levels are recorded in `data/ground_truth.csv`.

| Difficulty | Images | Characteristics |
| :--- | :---: | :--- |
| Easy | 4 | Isolated objects on simple backgrounds |
| Medium | 6 | Variations in object sizes, shapes, shadows and intensities |
| Hard | 5 | Strong shadows, low contrast, touching or overlapping objects |
| **Total** | **15** | **Real-world images** |

### Experimental Methodology

All experiments use the existing from-scratch pipeline with
Otsu thresholding, elliptical morphological operations,
8-connectivity and Two-Pass CCL.

| Parameter | Baseline | Tuned |
| :--- | :---: | :---: |
| Minimum component area | 20 | 1000 |
| Morphology kernel | 3×3 | 11×11 |
| Connectivity | 8 | 8 |
| CCL method | Two-Pass | Two-Pass |

### Quantitative Results

| Metric | Baseline | Tuned |
| :--- | :---: | :---: |
| MAE | 32.0000 | **1.0000** |
| RMSE | 55.8725 | **1.9494** |
| Exact Count Accuracy | 0.00% | **60.00%** |
| Correctly counted images | 0/15 | **9/15** |
| Mean runtime (ms) | 820.73 | 848.13 |

Parameter tuning reduces MAE by approximately 96.88%
and RMSE by 96.51%, with a measured runtime increase
of approximately 3.34%.

![Real Dataset Evaluation](outputs/figures/fig_real_eval.png)

![Baseline vs Tuned](outputs/figures/fig_real_comparison.png)

### Parameter Sensitivity Analysis

The minimum component area is evaluated at
20, 50, 100, 200, 500 and 1000 pixels.

Morphological kernel sizes of 3, 5, 7, 9 and 11
are evaluated with the minimum component area fixed at 1000.

![Minimum Area Experiment](outputs/figures/fig_real_min_area.png)

![Morphology Experiment](outputs/figures/fig_real_morphology.png)

| Kernel Size | MAE | RMSE | Exact Count Accuracy |
| :---: | :---: | :---: | :---: |
| 3×3 | 0.93 | 1.63 | 46.67% |
| 5×5 | 1.00 | 1.65 | 46.67% |
| 7×7 | 0.80 | 1.10 | 40.00% |
| 9×9 | 0.80 | 1.10 | 40.00% |
| 11×11 | 1.00 | 1.95 | **60.00%** |

The 7×7 and 9×9 kernels achieve the lowest MAE and RMSE.
The 11×11 kernel achieves the highest exact count accuracy
among the tested configurations and is selected because
exact object counting is the primary evaluation objective.

### Performance by Difficulty

| Difficulty | Images | Baseline Accuracy | Tuned Accuracy | Tuned MAE | Tuned RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Easy | 4 | 0% | 75.00% | 1.25 | 2.5000 |
| Medium | 6 | 0% | 33.33% | 1.50 | 2.2730 |
| Hard | 5 | 0% | 80.00% | 0.20 | 0.4472 |

The revised dataset provides a more balanced distribution
across the three difficulty levels. The higher accuracy
observed in the hard group reflects the characteristics
of these specific samples and should not be interpreted
as evidence that hard images are generally easier to process.

### Representative Visual Results

**Easy Case**

![Easy Case](outputs/figures/fig_real_easy.png)

**Medium Case**

![Medium Case](outputs/figures/fig_real_medium.png)

**Hard Case**

![Hard Case](outputs/figures/fig_real_hard.png)

Representative visual comparisons are exported at 150 DPI
to reduce repository size while maintaining readability.

### Limitations and Error Analysis

- Global Otsu thresholding is sensitive to uneven illumination,
  shadows and low-contrast backgrounds.
- Touching or overlapping objects may be merged into a single
  connected component.
- Small components may be removed by a fixed minimum area.
- Large morphological kernels may remove small objects or merge
  nearby objects.
- E5 contains one target object but produces six detections.
- E15 contains three target objects but produces eight detections.
- Shadows and fragmented foreground regions are possible causes
  of over-counting in these cases.
- Although the difficulty distribution is more balanced,
  the dataset remains small, with only 15 images.
- Parameters were selected and evaluated on the same 15 images.
  Therefore, the tuned results represent in-dataset experimental
  performance rather than independent generalization accuracy.

### Reproduce Real-World Experiments

Run from the project root:

```bash
python -m scripts.evaluate_real
```

The script generates seven CSV tables in `outputs/tables/`
and seven figures in `outputs/figures/`, including baseline
results, tuned results, parameter sensitivity experiments
and representative visual comparisons.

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
