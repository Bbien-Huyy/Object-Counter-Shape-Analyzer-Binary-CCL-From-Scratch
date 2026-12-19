# Object Counter & Shape Analyzer (Binary + CCL From Scratch)

Academic final project for Digital Image Processing (**MTH10317**).  
Implements a complete Binary Image Processing, Connected-Component Labeling (CCL), and Shape Analysis pipeline **from scratch** using pure Python and NumPy, and benchmarks it against OpenCV.

## Project Structure

```text
.
├── RULES.md                     # Strict "From Scratch" constraints & standards
├── README.md                    # Project overview and setup
├── requirements.txt             # Python dependencies
├── .gitignore                   # Git ignore rules
├── data/
│   ├── ground_truth.csv         # Ground-truth object counts & metadata
│   ├── synthetic/               # Generated synthetic test images
│   ├── standard/                # Standard benchmark images
│   └── real/                    # Real-world test images
├── src/
│   ├── __init__.py
│   ├── io_utils.py              # Image I/O and manual grayscale conversion
│   ├── threshold.py             # Thresholding algorithms (from scratch)
│   ├── morphology.py            # Binary morphological operations (from scratch)
│   ├── ccl.py                   # Connected-Component Labeling (4/8-conn)
│   ├── shape_analyzer.py        # Geometric feature extraction & shape labeling
│   ├── pipeline.py              # End-to-end object counting & analysis pipeline
│   └── benchmark.py             # Comparison & timing against OpenCV/skimage
├── tests/
│   └── __init__.py              # Unit tests (pytest)
├── scripts/
│   ├── generate_synthetic.py    # Synthetic dataset generator
│   └── run_experiments.py       # Experiment runner & figure/table generation
└── outputs/
    ├── figures/                 # Report figures (300 DPI PNG)
    └── tables/                  # Benchmark & evaluation tables
```

## Setup Instructions

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running Tests

```bash
.venv/bin/pytest -v
```

## Reproducing Experiments & Figures

```bash
# (Optional) Regenerate synthetic dataset & ground-truth CSVs
.venv/bin/python scripts/generate_synthetic.py

# Run all experiments, export CSV tables to outputs/tables/, and generate 300 DPI figures in outputs/figures/
.venv/bin/python scripts/run_experiments.py
```

## Experimental Results

Summary from [`outputs/tables/benchmark_summary.csv`](outputs/tables/benchmark_summary.csv) (5 timed runs per image, 8-connectivity with 3×3 elliptical opening + closing):

| Group | Images | MAE (Scratch) | MAE (OpenCV) | Exact Match Rate (%) | Scratch Two-Pass (ms) | Scratch BFS (ms) | OpenCV (ms) | Ratio (Scratch / OpenCV) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `synthetic` | 10 | 0.2000 | 0.2000 | 90.00% | 50.776 | 81.395 | 1.117 | 45.46× |
| `standard` (`coins.png`) | 1 | 0.0000 | 0.0000 | 100.00% | 62.420 | 127.988 | 0.753 | 82.91× |
| **Overall** | **11** | **0.1818** | **0.1818** | **90.91%** | **51.834** | **85.631** | **1.084** | **47.83×** |

- **Shape Classification Accuracy** ([`outputs/tables/shape_accuracy.csv`](outputs/tables/shape_accuracy.csv)): **100.00%** (36 / 36 objects across `synth_easy_01.png`–`synth_easy_04.png`).
- **Error Analysis**: The only counting error (`abs_error = 2`) occurs on `synth_hard_02.png`, where 2 pairs of touching circles merge into single connected components (predicted `8` vs true `10`) for both Scratch and OpenCV.
