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
pytest
```
