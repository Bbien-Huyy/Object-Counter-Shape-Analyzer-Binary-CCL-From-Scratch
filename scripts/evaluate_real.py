
"""Evaluate object counting performance on real-world images."""

import csv
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.io_utils import load_image
from src.pipeline import run_pipeline
from scripts.run_experiments import _draw_annotated_objects


ROOT = Path(__file__).resolve().parents[1]
GROUND_TRUTH = ROOT / "data" / "ground_truth.csv"

OUTPUT_DIR = ROOT / "outputs"
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"


# ==================================================
# 1. EXPERIMENT CONFIGURATIONS
# ==================================================

BASELINE_CONFIG = {
    "connectivity": 8,
    "ccl_method": "two_pass",
    "min_area": 20,
    "morph_ops": [
        ("opening", "ellipse", 3),
        ("closing", "ellipse", 3),
    ],
}

TUNED_CONFIG = {
    "connectivity": 8,
    "ccl_method": "two_pass",
    "min_area": 1000,
    "morph_ops": [
        ("opening", "ellipse", 11),
        ("closing", "ellipse", 11),
    ],
}

MIN_AREA_VALUES = [20, 50, 100, 200, 500, 1000]
KERNEL_VALUES = [3, 5, 7, 9, 11]

REPRESENTATIVE_IMAGES = {
    "easy": "E13",
    "medium": "E9",
    "hard": "E15",
}


# ==================================================
# 2. DATA LOADING
# ==================================================

def load_samples():
    with GROUND_TRUTH.open(encoding="utf-8-sig") as f:
        samples = [
            row for row in csv.DictReader(f)
            if row["group"].strip().lower() == "real"
        ]

    if not samples:
        raise ValueError("No real images found.")

    for row in samples:
        image_path = ROOT / row["filename"]

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        row["difficulty"] = row["difficulty"].strip().lower()

    return samples


# ==================================================
# 3. EVALUATION METRICS
# ==================================================

def calculate_metrics(results):
    errors = np.array(
        [row["error"] for row in results],
        dtype=np.float64,
    )

    return {
        "total_images": len(results),
        "mae": round(float(np.mean(np.abs(errors))), 4),
        "rmse": round(float(np.sqrt(np.mean(errors ** 2))), 4),
        "accuracy_pct": round(
            float(np.mean(errors == 0) * 100), 4
        ),
        "mean_runtime_ms": round(
            float(np.mean([
                row["runtime_ms"] for row in results
            ])), 2
        ),
    }


def print_metrics(name, metrics):
    print(f"\n===== {name.upper()} SUMMARY =====")
    print(f"Total images: {metrics['total_images']}")
    print(f"MAE: {metrics['mae']:.2f}")
    print(f"RMSE: {metrics['rmse']:.2f}")
    print(
        f"Exact count accuracy: "
        f"{metrics['accuracy_pct']:.2f}%"
    )
    print(
        f"Mean runtime: "
        f"{metrics['mean_runtime_ms']:.2f} ms"
    )


# ==================================================
# 4. CSV EXPORT
# ==================================================

def save_csv(filename, rows):
    if not rows:
        return

    path = TABLES_DIR / filename

    with path.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)

    print("CSV saved:", path)


# ==================================================
# 5. REPRESENTATIVE VISUALIZATION
# ==================================================

def save_visual_comparison(
    image, baseline, tuned, row
):
    difficulty = row["difficulty"]
    name = Path(row["filename"]).stem
    true_count = int(row["true_count"])

    fig, axes = plt.subplots(
        2, 3, figsize=(15, 10)
    )

    for index, (label, result) in enumerate([
        ("Baseline", baseline),
        ("Tuned", tuned),
    ]):
        axes[index, 0].imshow(image)
        axes[index, 0].set_title(
            f"{label}: Original Image"
        )

        axes[index, 1].imshow(
            result["cleaned"],
            cmap="gray",
            vmin=0,
            vmax=255,
        )
        axes[index, 1].set_title(
            f"{label}: After Morphology"
        )

        _draw_annotated_objects(
            axes[index, 2],
            image,
            result["objects"],
            compact=True,
        )

        axes[index, 2].set_title(
            f"{label}: Count = {result['count']}"
        )

    for ax in axes.ravel():
        ax.axis("off")

    fig.suptitle(
        f"{difficulty.capitalize()} Case - {name} "
        f"(Ground Truth = {true_count})",
        fontsize=16,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.95])

    path = FIGURES_DIR / f"fig_real_{difficulty}.png"

    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("Visualization saved:", path)


# ==================================================
# 6. RUN EVALUATION
# ==================================================

def evaluate(samples, config, verbose=False):
    results = []

    for row in samples:
        image = load_image(ROOT / row["filename"])

        result = run_pipeline(image, **config)

        actual = int(row["true_count"])
        predicted = int(result["count"])

        error = predicted - actual
        abs_error = abs(error)

        relative_error = (
            abs_error / actual * 100
            if actual > 0 else ""
        )

        results.append({
            "filename": row["filename"],
            "difficulty": row["difficulty"],
            "true_count": actual,
            "predicted_count": predicted,
            "error": error,
            "abs_error": abs_error,
            "relative_error_pct": (
                round(relative_error, 2)
                if actual > 0 else ""
            ),
            "runtime_ms": round(
                result["timings_ms"]["total"], 2
            ),
        })

        if verbose:
            print(
                f"{Path(row['filename']).name:8s} | "
                f"{row['difficulty']:6s} | "
                f"True={actual:2d} | "
                f"Pred={predicted:2d} | "
                f"Error={error:+3d}"
            )

    return results


# ==================================================
# 7. MIN AREA EXPERIMENT
# ==================================================

def run_min_area_experiment(samples):
    rows = []

    print("\n===== MIN AREA EXPERIMENT =====")

    for area in MIN_AREA_VALUES:
        config = {
            **BASELINE_CONFIG,
            "min_area": area,
        }

        results = evaluate(samples, config)
        metrics = calculate_metrics(results)

        rows.append({
            "min_area": area,
            **metrics,
        })

        print(
            f"Min area={area:4d} | "
            f"MAE={metrics['mae']:.2f} | "
            f"RMSE={metrics['rmse']:.2f} | "
            f"Accuracy={metrics['accuracy_pct']:.2f}%"
        )

    save_csv(
        "real_min_area_experiment.csv",
        rows,
    )

    return rows


# ==================================================
# 8. MORPHOLOGY EXPERIMENT
# ==================================================

def run_morphology_experiment(samples):
    rows = []

    print("\n===== MORPHOLOGY EXPERIMENT =====")

    for k in KERNEL_VALUES:
        config = {
            **BASELINE_CONFIG,
            "min_area": 1000,
            "morph_ops": [
                ("opening", "ellipse", k),
                ("closing", "ellipse", k),
            ],
        }

        results = evaluate(samples, config)
        metrics = calculate_metrics(results)

        rows.append({
            "kernel_size": k,
            **metrics,
        })

        print(
            f"Kernel={k}x{k} | "
            f"MAE={metrics['mae']:.2f} | "
            f"RMSE={metrics['rmse']:.2f} | "
            f"Accuracy={metrics['accuracy_pct']:.2f}%"
        )

    save_csv(
        "real_morphology_experiment.csv",
        rows,
    )

    return rows


# ==================================================
# 9. OBJECT COUNT CHART
# ==================================================

def plot_count_comparison(baseline, tuned):
    names = [
        Path(row["filename"]).stem
        for row in baseline
    ]

    actual = [
        row["true_count"] for row in baseline
    ]

    base_counts = [
        row["predicted_count"] for row in baseline
    ]

    tuned_counts = [
        row["predicted_count"] for row in tuned
    ]

    x = np.arange(len(names))
    width = 0.26

    fig, ax = plt.subplots(figsize=(15, 6))

    ax.bar(
        x - width,
        actual,
        width,
        label="Ground Truth",
        color="#64748b",
    )

    ax.bar(
        x,
        base_counts,
        width,
        label="Baseline",
        color="#ef4444",
    )

    ax.bar(
        x + width,
        tuned_counts,
        width,
        label="Tuned",
        color="#2563eb",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_xlabel("Real Images")
    ax.set_ylabel("Object Count")
    ax.set_title("Real Dataset Object Count Evaluation")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "fig_real_eval.png",
        dpi=300,
    )

    plt.close(fig)


# ==================================================
# 10. BASELINE VS TUNED CHART
# ==================================================

def plot_metric_comparison(baseline, tuned):
    fig, axes = plt.subplots(
        1, 3, figsize=(13, 5)
    )

    metrics = [
        ("mae", "MAE"),
        ("rmse", "RMSE"),
        ("accuracy_pct", "Exact Count Accuracy (%)"),
    ]

    for ax, (key, title) in zip(axes, metrics):
        values = [baseline[key], tuned[key]]

        bars = ax.bar(
            ["Baseline", "Tuned"],
            values,
            color=["#ef4444", "#2563eb"],
        )

        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)

        upper = max(values)
        ax.set_ylim(0, max(1, upper * 1.2))

    fig.suptitle(
        "Baseline vs Tuned Configuration"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "fig_real_comparison.png",
        dpi=300,
    )

    plt.close(fig)


# ==================================================
# 11. PARAMETER EXPERIMENT CHARTS
# ==================================================

def plot_experiment(
    rows, parameter, xlabel, filename
):
    x = [row[parameter] for row in rows]

    mae = [row["mae"] for row in rows]
    rmse = [row["rmse"] for row in rows]
    accuracy = [
        row["accuracy_pct"] for row in rows
    ]

    fig, axes = plt.subplots(
        1, 2, figsize=(13, 5)
    )

    axes[0].plot(
        x, mae, marker="o", label="MAE"
    )

    axes[0].plot(
        x, rmse, marker="s", label="RMSE"
    )

    axes[0].set_xlabel(xlabel)
    axes[0].set_ylabel("Counting Error")
    axes[0].set_xticks(x)
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(
        x,
        accuracy,
        marker="o",
        color="#16a34a",
    )

    axes[1].set_xlabel(xlabel)
    axes[1].set_ylabel("Exact Count Accuracy (%)")
    axes[1].set_xticks(x)
    axes[1].set_ylim(0, 100)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / filename,
        dpi=300,
    )

    plt.close(fig)


# ==================================================
# 12. DIFFICULTY ANALYSIS
# ==================================================

def save_difficulty_metrics(baseline, tuned):
    rows = []

    for name, results in [
        ("baseline", baseline),
        ("tuned", tuned),
    ]:
        for difficulty in ["easy", "medium", "hard"]:
            subset = [
                row for row in results
                if row["difficulty"] == difficulty
            ]

            if subset:
                rows.append({
                    "configuration": name,
                    "difficulty": difficulty,
                    **calculate_metrics(subset),
                })

    save_csv(
        "real_difficulty_metrics.csv",
        rows,
    )


# ==================================================
# 13. MAIN
# ==================================================

def main():
    TABLES_DIR.mkdir(
        parents=True, exist_ok=True
    )

    FIGURES_DIR.mkdir(
        parents=True, exist_ok=True
    )

    samples = load_samples()

    print(f"Total real images: {len(samples)}")

    # Baseline evaluation
    print("\n===== BASELINE CONFIGURATION =====")

    baseline = evaluate(
        samples,
        BASELINE_CONFIG,
        verbose=True,
    )

    baseline_metrics = calculate_metrics(baseline)

    print_metrics("Baseline", baseline_metrics)

    # Tuned evaluation
    print("\n===== TUNED CONFIGURATION =====")

    tuned = evaluate(
        samples,
        TUNED_CONFIG,
        verbose=True,
    )

    tuned_metrics = calculate_metrics(tuned)

    print_metrics("Tuned", tuned_metrics)

    # Export detailed results
    save_csv("real_results_baseline.csv", baseline)
    save_csv("real_results_tuned.csv", tuned)

    # Preserve the original output filename
    save_csv("real_results.csv", baseline)

    # Export summary comparison
    save_csv(
        "real_comparison.csv",
        [
            {
                "configuration": "baseline",
                "min_area": 20,
                "kernel_size": 3,
                **baseline_metrics,
            },
            {
                "configuration": "tuned",
                "min_area": 1000,
                "kernel_size": 11,
                **tuned_metrics,
            },
        ],
    )

    # Evaluation by difficulty
    save_difficulty_metrics(baseline, tuned)

    # Parameter experiments
    area_rows = run_min_area_experiment(samples)
    kernel_rows = run_morphology_experiment(samples)

    # Charts
    plot_count_comparison(baseline, tuned)

    plot_metric_comparison(
        baseline_metrics,
        tuned_metrics,
    )

    plot_experiment(
        area_rows,
        "min_area",
        "Minimum Component Area (pixels)",
        "fig_real_min_area.png",
    )

    plot_experiment(
        kernel_rows,
        "kernel_size",
        "Morphology Kernel Size",
        "fig_real_morphology.png",
    )

    # Representative images
    for difficulty, preferred in REPRESENTATIVE_IMAGES.items():
        candidates = [
            row for row in samples
            if row["difficulty"] == difficulty
        ]

        if not candidates:
            continue

        row = next(
            (
                item for item in candidates
                if Path(item["filename"]).stem == preferred
            ),
            candidates[0],
        )

        image = load_image(ROOT / row["filename"])

        base_result = run_pipeline(
            image, **BASELINE_CONFIG
        )

        tuned_result = run_pipeline(
            image, **TUNED_CONFIG
        )

        save_visual_comparison(
            image,
            base_result,
            tuned_result,
            row,
        )

    print("\n===== EVALUATION COMPLETED =====")
    print("Tables:", TABLES_DIR)
    print("Figures:", FIGURES_DIR)


if __name__ == "__main__":
    main()
