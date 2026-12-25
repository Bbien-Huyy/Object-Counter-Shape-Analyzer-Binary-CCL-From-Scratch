"""Run full experiments and export CSV tables and 300 DPI report figures.

Exports:
    outputs/tables/dataset_results.csv
    outputs/tables/benchmark_summary.csv
    outputs/tables/shape_accuracy.csv
    outputs/figures/fig1_pipeline_synthetic.png
    outputs/figures/fig2_pipeline_coins.png
    outputs/figures/fig3_morphology_ablation.png
    outputs/figures/fig4_connectivity_4_vs_8.png
    outputs/figures/fig5_shape_feature_space.png
    outputs/figures/fig6_benchmark_runtime.png
    outputs/figures/fig7_failure_cases.png
"""

from __future__ import annotations

from collections import Counter
import colorsys
import math
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.benchmark import compare_single_image
from src.ccl import ccl_two_pass
from src.io_utils import load_image
from src.pipeline import run_pipeline

DATA_DIR = ROOT_DIR / "data"
TABLES_DIR = ROOT_DIR / "outputs" / "tables"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"

DPI = 300

plt.rcParams.update(
    {
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.titlesize": 13,
        "figure.titleweight": "bold",
    }
)


def _colorize_labels(labels: np.ndarray, seed: int = 42) -> np.ndarray:
    """Convert an integer label map to a vivid RGB image (label 0 -> black)."""
    h, w = labels.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    max_label = int(labels.max()) if labels.size > 0 else 0
    if max_label == 0:
        return rgb

    rng = np.random.default_rng(seed)
    palette = np.zeros((max_label + 1, 3), dtype=np.uint8)
    # Golden-angle HSV spacing for high visual contrast across adjacent IDs.
    hues = [(i * 0.618033988749895) % 1.0 for i in range(max_label)]
    rng.shuffle(hues)
    for idx, hue in enumerate(hues, start=1):
        r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
        palette[idx] = (int(r * 255), int(g * 255), int(b * 255))

    return palette[labels]


def _format_shape_breakdown(objects: list[dict[str, Any]]) -> str:
    """Format a deterministic summary of detected shape labels."""
    if not objects:
        return "none"
    counts = Counter(str(obj["shape_label"]) for obj in objects)
    order = ("circle", "square", "rectangle", "triangle", "other")
    parts = [f"{lbl}:{counts[lbl]}" for lbl in order if counts[lbl] > 0]
    for lbl in sorted(counts):
        if lbl not in order:
            parts.append(f"{lbl}:{counts[lbl]}")
    return "; ".join(parts)


def _draw_annotated_objects(
    ax: plt.Axes,
    img_rgb: np.ndarray,
    objects: list[dict[str, Any]],
    *,
    compact: bool = False,
) -> None:
    """Overlay bounding boxes, centroids, and non-overlapping labels on an image."""
    ax.imshow(img_rgb)
    palette = {
        "circle": "#00E5FF",
        "square": "#76FF03",
        "rectangle": "#FFD600",
        "triangle": "#FF4081",
        "other": "#E0E0E0",
    }
    for idx, obj in enumerate(objects, start=1):
        x, y, w, h = obj["bbox"]
        cx, cy = obj["centroid"]
        label = str(obj["shape_label"])
        color = palette.get(label, "#FFFFFF")

        rect = patches.Rectangle(
            (x, y),
            w,
            h,
            linewidth=1.4 if compact else 1.8,
            edgecolor=color,
            facecolor="none",
        )
        ax.add_patch(rect)
        ax.plot(cx, cy, marker="+", markersize=5 if compact else 7, color="#FF1744", mew=1.4)

        text = f"#{idx}" if compact else f"#{idx} {label}"
        text_y = max(10, y - 4) if y > 16 else min(img_rgb.shape[0] - 6, y + h + 12)
        ax.text(
            x,
            text_y,
            text,
            color="white",
            fontsize=6.5 if compact else 7.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.72, edgecolor=color, linewidth=0.6),
            clip_on=True,
        )


def run_dataset_experiments(
    ground_truth_path: Path,
    *,
    runs: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all pipeline variants on ``ground_truth.csv`` and aggregate benchmarks."""
    gt_df = pd.read_csv(ground_truth_path)
    dataset_rows: list[dict[str, Any]] = []
    timing_rows: list[dict[str, Any]] = []

    warmed_up = False

    for _, row in gt_df.iterrows():
        rel_path = str(row["filename"])
        img_path = ROOT_DIR / rel_path
        if not img_path.is_file():
            print(f"[SKIP] Missing image file: {rel_path}")
            continue

        img = load_image(img_path)
        true_count = int(row["true_count"])

        if not warmed_up:
            # Warm up OpenCV/NumPy code paths so first-image cold start does not skew timings.
            _ = compare_single_image(img, true_count=true_count, runs=1, connectivity=8)
            warmed_up = True

        res_nomorph = run_pipeline(img, morph_ops=[], connectivity=8, ccl_method="two_pass")
        res_m8 = run_pipeline(img, connectivity=8, ccl_method="two_pass")
        res_m4 = run_pipeline(img, connectivity=4, ccl_method="two_pass")
        comp = compare_single_image(img, true_count=true_count, runs=runs, connectivity=8)

        m8_count = int(res_m8["count"])
        cv_count = int(comp["opencv_count"])

        dataset_rows.append(
            {
                "filename": rel_path,
                "group": str(row["group"]),
                "difficulty": str(row["difficulty"]),
                "true_count": true_count,
                "scratch_no_morph_count": int(res_nomorph["count"]),
                "scratch_morph_8conn_count": m8_count,
                "scratch_morph_4conn_count": int(res_m4["count"]),
                "opencv_count": cv_count,
                "abs_error_scratch": abs(m8_count - true_count),
                "abs_error_opencv": abs(cv_count - true_count),
                "shape_breakdown": _format_shape_breakdown(res_m8["objects"]),
            }
        )

        tp_t = comp["scratch_two_pass_timings_ms"]
        bfs_t = comp["scratch_bfs_timings_ms"]
        timing_rows.append(
            {
                "group": str(row["group"]),
                "abs_error_scratch": abs(m8_count - true_count),
                "abs_error_opencv": abs(cv_count - true_count),
                "exact_match_scratch": int(m8_count == true_count),
                "grayscale": float(tp_t["grayscale"]),
                "threshold": float(tp_t["threshold"]),
                "morphology": float(tp_t["morphology"]),
                "ccl_two_pass": float(tp_t["ccl"]),
                "ccl_bfs": float(bfs_t["ccl"]),
                "shape_analysis": float(tp_t["shape_analysis"]),
                "total_scratch_ms": float(comp["scratch_two_pass_ms"]),
                "total_bfs_ms": float(comp["scratch_bfs_ms"]),
                "total_opencv_ms": float(comp["opencv_ms"]),
            }
        )

    dataset_df = pd.DataFrame(dataset_rows)
    timing_df = pd.DataFrame(timing_rows)
    if timing_df.empty:
        return dataset_df, pd.DataFrame()

    summary_rows: list[dict[str, Any]] = []
    groups = list(dict.fromkeys(timing_df["group"].tolist())) + ["overall"]

    for grp in groups:
        sub = timing_df if grp == "overall" else timing_df[timing_df["group"] == grp]
        total_scratch = float(sub["total_scratch_ms"].mean())
        total_opencv = float(sub["total_opencv_ms"].mean())
        speedup = (total_scratch / total_opencv) if total_opencv > 0.0 else float("inf")

        summary_rows.append(
            {
                "group": grp,
                "n_images": int(len(sub)),
                "MAE": round(float(sub["abs_error_scratch"].mean()), 4),
                "MAE_opencv": round(float(sub["abs_error_opencv"].mean()), 4),
                "Exact Match Rate (%)": round(float(sub["exact_match_scratch"].mean() * 100.0), 2),
                "grayscale": round(float(sub["grayscale"].mean()), 3),
                "threshold": round(float(sub["threshold"].mean()), 3),
                "morphology": round(float(sub["morphology"].mean()), 3),
                "ccl_two_pass": round(float(sub["ccl_two_pass"].mean()), 3),
                "ccl_bfs": round(float(sub["ccl_bfs"].mean()), 3),
                "shape_analysis": round(float(sub["shape_analysis"].mean()), 3),
                "total_scratch_ms": round(total_scratch, 3),
                "total_bfs_ms": round(float(sub["total_bfs_ms"].mean()), 3),
                "total_opencv_ms": round(total_opencv, 3),
                "speedup_ratio": round(speedup, 2),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    return dataset_df, summary_df


def run_shape_accuracy_experiment(metadata_path: Path) -> pd.DataFrame:
    """Evaluate per-object geometric accuracy and shape classification on clean synthetic images."""
    meta_df = pd.read_csv(metadata_path)
    rows: list[dict[str, Any]] = []

    for rel_path, group_df in meta_df.groupby("filename", sort=False):
        img = load_image(ROOT_DIR / str(rel_path))
        res = run_pipeline(img, connectivity=8, ccl_method="two_pass", min_area=20)
        objects = res["objects"]

        used_ids: set[int] = set()
        for _, gt in group_df.iterrows():
            gt_cx = float(gt["center_x"])
            gt_cy = float(gt["center_y"])
            gt_area = int(gt["approx_area"])
            gt_label = str(gt["shape_type"])

            candidates = [obj for obj in objects if obj["id"] not in used_ids]
            if not candidates:
                rows.append(
                    {
                        "filename": str(rel_path),
                        "object_id": int(gt["object_id"]),
                        "true_shape_label": gt_label,
                        "pred_shape_label": "missing",
                        "correct": False,
                        "true_area": gt_area,
                        "pred_area": 0,
                        "area_error_pct": 100.0,
                        "true_cx": round(gt_cx, 2),
                        "true_cy": round(gt_cy, 2),
                        "pred_cx": float("nan"),
                        "pred_cy": float("nan"),
                        "centroid_error_px": float("nan"),
                        "circularity": 0.0,
                        "extent": 0.0,
                        "aspect_ratio": 0.0,
                    }
                )
                continue
            matched = min(
                candidates,
                key=lambda o: (o["centroid"][0] - gt_cx) ** 2 + (o["centroid"][1] - gt_cy) ** 2,
            )
            used_ids.add(int(matched["id"]))

            pred_cx, pred_cy = matched["centroid"]
            pred_area = int(matched["area"])
            area_err_pct = abs(pred_area - gt_area) / float(gt_area) * 100.0
            centroid_err_px = math.hypot(pred_cx - gt_cx, pred_cy - gt_cy)
            pred_label = str(matched["shape_label"])

            rows.append(
                {
                    "filename": str(rel_path),
                    "object_id": int(gt["object_id"]),
                    "true_shape_label": gt_label,
                    "pred_shape_label": pred_label,
                    "correct": bool(pred_label == gt_label),
                    "true_area": gt_area,
                    "pred_area": pred_area,
                    "area_error_pct": round(area_err_pct, 4),
                    "true_cx": round(gt_cx, 2),
                    "true_cy": round(gt_cy, 2),
                    "pred_cx": round(float(pred_cx), 2),
                    "pred_cy": round(float(pred_cy), 2),
                    "centroid_error_px": round(centroid_err_px, 4),
                    "circularity": round(float(matched["circularity"]), 4),
                    "extent": round(float(matched["extent"]), 4),
                    "aspect_ratio": round(float(matched["aspect_ratio"]), 4),
                }
            )

    return pd.DataFrame(rows)


def _save_pipeline_6panel(
    img_path: Path,
    out_path: Path,
    suptitle: str,
    *,
    compact_labels: bool = False,
) -> None:
    """Render a 6-panel pipeline progression figure at 300 DPI."""
    img = load_image(img_path)
    res = run_pipeline(img, connectivity=8, ccl_method="two_pass", min_area=20)
    ccl_rgb = _colorize_labels(res["labels"])

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.6))
    fig.suptitle(suptitle, y=0.98)

    panels = [
        (axes[0, 0], img, None, "(a) Original Input"),
        (axes[0, 1], res["gray"], "gray", "(b) Grayscale (BT.601)"),
        (
            axes[0, 2],
            res["binary"],
            "gray",
            f"(c) Otsu Binary (T={res['threshold_used']})",
        ),
        (axes[1, 0], res["cleaned"], "gray", "(d) Morphology Cleaned (Open+Close)"),
        (axes[1, 1], ccl_rgb, None, f"(e) Colored CCL Map (K={res['count']})"),
    ]

    for ax, data, cmap, title in panels:
        ax.imshow(data, cmap=cmap)
        ax.set_title(title, pad=6)
        ax.axis("off")

    ax_ann = axes[1, 2]
    _draw_annotated_objects(ax_ann, img, res["objects"], compact=compact_labels)
    ax_ann.set_title(f"(f) Annotated Result (Count={res['count']})", pad=6)
    ax_ann.axis("off")

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def generate_fig1_pipeline_synthetic() -> None:
    _save_pipeline_6panel(
        DATA_DIR / "synthetic" / "synth_easy_02.png",
        FIGURES_DIR / "fig1_pipeline_synthetic.png",
        "Pipeline Progression on Clean Synthetic Image (synth_easy_02.png)",
        compact_labels=False,
    )


def generate_fig2_pipeline_coins() -> None:
    _save_pipeline_6panel(
        DATA_DIR / "standard" / "coins.png",
        FIGURES_DIR / "fig2_pipeline_coins.png",
        "Pipeline Progression on Standard Benchmark (coins.png, N=24)",
        compact_labels=True,
    )


def generate_fig3_morphology_ablation() -> None:
    """Compare raw noisy Otsu CCL vs morphology-cleaned CCL on synth_medium_02.png."""
    img = load_image(DATA_DIR / "synthetic" / "synth_medium_02.png")
    res_raw = run_pipeline(img, morph_ops=[], connectivity=8, min_area=1)
    res_clean = run_pipeline(img, connectivity=8, min_area=1)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.2))
    fig.suptitle(
        "Morphology Ablation on Salt & Pepper Noise (synth_medium_02.png, True Count = 9)",
        y=0.98,
    )

    axes[0, 0].imshow(res_raw["binary"], cmap="gray")
    axes[0, 0].set_title("(a) Noisy Otsu Binary (No Morphology)", pad=6)
    axes[0, 0].axis("off")

    axes[0, 1].imshow(res_clean["cleaned"], cmap="gray")
    axes[0, 1].set_title("(b) Morphology-Cleaned (3x3 Open + Close)", pad=6)
    axes[0, 1].axis("off")

    axes[1, 0].imshow(_colorize_labels(res_raw["labels"]))
    axes[1, 0].set_title(
        f"(c) Raw CCL Without Morphology (Count = {res_raw['count']})",
        pad=6,
        color="#B71C1C",
    )
    axes[1, 0].axis("off")

    axes[1, 1].imshow(_colorize_labels(res_clean["labels"]))
    axes[1, 1].set_title(
        f"(d) Cleaned CCL With Morphology (Count = {res_clean['count']})",
        pad=6,
        color="#1B5E20",
    )
    axes[1, 1].axis("off")

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(FIGURES_DIR / "fig3_morphology_ablation.png", dpi=DPI)
    plt.close(fig)


def generate_fig4_connectivity_4_vs_8() -> None:
    """Create an 8x8 binary grid walkthrough comparing 4-connectivity vs 8-connectivity."""
    grid = np.array(
        [
            [0, 1, 1, 0, 0, 0, 1, 0],
            [0, 1, 0, 0, 0, 1, 0, 0],
            [0, 0, 1, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 1],
            [1, 0, 1, 0, 0, 0, 1, 0],
            [1, 0, 1, 0, 0, 1, 0, 0],
            [1, 1, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 1, 0, 1],
        ],
        dtype=np.uint8,
    )

    labels_4, n4 = ccl_two_pass(grid, connectivity=4)
    labels_8, n8 = ccl_two_pass(grid, connectivity=8)

    pastel = [
        "#FFFFFF",  # 0 background
        "#A6CEE3",
        "#B2DF8A",
        "#FB9A99",
        "#FDBF6F",
        "#CAB2D6",
        "#FFFF99",
        "#8DD3C7",
        "#FDB462",
        "#BEBADA",
        "#FFED6F",
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8))
    fig.suptitle("4-Connectivity vs 8-Connectivity CCL Walkthrough (8x8 Binary Grid)", y=0.98)

    panels = [
        (axes[0], grid, f"(a) Input Binary Grid (0/1)", True),
        (axes[1], labels_4, f"(b) 4-Connected CCL ({n4} Components)", False),
        (axes[2], labels_8, f"(c) 8-Connected CCL ({n8} Components)", False),
    ]

    h, w = grid.shape
    for ax, mat, title, is_binary in panels:
        rgba = np.ones((h, w, 3), dtype=float)
        for r in range(h):
            for c in range(w):
                val = int(mat[r, c])
                if is_binary:
                    hex_col = "#37474F" if val == 1 else "#F5F5F5"
                else:
                    hex_col = "#F5F5F5" if val == 0 else pastel[1 + ((val - 1) % (len(pastel) - 1))]
                rgba[r, c] = matplotlib.colors.to_rgb(hex_col)

        ax.imshow(rgba, interpolation="nearest")
        for r in range(h):
            for c in range(w):
                val = int(mat[r, c])
                if is_binary:
                    txt_col = "white" if val == 1 else "#9E9E9E"
                    txt = str(val)
                else:
                    txt_col = "#111111" if val > 0 else "#BDBDBD"
                    txt = str(val) if val > 0 else "0"
                ax.text(c, r, txt, ha="center", va="center", color=txt_col, fontsize=10, fontweight="bold")

        ax.set_xticks(range(w))
        ax.set_yticks(range(h))
        ax.set_xlabel("Column (x)")
        ax.set_ylabel("Row (y)")
        ax.set_xticks(np.arange(-0.5, w, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, h, 1), minor=True)
        ax.grid(which="minor", color="#757575", linestyle="-", linewidth=0.8)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.set_title(title, pad=8)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
    fig.savefig(FIGURES_DIR / "fig4_connectivity_4_vs_8.png", dpi=DPI)
    plt.close(fig)


def generate_fig5_shape_feature_space(shape_df: pd.DataFrame) -> None:
    """Plot Circularity vs Extent colored by true shape_label."""
    fig, ax = plt.subplots(figsize=(8.2, 6.0))

    styles = {
        "circle": ("#1E88E5", "o", "Circle"),
        "square": ("#43A047", "s", "Square"),
        "rectangle": ("#FB8C00", "D", "Rectangle"),
        "triangle": ("#E53935", "^", "Triangle"),
    }

    for shape_key, (color, marker, label) in styles.items():
        sub = shape_df[shape_df["true_shape_label"] == shape_key]
        ax.scatter(
            sub["circularity"],
            sub["extent"],
            c=color,
            marker=marker,
            s=75,
            alpha=0.88,
            edgecolors="black",
            linewidths=0.6,
            label=f"{label} (n={len(sub)})",
            zorder=3,
        )

    ax.axvline(0.78, color="#546E7A", linestyle="--", linewidth=1.1, label="Circularity = 0.78")
    ax.axhline(0.70, color="#78909C", linestyle=":", linewidth=1.2, label="Extent = 0.70")

    ax.set_xlabel("Circularity ($4\\pi A / P^2$)")
    ax.set_ylabel("Extent ($A / (w \\times h)$)")
    ax.set_title("Shape Feature Space: Circularity vs Extent (Clean Synthetic Dataset)")
    ax.set_xlim(0.45, 1.02)
    ax.set_ylim(0.42, 1.05)
    ax.grid(True, linestyle="--", alpha=0.35, zorder=0)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_shape_feature_space.png", dpi=DPI)
    plt.close(fig)


def generate_fig6_benchmark_runtime(summary_df: pd.DataFrame) -> None:
    """Two-panel runtime benchmark: per-stage breakdown and log-scale total comparison."""
    plot_df = summary_df[summary_df["group"] != "overall"].copy()
    groups = plot_df["group"].str.capitalize().tolist()
    x = np.arange(len(groups))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2))
    fig.suptitle("Runtime Benchmark: From-Scratch Pipeline vs OpenCV", y=0.98)

    # Panel (a): Stacked bar chart of Scratch Two-Pass per-stage runtime.
    stages = [
        ("grayscale", "Grayscale", "#42A5F5"),
        ("threshold", "Threshold", "#66BB6A"),
        ("morphology", "Morphology", "#FFA726"),
        ("ccl_two_pass", "CCL (Two-Pass)", "#EF5350"),
        ("shape_analysis", "Shape Analysis", "#AB47BC"),
    ]
    bottom = np.zeros(len(groups))
    for col, label, color in stages:
        vals = plot_df[col].to_numpy(dtype=float)
        ax1.bar(x, vals, width=0.52, bottom=bottom, label=label, color=color, edgecolor="white", linewidth=0.6)
        bottom += vals

    for idx, total in enumerate(bottom):
        ax1.text(x[idx], total + 1.2, f"{total:.1f} ms", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups)
    ax1.set_ylabel("Mean Runtime (ms)")
    ax1.set_ylim(0, max(bottom) * 1.18)
    ax1.set_title("(a) Scratch Pipeline Per-Stage Runtime Breakdown")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", frameon=True, fontsize=8.5)

    # Panel (b): Log-scale bar chart comparing Two-Pass vs BFS vs OpenCV.
    width = 0.25
    tp_vals = plot_df["total_scratch_ms"].to_numpy(dtype=float)
    bfs_vals = plot_df["total_bfs_ms"].to_numpy(dtype=float)
    cv_vals = plot_df["total_opencv_ms"].to_numpy(dtype=float)

    b1 = ax2.bar(x - width, tp_vals, width, label="Scratch (Two-Pass)", color="#1E88E5")
    b2 = ax2.bar(x, bfs_vals, width, label="Scratch (BFS)", color="#FB8C00")
    b3 = ax2.bar(x + width, cv_vals, width, label="OpenCV Baseline", color="#43A047")

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val * 1.12,
                f"{val:.2f}" if val < 10 else f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(groups)
    ax2.set_ylabel("Mean Total Runtime (ms, log scale)")
    ax2.set_ylim(min(cv_vals) * 0.4, max(bfs_vals) * 4.5)
    ax2.set_title("(b) Total Runtime Comparison (Log Scale)")
    ax2.grid(axis="y", which="both", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", frameon=True, fontsize=8.5)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(FIGURES_DIR / "fig6_benchmark_runtime.png", dpi=DPI)
    plt.close(fig)


def generate_fig7_failure_cases() -> None:
    """Visualize touching-object under-counting failure case (synth_hard_02.png)."""
    img = load_image(DATA_DIR / "synthetic" / "synth_hard_02.png")
    res = run_pipeline(img, connectivity=8, ccl_method="two_pass", min_area=20)
    ccl_rgb = _colorize_labels(res["labels"])

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8))
    fig.suptitle(
        "Failure Case Analysis: Touching Objects Cause Under-Counting (synth_hard_02.png)",
        y=0.98,
    )

    axes[0].imshow(img)
    axes[0].set_title("(a) Original (True Count = 10)", pad=6)
    axes[0].axis("off")

    axes[1].imshow(ccl_rgb)
    axes[1].set_title(f"(b) CCL Map (Merged Pairs -> {res['count']} Components)", pad=6)
    axes[1].axis("off")

    _draw_annotated_objects(axes[2], img, res["objects"], compact=False)
    axes[2].set_title(
        f"(c) Annotated Prediction (Pred = {res['count']}, Error = {res['count'] - 10})",
        pad=6,
        color="#B71C1C",
    )
    axes[2].axis("off")

    # Highlight merged touching circle pairs (area > 4500 px).
    for obj in res["objects"]:
        x, y, w, h = obj["bbox"]
        if obj["area"] > 4500:
            highlight = patches.Rectangle(
                (x - 4, y - 4),
                w + 8,
                h + 8,
                linewidth=2.0,
                linestyle="--",
                edgecolor="#FF1744",
                facecolor="none",
            )
            axes[2].add_patch(highlight)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
    fig.savefig(FIGURES_DIR / "fig7_failure_cases.png", dpi=DPI)
    plt.close(fig)


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Running dataset experiments...")
    dataset_df, summary_df = run_dataset_experiments(DATA_DIR / "ground_truth.csv", runs=5)
    dataset_df.to_csv(TABLES_DIR / "dataset_results.csv", index=False)
    summary_df.to_csv(TABLES_DIR / "benchmark_summary.csv", index=False)
    print(f"Saved {TABLES_DIR / 'dataset_results.csv'} ({len(dataset_df)} rows)")
    print(f"Saved {TABLES_DIR / 'benchmark_summary.csv'} ({len(summary_df)} rows)")

    print("Running shape accuracy evaluation...")
    shape_df = run_shape_accuracy_experiment(DATA_DIR / "synthetic_metadata.csv")
    shape_df.to_csv(TABLES_DIR / "shape_accuracy.csv", index=False)
    shape_acc = float(shape_df["correct"].mean() * 100.0)
    print(f"Saved {TABLES_DIR / 'shape_accuracy.csv'} ({len(shape_df)} rows, accuracy={shape_acc:.2f}%)")

    print("Generating 300 DPI figures...")
    generate_fig1_pipeline_synthetic()
    generate_fig2_pipeline_coins()
    generate_fig3_morphology_ablation()
    generate_fig4_connectivity_4_vs_8()
    generate_fig5_shape_feature_space(shape_df)
    generate_fig6_benchmark_runtime(summary_df)
    generate_fig7_failure_cases()
    print(f"All 7 figures saved to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
