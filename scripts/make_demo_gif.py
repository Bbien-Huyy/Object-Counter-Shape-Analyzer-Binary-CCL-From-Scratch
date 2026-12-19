"""Generate an animated GIF showcasing the 6-stage Object Counter & Shape Analyzer pipeline."""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.io_utils import load_image
from src.pipeline import run_pipeline


def colorize_labels(labels: np.ndarray) -> np.ndarray:
    """Map integer component labels to vivid RGB colors on a dark background."""
    h, w = labels.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    unique_ids = np.unique(labels)
    unique_ids = unique_ids[unique_ids > 0]
    cmap = plt.get_cmap("tab20")
    for idx, label_id in enumerate(unique_ids):
        color = (np.array(cmap(idx % 20)[:3]) * 255).astype(np.uint8)
        rgb[labels == label_id] = color
    return rgb


def render_frame(
    img: np.ndarray,
    step_idx: int,
    total_steps: int,
    title: str,
    subtitle: str,
    objects: list[dict] | None = None,
    cmap: str | None = None,
) -> Image.Image:
    """Render a single pipeline stage frame into a Pillow RGB Image."""
    fig, ax = plt.subplots(figsize=(6.4, 6.8), dpi=110)
    fig.patch.set_facecolor("#0D1117")
    ax.set_facecolor("#0D1117")

    if cmap:
        ax.imshow(img, cmap=cmap, vmin=0, vmax=255)
    else:
        ax.imshow(img)

    # Vẽ bounding box, tâm khối và nhãn hình dáng ở bước cuối
    if objects:
        for obj in objects:
            x, y, w, h = obj["bbox"]
            cx, cy = obj["centroid"]
            label_text = f"#{obj['id']} {obj['shape_label']}"

            rect = patches.Rectangle(
                (x, y), w, h, linewidth=1.8, edgecolor="#00E676", facecolor="none"
            )
            ax.add_patch(rect)
            ax.plot(cx, cy, marker="o", markersize=4, color="#FF5252")
            ax.text(
                x,
                max(10, y - 5),
                label_text,
                color="#FFFFFF",
                fontsize=7.5,
                fontweight="bold",
                bbox=dict(facecolor="#0D1117", alpha=0.75, edgecolor="none", pad=1.5),
            )

    ax.axis("off")

    # Tiêu đề + phụ đề
    fig.suptitle(
        f"Step {step_idx}/{total_steps}: {title}",
        color="#F0F6FC",
        fontsize=13,
        fontweight="bold",
        y=0.965,
    )
    ax.set_title(subtitle, color="#8B949E", fontsize=9.5, pad=8)

    # Thanh tiến trình phía dưới
    progress_ax = fig.add_axes([0.08, 0.03, 0.84, 0.018])
    progress_ax.set_facecolor("#21262D")
    progress_ax.barh(0, step_idx / total_steps, color="#58A6FF", height=1.0)
    progress_ax.set_xlim(0, 1)
    progress_ax.set_ylim(-0.5, 0.5)
    progress_ax.axis("off")

    plt.subplots_adjust(left=0.04, right=0.96, top=0.88, bottom=0.07)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def build_pipeline_gif(image_path: Path, output_path: Path) -> None:
    img = load_image(image_path)
    res = run_pipeline(img)
    t = res["timings_ms"]

    ccl_rgb = colorize_labels(res["labels"])

    stages = [
        (img, "Original Input", f"Source: {image_path.name} ({img.shape[1]}x{img.shape[0]})", None, None),
        (res["gray"], "Grayscale (ITU-R BT.601)", f"0.299R + 0.587G + 0.114B  |  {t['grayscale']:.2f} ms", None, "gray"),
        (
            res["binary"],
            "Otsu Thresholding",
            f"Auto Threshold T = {res['threshold_used']} (Inverted={res['inverted']})  |  {t['threshold']:.2f} ms",
            None,
            "gray",
        ),
        (res["cleaned"], "Binary Morphology", f"Opening + Closing (Ellipse 3x3)  |  {t['morphology']:.2f} ms", None, "gray"),
        (ccl_rgb, "Two-Pass Union-Find CCL", f"8-Connectivity  |  {t['ccl']:.2f} ms", None, None),
        (
            img,
            "Shape Analysis & Counting",
            f"Detected: {res['count']} objects  |  Total: {t['total']:.2f} ms",
            res["objects"],
            None,
        ),
    ]

    frames = [
        render_frame(frame_img, i + 1, len(stages), title, subtitle, objects=objs, cmap=cmap)
        for i, (frame_img, title, subtitle, objs, cmap) in enumerate(stages)
    ]

    # Dừng 1.2 giây ở 5 bước đầu và 2.8 giây ở bước kết quả cuối
    durations = [1200] * (len(frames) - 1) + [2800]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    size_kb = output_path.stat().st_size / 1024
    print(f"Saved animated GIF to {output_path} ({size_kb:.1f} KB, {len(frames)} frames)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a 6-step pipeline demo GIF.")
    parser.add_argument(
        "--image",
        type=Path,
        default=ROOT / "data/synthetic/synth_easy_04.png",
        help="Input image path (e.g., data/synthetic/synth_easy_04.png or data/standard/coins.png)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs/figures/pipeline_demo.gif",
        help="Output GIF path",
    )
    args = parser.parse_args()
    build_pipeline_gif(args.image, args.output)


if __name__ == "__main__":
    main()
