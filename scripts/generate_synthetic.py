"""Script to generate synthetic test images, standard benchmark image, and ground truth metadata."""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage import data as skimage_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.io_utils import save_image

IMAGE_SIZE = 512
SEED = 42
SHAPE_TYPES = ("circle", "square", "rectangle", "triangle")


def _draw_shape_mask(
    shape_type: str,
    cx: int,
    cy: int,
    rng: np.random.Generator,
    scale: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Render a single binary shape mask on a 512x512 canvas and return (mask, theoretical_area)."""
    mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)

    if shape_type == "circle":
        radius = max(8, int(round(rng.integers(18, 38) * scale)))
        cv2.circle(mask, (cx, cy), radius, 255, thickness=-1)
        theoretical_area = math.pi * (radius ** 2)

    elif shape_type == "square":
        side = max(14, int(round(rng.integers(32, 66) * scale)))
        half = side // 2
        pt1 = (cx - half, cy - half)
        pt2 = (cx - half + side - 1, cy - half + side - 1)
        cv2.rectangle(mask, pt1, pt2, 255, thickness=-1)
        theoretical_area = float(side * side)

    elif shape_type == "rectangle":
        short_side = max(12, int(round(rng.integers(22, 40) * scale)))
        ratio = float(rng.uniform(1.8, 2.6))
        long_side = max(short_side + 10, int(round(short_side * ratio)))
        if rng.random() < 0.5:
            w, h = long_side, short_side
        else:
            w, h = short_side, long_side
        pt1 = (cx - w // 2, cy - h // 2)
        pt2 = (cx - w // 2 + w - 1, cy - h // 2 + h - 1)
        cv2.rectangle(mask, pt1, pt2, 255, thickness=-1)
        theoretical_area = float(w * h)

    elif shape_type == "triangle":
        base = max(16, int(round(rng.integers(40, 76) * scale)))
        height = max(16, int(round(rng.integers(38, 72) * scale)))
        # Center of mass of a triangle is at 1/3 height from the base
        y_top = int(round(cy - (2.0 / 3.0) * height))
        y_base = int(round(cy + (1.0 / 3.0) * height))
        pts = np.array(
            [
                [cx, y_top],
                [cx - base // 2, y_base],
                [cx + base // 2, y_base],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [pts], 255)
        theoretical_area = 0.5 * base * height

    else:
        raise ValueError(f"Unknown shape type: {shape_type}")

    return mask, theoretical_area


def _place_non_overlapping_shapes(
    num_objects: int,
    rng: np.random.Generator,
    min_gap: int = 16,
    scale_range: tuple[float, float] = (1.0, 1.0),
) -> tuple[np.ndarray, list[dict[str, object]]]:
    """Place ``num_objects`` non-overlapping shapes with guaranteed separation."""
    canvas_mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    occupied_dilated = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    kernel = np.ones((2 * min_gap + 1, 2 * min_gap + 1), dtype=np.uint8)

    objects: list[dict[str, object]] = []
    border_margin = 55

    for obj_idx in range(1, num_objects + 1):
        shape_type = SHAPE_TYPES[(obj_idx - 1) % len(SHAPE_TYPES)]
        placed = False

        for _ in range(400):
            cx = int(rng.integers(border_margin, IMAGE_SIZE - border_margin))
            cy = int(rng.integers(border_margin, IMAGE_SIZE - border_margin))
            scale = float(rng.uniform(*scale_range))
            obj_mask, theoretical_area = _draw_shape_mask(shape_type, cx, cy, rng, scale=scale)

            # Ensure object stays inside border and does not touch dilated occupied region
            ys, xs = np.where(obj_mask > 0)
            if ys.size == 0:
                continue
            if (
                ys.min() < 12
                or ys.max() >= IMAGE_SIZE - 12
                or xs.min() < 12
                or xs.max() >= IMAGE_SIZE - 12
            ):
                continue

            if np.any((obj_mask > 0) & (occupied_dilated > 0)):
                continue

            canvas_mask[obj_mask > 0] = 255
            obj_dilated = cv2.dilate(obj_mask, kernel)
            occupied_dilated = np.maximum(occupied_dilated, obj_dilated)

            actual_area = int(np.sum(obj_mask > 0))
            mean_y = float(np.mean(ys))
            mean_x = float(np.mean(xs))

            objects.append(
                {
                    "object_id": obj_idx,
                    "shape_type": shape_type,
                    "approx_area": actual_area,
                    "theoretical_area": round(theoretical_area, 2),
                    "center_x": round(mean_x, 2),
                    "center_y": round(mean_y, 2),
                }
            )
            placed = True
            break

        if not placed:
            raise RuntimeError(f"Failed to place object {obj_idx}/{num_objects} without overlap.")

    return canvas_mask, objects


def _render_intensity_image(
    mask: np.ndarray,
    bg_level: int = 20,
    fg_level: int = 230,
) -> np.ndarray:
    """Convert binary foreground mask (0/255) into a grayscale uint8 image."""
    img = np.full(mask.shape, bg_level, dtype=np.uint8)
    img[mask > 0] = fg_level
    return img


def _add_gaussian_noise(
    img: np.ndarray, rng: np.random.Generator, sigma: float
) -> np.ndarray:
    """Add zero-mean Gaussian noise and clip to uint8."""
    noisy = img.astype(np.float64) + rng.normal(0.0, sigma, size=img.shape)
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


def _add_salt_and_pepper_noise(
    img: np.ndarray, rng: np.random.Generator, amount: float
) -> np.ndarray:
    """Add salt (255) and pepper (0) impulse noise."""
    noisy = img.copy()
    probs = rng.random(img.shape)
    noisy[probs < (amount / 2.0)] = 0
    noisy[probs > (1.0 - amount / 2.0)] = 255
    return noisy


def _add_distracting_specks(
    img: np.ndarray,
    fg_mask: np.ndarray,
    rng: np.random.Generator,
    num_specks: int = 25,
) -> np.ndarray:
    """Add small bright 1-3 px distracting specks away from main objects."""
    out = img.copy()
    dilated_fg = cv2.dilate(fg_mask, np.ones((11, 11), dtype=np.uint8))
    placed = 0
    attempts = 0
    while placed < num_specks and attempts < 500:
        attempts += 1
        x = int(rng.integers(8, IMAGE_SIZE - 8))
        y = int(rng.integers(8, IMAGE_SIZE - 8))
        if dilated_fg[y, x] > 0:
            continue
        r = int(rng.integers(1, 3))  # radius 1 or 2 -> tiny speck
        cv2.circle(out, (x, y), r, 235, thickness=-1)
        placed += 1
    return out


def _create_touching_pairs_image(
    rng: np.random.Generator,
    num_pairs: int = 2,
    num_isolated: int = 6,
) -> tuple[np.ndarray, int]:
    """Create an image with slightly touching circle pairs plus isolated shapes."""
    canvas_mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    occupied = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    gap_kernel = np.ones((33, 33), dtype=np.uint8)
    total_objects = 0

    # Place touching pairs (2 circles barely touching / overlapping by ~2 px)
    for pair_idx in range(1, num_pairs + 1):
        placed = False
        for _attempt in range(300):
            r1 = int(rng.integers(22, 34))
            r2 = int(rng.integers(22, 34))
            angle = float(rng.uniform(0.0, 2.0 * math.pi))
            dist = r1 + r2 - 2  # slight 2 px overlap so they touch
            cx1 = int(rng.integers(90, IMAGE_SIZE - 90))
            cy1 = int(rng.integers(90, IMAGE_SIZE - 90))
            cx2 = int(round(cx1 + dist * math.cos(angle)))
            cy2 = int(round(cy1 + dist * math.sin(angle)))

            if not (45 <= cx2 <= IMAGE_SIZE - 45 and 45 <= cy2 <= IMAGE_SIZE - 45):
                continue

            pair_mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
            cv2.circle(pair_mask, (cx1, cy1), r1, 255, thickness=-1)
            cv2.circle(pair_mask, (cx2, cy2), r2, 255, thickness=-1)

            if np.any((pair_mask > 0) & (occupied > 0)):
                continue

            canvas_mask[pair_mask > 0] = 255
            occupied = np.maximum(occupied, cv2.dilate(pair_mask, gap_kernel))
            total_objects += 2
            placed = True
            break

        if not placed:
            raise RuntimeError(
                f"Failed to place touching pair {pair_idx}/{num_pairs} without overlap."
            )

    # Place isolated shapes in remaining space
    for idx in range(num_isolated):
        shape_type = SHAPE_TYPES[idx % len(SHAPE_TYPES)]
        placed = False
        for _attempt in range(300):
            cx = int(rng.integers(55, IMAGE_SIZE - 55))
            cy = int(rng.integers(55, IMAGE_SIZE - 55))
            obj_mask, _ = _draw_shape_mask(shape_type, cx, cy, rng, scale=1.0)
            ys, xs = np.where(obj_mask > 0)
            if ys.size == 0 or ys.min() < 12 or ys.max() >= IMAGE_SIZE - 12 or xs.min() < 12 or xs.max() >= IMAGE_SIZE - 12:
                continue
            if np.any((obj_mask > 0) & (occupied > 0)):
                continue
            canvas_mask[obj_mask > 0] = 255
            occupied = np.maximum(occupied, cv2.dilate(obj_mask, gap_kernel))
            total_objects += 1
            placed = True
            break

        if not placed:
            raise RuntimeError(
                f"Failed to place isolated object {idx + 1}/{num_isolated} without overlap."
            )

    return canvas_mask, total_objects


def main() -> None:
    """Generate all synthetic images, standard coins image, and CSV metadata."""
    rng = np.random.default_rng(SEED)

    synth_dir = PROJECT_ROOT / "data" / "synthetic"
    standard_dir = PROJECT_ROOT / "data" / "standard"
    synth_dir.mkdir(parents=True, exist_ok=True)
    standard_dir.mkdir(parents=True, exist_ok=True)

    ground_truth_rows: list[dict[str, object]] = []
    metadata_rows: list[dict[str, object]] = []

    # 1. Easy synthetic images (4 clean separated images)
    easy_counts = [6, 8, 10, 12]
    for idx, count in enumerate(easy_counts, start=1):
        mask, objects = _place_non_overlapping_shapes(count, rng, min_gap=18)
        img = _render_intensity_image(mask, bg_level=20, fg_level=230)
        rel_path = f"data/synthetic/synth_easy_{idx:02d}.png"
        save_image(img, PROJECT_ROOT / rel_path)

        ground_truth_rows.append(
            {
                "filename": rel_path,
                "group": "synthetic",
                "difficulty": "easy",
                "true_count": count,
                "notes": f"Clean separated shapes (count={count})",
            }
        )
        for obj in objects:
            metadata_rows.append({"filename": rel_path, **obj})

    # 2. Medium synthetic images (3 noisy images)
    medium_specs = [
        (8, "gaussian", "Gaussian noise sigma=18"),
        (9, "salt_pepper", "Salt & Pepper noise amount=0.02"),
        (10, "both", "Gaussian sigma=12 + Salt & Pepper amount=0.015"),
    ]
    for idx, (count, noise_mode, note) in enumerate(medium_specs, start=1):
        mask, _ = _place_non_overlapping_shapes(count, rng, min_gap=18)
        img = _render_intensity_image(mask, bg_level=22, fg_level=225)
        if noise_mode == "gaussian":
            img = _add_gaussian_noise(img, rng, sigma=18.0)
        elif noise_mode == "salt_pepper":
            img = _add_salt_and_pepper_noise(img, rng, amount=0.02)
        elif noise_mode == "both":
            img = _add_gaussian_noise(img, rng, sigma=12.0)
            img = _add_salt_and_pepper_noise(img, rng, amount=0.015)

        rel_path = f"data/synthetic/synth_medium_{idx:02d}.png"
        save_image(img, PROJECT_ROOT / rel_path)

        ground_truth_rows.append(
            {
                "filename": rel_path,
                "group": "synthetic",
                "difficulty": "medium",
                "true_count": count,
                "notes": note,
            }
        )

    # 3. Hard synthetic images (3 challenging images)
    # Hard 01: varying sizes + small distracting specks
    mask_h1, _ = _place_non_overlapping_shapes(10, rng, min_gap=16, scale_range=(0.55, 1.35))
    img_h1 = _render_intensity_image(mask_h1, bg_level=20, fg_level=230)
    img_h1 = _add_distracting_specks(img_h1, mask_h1, rng, num_specks=25)
    rel_h1 = "data/synthetic/synth_hard_01.png"
    save_image(img_h1, PROJECT_ROOT / rel_h1)
    ground_truth_rows.append(
        {
            "filename": rel_h1,
            "group": "synthetic",
            "difficulty": "hard",
            "true_count": 10,
            "notes": "Varying object sizes + 25 small distracting specks",
        }
    )

    # Hard 02: slightly touching objects (2 pairs touching + 6 isolated = 10 objects)
    mask_h2, count_h2 = _create_touching_pairs_image(rng, num_pairs=2, num_isolated=6)
    img_h2 = _render_intensity_image(mask_h2, bg_level=20, fg_level=230)
    rel_h2 = "data/synthetic/synth_hard_02.png"
    save_image(img_h2, PROJECT_ROOT / rel_h2)
    ground_truth_rows.append(
        {
            "filename": rel_h2,
            "group": "synthetic",
            "difficulty": "hard",
            "true_count": count_h2,
            "notes": "2 slightly touching circle pairs + 6 isolated shapes",
        }
    )

    # Hard 03: varying sizes + distracting specks + Gaussian noise
    mask_h3, _ = _place_non_overlapping_shapes(11, rng, min_gap=15, scale_range=(0.55, 1.3))
    img_h3 = _render_intensity_image(mask_h3, bg_level=24, fg_level=222)
    img_h3 = _add_distracting_specks(img_h3, mask_h3, rng, num_specks=20)
    img_h3 = _add_gaussian_noise(img_h3, rng, sigma=15.0)
    rel_h3 = "data/synthetic/synth_hard_03.png"
    save_image(img_h3, PROJECT_ROOT / rel_h3)
    ground_truth_rows.append(
        {
            "filename": rel_h3,
            "group": "synthetic",
            "difficulty": "hard",
            "true_count": 11,
            "notes": "Varying sizes + 20 specks + Gaussian noise sigma=15",
        }
    )

    # 4. Standard benchmark image: skimage.data.coins()
    coins = skimage_data.coins().astype(np.uint8)
    coins_rel = "data/standard/coins.png"
    save_image(coins, PROJECT_ROOT / coins_rel)
    ground_truth_rows.append(
        {
            "filename": coins_rel,
            "group": "standard",
            "difficulty": "medium",
            "true_count": 24,
            "notes": "skimage.data.coins() standard benchmark image",
        }
    )

    # 5. Write data/ground_truth.csv
    gt_path = PROJECT_ROOT / "data" / "ground_truth.csv"
    with gt_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["filename", "group", "difficulty", "true_count", "notes"]
        )
        writer.writeheader()
        writer.writerows(ground_truth_rows)

    # 6. Write data/synthetic_metadata.csv for clean synthetic images
    meta_path = PROJECT_ROOT / "data" / "synthetic_metadata.csv"
    with meta_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "filename",
                "object_id",
                "shape_type",
                "approx_area",
                "theoretical_area",
                "center_x",
                "center_y",
            ],
        )
        writer.writeheader()
        writer.writerows(metadata_rows)

    print(
        f"Generated {len(ground_truth_rows)} images "
        f"({len(metadata_rows)} clean synthetic objects logged)."
    )


if __name__ == "__main__":
    main()
