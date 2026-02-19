"""Create quality-grouped comparison grids for image enhancement results.

Assembles grids where images are grouped by quality level (e.g., low/mid/high
Q-index) with model names as row labels — designed for multi-model visual
comparisons in academic publications.

Example:
    python -m visualization.enhancement_grid \
        --root-dir data/Enhanced_RUOD \
        --models Original ACDC TEBCF BayesRet \
        --quality-groups lowQ midQ highQ \
        --label-dir data/Enhanced_RUOD/Labels \
        --output enhancement_comparison.png
"""

from __future__ import annotations

import argparse
import glob
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def combine_images(
    image_paths: list[str], columns: int, spacing: int = 20
) -> Image.Image:
    """Tile image paths into a grid, centering each cell."""
    loaded = []
    for p in image_paths:
        img = cv2.imread(p)
        if img is not None:
            loaded.append((Image.open(p), img.shape[1], img.shape[0]))
    if not loaded:
        return Image.new("RGBA", (1, 1))

    w_max = max(w for _, w, _ in loaded)
    h_max = max(h for _, _, h in loaded)
    rows = (len(loaded) + columns - 1) // columns

    canvas_w = w_max * columns + spacing * (columns - 1)
    canvas_h = h_max * rows + spacing * (rows - 1)
    canvas = Image.new("RGBA", (canvas_w, canvas_h), (255, 255, 255, 255))

    for i, (img, w, h) in enumerate(loaded):
        col, row = i % columns, i // columns
        x = col * (w_max + spacing) + (w_max - w) // 2
        y = row * (h_max + spacing) + (h_max - h) // 2
        canvas.paste(img, (x, y))

    return canvas


def run(args: argparse.Namespace) -> None:
    quality_grids = []
    for quality in args.quality_groups:
        image_paths = []

        for img_name in args.images:
            for model in args.models:
                if model == "Original":
                    matches = glob.glob(
                        f"{args.root_dir}/{model}/{quality}/{img_name}", recursive=True
                    )
                else:
                    matches = glob.glob(
                        f"{args.root_dir}/{model}/**/{img_name}", recursive=True
                    )
                if matches:
                    image_paths.append(matches[0])

        if not image_paths:
            print(f"No images found for quality group '{quality}'")
            continue

        grid = combine_images(image_paths, columns=len(args.models), spacing=args.spacing)

        if args.label_dir:
            label_paths = []
            for model in args.models:
                lp = os.path.join(args.label_dir, f"{model}.jpg")
                if os.path.exists(lp):
                    label_paths.append(lp)
            if label_paths:
                labels = combine_images(label_paths, columns=len(args.models), spacing=args.spacing)
                grid_arr = np.asarray(grid.convert("RGBA"))
                label_arr = np.asarray(labels.convert("RGBA"))
                min_w = min(grid_arr.shape[1], label_arr.shape[1])
                grid_arr = grid_arr[:, :min_w]
                label_arr = label_arr[:, :min_w]
                combined = np.concatenate([grid_arr, label_arr], axis=0)
                grid = Image.fromarray(combined)

        quality_label_path = os.path.join(args.label_dir or args.root_dir, f"{quality}.jpg")
        if os.path.exists(quality_label_path):
            ql = Image.open(quality_label_path).convert("RGBA")
            grid_arr = np.asarray(grid)
            ql_arr = np.asarray(ql)
            min_w = min(grid_arr.shape[1], ql_arr.shape[1])
            combined = np.concatenate([ql_arr[:, :min_w], grid_arr[:, :min_w]], axis=0)
            grid = Image.fromarray(combined)

        quality_grids.append(np.asarray(grid))

    if quality_grids:
        max_h = max(g.shape[0] for g in quality_grids)
        padded = []
        for g in quality_grids:
            if g.shape[0] < max_h:
                pad = np.full((max_h - g.shape[0], g.shape[1], g.shape[2]), 255, dtype=np.uint8)
                g = np.concatenate([g, pad], axis=0)
            padded.append(g)
        final = np.concatenate(padded, axis=1)
        plt.imsave(args.output, final, cmap=None)
        print(f"Saved to {args.output}")
    else:
        print("No grids generated.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quality-grouped enhancement comparison grid")
    parser.add_argument("--root-dir", required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--images", nargs="+", required=True, help="Image filenames to include")
    parser.add_argument("--quality-groups", nargs="+", default=["lowQ", "midQ", "highQ"])
    parser.add_argument("--label-dir", default=None)
    parser.add_argument("--spacing", type=int, default=20)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
