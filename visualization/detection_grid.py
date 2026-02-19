"""Create side-by-side comparison grids of detection results across models.

Assembles a grid image showing selected images across multiple models with
optional row labels, useful for qualitative comparison in papers and
presentations.

Example:
    python -m visualization.detection_grid \
        --root-dir data/Enhanced_RUOD_yolo \
        --models GT Original ACDC TEBCF \
        --images 000106.jpg 003145.jpg 013948.jpg \
        --subfolder selected \
        --label-dir data/Enhanced_RUOD_yolo/Labels \
        --columns 3 \
        --output comparison_grid.png
"""

from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def combine_images(
    image_paths: list[str], columns: int, spacing: int = 20
) -> Image.Image:
    """Tile a list of image paths into a grid."""
    imgs = [Image.open(p) for p in image_paths]
    if not imgs:
        return Image.new("RGBA", (1, 1))

    w_max = max(im.width for im in imgs)
    h_max = max(im.height for im in imgs)
    rows = (len(imgs) + columns - 1) // columns

    canvas_w = w_max * columns + spacing * (columns - 1)
    canvas_h = h_max * rows + spacing * (rows - 1)
    canvas = Image.new("RGBA", (canvas_w, canvas_h), (255, 255, 255, 255))

    for i, img in enumerate(imgs):
        col, row = i % columns, i // columns
        x = col * (w_max + spacing) + (w_max - img.width) // 2
        y = row * (h_max + spacing) + (h_max - img.height) // 2
        canvas.paste(img, (x, y))

    return canvas


def run(args: argparse.Namespace) -> None:
    image_paths = []
    for model in args.models:
        if args.label_dir:
            label_path = os.path.join(args.label_dir, f"{model}.jpg")
            if os.path.exists(label_path):
                image_paths.append(label_path)

        for img_name in args.images:
            subfolder = args.subfolder or ""
            path = os.path.join(args.root_dir, model, subfolder, img_name)
            if os.path.exists(path):
                image_paths.append(path)
            else:
                print(f"Warning: {path} not found, skipping")

    if not image_paths:
        print("No images found.")
        return

    n_per_row = len(args.images)
    if args.label_dir:
        n_per_row += 1
    grid = combine_images(image_paths, columns=n_per_row, spacing=args.spacing)

    arr = np.asarray(grid)
    plt.imsave(args.output, arr, cmap=None)
    print(f"Saved grid to {args.output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create detection comparison grid")
    parser.add_argument("--root-dir", required=True, help="Root directory with model subfolders")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--images", nargs="+", required=True, help="Image filenames to compare")
    parser.add_argument("--subfolder", default=None, help="Subfolder within each model dir")
    parser.add_argument("--label-dir", default=None, help="Directory with model label images")
    parser.add_argument("--spacing", type=int, default=20)
    parser.add_argument("--output", required=True, help="Output image path")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
