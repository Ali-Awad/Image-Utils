"""Collect image resolution statistics from a directory.

Scans all images in a directory, records their dimensions, and produces a
CSV with resolution distribution counts.

Example:
    python -m utils.image_stats \
        --image-dir data/images \
        --ext "*g" \
        --output resolution_stats.csv
"""

from __future__ import annotations

import argparse
import glob
import os

import pandas as pd
from PIL import Image
from tqdm import tqdm


def collect_stats(image_dir: str, ext: str = "*g") -> pd.DataFrame:
    """Collect (width, height) for all images and return distribution."""
    pattern = os.path.join(image_dir, f"*.{ext}")
    files = glob.glob(pattern)
    sizes = []

    for filepath in tqdm(files, desc="Scanning"):
        try:
            with Image.open(filepath) as img:
                sizes.append(img.size)
        except Exception:
            continue

    df = pd.DataFrame(sizes, columns=["width", "height"])
    counts = df.value_counts().reset_index()
    counts.columns = ["width", "height", "count"]
    counts["%"] = (counts["count"] / len(sizes) * 100).round(2)
    return counts


def run(args: argparse.Namespace) -> None:
    stats = collect_stats(args.image_dir, args.ext)
    print(f"\nFound {stats['count'].sum()} images with {len(stats)} unique resolutions:\n")
    print(stats.to_string(index=False))

    if args.output:
        stats.to_csv(args.output, index=False)
        print(f"\nSaved to {args.output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Image resolution statistics")
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--ext", default="*g", help="Glob pattern for extension (e.g. *g matches jpg/png)")
    parser.add_argument("--output", default=None, help="Save stats CSV")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
