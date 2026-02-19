"""Batch rename images by removing a suffix or pattern from filenames.

Supports renaming images in a single flat directory or across standard
train/val/test split directories.

Example — single directory:
    python -m dataset.rename_images \
        --directory data/images \
        --suffix "-rank1plus" \
        --ext jpg

Example — split directories:
    python -m dataset.rename_images \
        --directory data/ \
        --splits train val test \
        --suffix "_jpg" \
        --ext jpg
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def rename_in_directory(directory: str, suffix: str, ext: str = "jpg") -> int:
    """Remove a suffix from all image filenames in a directory."""
    images = list(Path(directory).glob(f"*.{ext}"))
    count = 0
    for img_path in images:
        name = img_path.stem
        if suffix in name:
            new_name = name.split(suffix)[0] + f".{ext}"
            new_path = img_path.parent / new_name
            os.rename(str(img_path), str(new_path))
            count += 1
    return count


def run(args: argparse.Namespace) -> None:
    if args.splits:
        total = 0
        for split in args.splits:
            split_dir = os.path.join(args.directory, split)
            if os.path.isdir(split_dir):
                n = rename_in_directory(split_dir, args.suffix, args.ext)
                print(f"  {split}: renamed {n} files")
                total += n
        print(f"Total: {total} files renamed")
    else:
        n = rename_in_directory(args.directory, args.suffix, args.ext)
        print(f"Renamed {n} files in {args.directory}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch rename images by removing a suffix")
    parser.add_argument("--directory", required=True, help="Root directory")
    parser.add_argument("--suffix", required=True, help="Suffix to remove from filenames")
    parser.add_argument("--ext", default="jpg", help="Image extension")
    parser.add_argument("--splits", nargs="+", default=None,
                        help="Process split subdirectories (e.g. train val test)")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
