"""File discovery, copying, and moving utilities for dataset management.

Provides CLI commands for common file operations during dataset preparation:
  - **find-copy**: Find images by name in a directory tree and copy them
  - **csv-copy**: Copy/move images listed in a CSV column
  - **random-sample**: Randomly sample images from subdirectories

Example — find and copy:
    python -m utils.file_operations find-copy \
        --source data/originals \
        --search data/all_images \
        --destination data/selected \
        --source-ext png --dest-ext jpg

Example — copy from CSV:
    python -m utils.file_operations csv-copy \
        --csv filtered.csv \
        --column Name \
        --source data/results \
        --destination data/selected \
        --move

Example — random sample:
    python -m utils.file_operations random-sample \
        --source data/LSUI \
        --destination data/LSUI/test \
        --count 100 --ext "*.*g"
"""

from __future__ import annotations

import argparse
import glob
import os
import random
import shutil

from tqdm import tqdm

try:
    import pandas as pd
except ImportError:
    pd = None


def find_and_copy(
    source: str, search: str, destination: str,
    source_ext: str = "jpg", dest_ext: str = "jpg",
) -> int:
    """Find images by name in a search tree and copy matches."""
    os.makedirs(destination, exist_ok=True)
    dirs = glob.glob(os.path.join(source, f"*.{source_ext}"))
    filenames = [os.path.splitext(os.path.basename(n))[0] + f".{dest_ext}" for n in dirs]

    copied = 0
    for name in tqdm(filenames, desc="Searching"):
        for root, _, files in os.walk(search):
            if name in files:
                shutil.copy2(os.path.join(root, name), os.path.join(destination, name))
                copied += 1
                break
    return copied


def csv_copy(
    csv_path: str, column: str, source: str, destination: str,
    move: bool = False, limit: int | None = None,
) -> int:
    """Copy or move files listed in a CSV column."""
    if pd is None:
        raise ImportError("pandas is required for csv-copy")

    os.makedirs(destination, exist_ok=True)
    df = pd.read_csv(csv_path, dtype=str)
    names = df[column].dropna().tolist()

    if limit:
        random.shuffle(names)
        names = names[:limit]

    count = 0
    op = shutil.move if move else shutil.copy2
    for name in tqdm(names, desc="Processing"):
        src = os.path.join(source, name)
        if os.path.exists(src):
            op(src, os.path.join(destination, os.path.basename(name)))
            count += 1
    return count


def random_sample(
    source: str, destination: str, count: int, ext: str = "*.*g",
    move: bool = False,
) -> int:
    """Randomly sample images from each subfolder."""
    os.makedirs(destination, exist_ok=True)
    subdirs = [
        d for d in glob.glob(os.path.join(source, "*/"))
        if os.path.isdir(d) and d.rstrip("/\\") != destination.rstrip("/\\")
    ]

    total = 0
    op = shutil.move if move else shutil.copy2
    for subdir in subdirs:
        base = os.path.basename(os.path.normpath(subdir))
        files = glob.glob(os.path.join(subdir, ext))
        sample = random.sample(files, min(count, len(files)))

        dest_sub = os.path.join(destination, base)
        os.makedirs(dest_sub, exist_ok=True)
        for f in sample:
            op(f, os.path.join(dest_sub, os.path.basename(f)))
        total += len(sample)

    return total


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="File operations for dataset management")
    sub = parser.add_subparsers(dest="command", required=True)

    fc = sub.add_parser("find-copy", help="Find and copy images by name")
    fc.add_argument("--source", required=True, help="Source directory with reference filenames")
    fc.add_argument("--search", required=True, help="Directory tree to search")
    fc.add_argument("--destination", required=True)
    fc.add_argument("--source-ext", default="jpg")
    fc.add_argument("--dest-ext", default="jpg")

    cc = sub.add_parser("csv-copy", help="Copy/move files listed in CSV")
    cc.add_argument("--csv", required=True)
    cc.add_argument("--column", required=True, help="CSV column with filenames")
    cc.add_argument("--source", required=True)
    cc.add_argument("--destination", required=True)
    cc.add_argument("--move", action="store_true")
    cc.add_argument("--limit", type=int, default=None)

    rs = sub.add_parser("random-sample", help="Randomly sample from subdirectories")
    rs.add_argument("--source", required=True)
    rs.add_argument("--destination", required=True)
    rs.add_argument("--count", type=int, required=True, help="Images per subfolder")
    rs.add_argument("--ext", default="*.*g")
    rs.add_argument("--move", action="store_true")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.command == "find-copy":
        n = find_and_copy(args.source, args.search, args.destination,
                          args.source_ext, args.dest_ext)
        print(f"Copied {n} files")
    elif args.command == "csv-copy":
        n = csv_copy(args.csv, args.column, args.source, args.destination,
                     args.move, args.limit)
        print(f"{'Moved' if args.move else 'Copied'} {n} files")
    elif args.command == "random-sample":
        n = random_sample(args.source, args.destination, args.count, args.ext, args.move)
        print(f"Sampled {n} files total")
