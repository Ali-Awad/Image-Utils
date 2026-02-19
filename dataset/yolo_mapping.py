"""Reorganize datasets into YOLO directory structure.

Handles two common reorganization tasks:
  1. **map-splits**: Map a flat image directory into YOLO train/val/test
     folder structure based on an existing annotated dataset's splits.
  2. **map-models**: For multi-model experiment setups, copy YOLO labels
     from a source dataset and reorganize model-specific images into the
     standard train/val/test/images + labels layout.

Example — map splits:
    python -m dataset.yolo_mapping map-splits \
        --source data/flat_images \
        --destination data/yolo_structured \
        --splits train val test

Example — map models:
    python -m dataset.yolo_mapping map-models \
        --source data/RUOD_yolo_split \
        --destination data/Enhanced_RUOD \
        --ext jpg
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path


def map_splits(source: str, destination: str, splits: list[str], ext: str = "*.jpg") -> None:
    """Move images from a flat directory into train/val/test subfolders."""
    for split_name in splits:
        split_path = os.path.join(source, split_name)
        if not os.path.isdir(split_path):
            print(f"Skipping {split_path} (not found)")
            continue

        image_names = [p.name for p in Path(split_path).glob(ext)]
        dest_split = os.path.join(destination, split_name)
        os.makedirs(dest_split, exist_ok=True)

        for name in image_names:
            src = os.path.join(destination, name)
            dst = os.path.join(dest_split, name)
            if os.path.exists(src):
                os.rename(src, dst)

        print(f"  {split_name}: {len(image_names)} images")


def map_models(source: str, destination: str, ext: str = "*.jpg") -> None:
    """Reorganize a multi-model enhanced dataset with shared YOLO labels."""
    models = [d for d in os.listdir(destination) if os.path.isdir(os.path.join(destination, d))]
    split_names = ["train", "val", "test"]

    for model in models:
        model_path = os.path.join(destination, model)
        for split_name in split_names:
            split_src = os.path.join(source, split_name)
            if not os.path.isdir(os.path.join(split_src, "images")):
                continue

            image_names = [p.name for p in Path(os.path.join(split_src, "images")).glob(ext)]
            images_dst = os.path.join(model_path, split_name, "images")
            labels_dst = os.path.join(model_path, split_name, "labels")

            os.makedirs(images_dst, exist_ok=True)
            if os.path.isdir(os.path.join(split_src, "labels")):
                shutil.copytree(
                    os.path.join(split_src, "labels"), labels_dst, dirs_exist_ok=True
                )

            for name in image_names:
                src = os.path.join(model_path, name)
                if os.path.exists(src):
                    os.rename(src, os.path.join(images_dst, name))

        print(f"  {model}: organized")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reorganize datasets into YOLO structure")
    sub = parser.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("map-splits", help="Map flat dir into train/val/test splits")
    sp.add_argument("--source", required=True, help="Directory with split folders")
    sp.add_argument("--destination", required=True, help="Target directory with images")
    sp.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    sp.add_argument("--ext", default="*.jpg")

    mp = sub.add_parser("map-models", help="Map multi-model dataset with shared labels")
    mp.add_argument("--source", required=True, help="Annotated YOLO dataset root")
    mp.add_argument("--destination", required=True, help="Enhanced dataset root with model folders")
    mp.add_argument("--ext", default="*.jpg")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.command == "map-splits":
        map_splits(args.source, args.destination, args.splits, args.ext)
    elif args.command == "map-models":
        map_models(args.source, args.destination, args.ext)
