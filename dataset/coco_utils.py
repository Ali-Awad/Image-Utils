"""COCO dataset utilities: split annotations and extract images.

Provides two main operations:
  1. Split a COCO JSON annotation file into train/test sets with optional
     stratified multi-class balancing.
  2. Extract images referenced in a COCO JSON to a target directory.

Example — split annotations:
    python -m dataset.coco_utils split \
        --annotations instances.json \
        --train train.json \
        --test test.json \
        --ratio 0.85 \
        --multi-class

Example — extract images:
    python -m dataset.coco_utils extract \
        --annotations val.json \
        --source-dir all_images/ \
        --dest-dir val_images/
"""

from __future__ import annotations

import argparse
import json
import os
import shutil

import funcy
import numpy as np
from sklearn.model_selection import train_test_split
from skmultilearn.model_selection import iterative_train_test_split


def save_coco(filepath: str, images: list, annotations: list, categories: list) -> None:
    with open(filepath, "wt", encoding="UTF-8") as f:
        json.dump(
            {"images": images, "annotations": annotations, "categories": categories},
            f, indent=2, sort_keys=True,
        )


def filter_annotations(annotations: list, images: list) -> list:
    image_ids = funcy.lmap(lambda i: int(i["id"]), images)
    return funcy.lfilter(lambda a: int(a["image_id"]) in image_ids, annotations)


def filter_images(images: list, annotations: list) -> list:
    annotation_ids = funcy.lmap(lambda i: int(i["image_id"]), annotations)
    return funcy.lfilter(lambda a: int(a["id"]) in annotation_ids, images)


def split_coco(
    annotations_path: str,
    train_path: str,
    test_path: str,
    split_ratio: float,
    having_annotations: bool = False,
    multi_class: bool = False,
) -> None:
    """Split COCO annotations into train and test sets."""
    with open(annotations_path, "rt", encoding="UTF-8") as f:
        coco = json.load(f)

    images = coco["images"]
    annotations = coco["annotations"]
    categories = coco["categories"]

    if having_annotations:
        annotated_ids = funcy.lmap(lambda a: int(a["image_id"]), annotations)
        images = funcy.lremove(lambda i: i["id"] not in annotated_ids, images)

    if multi_class:
        cat_ids = funcy.lmap(lambda a: int(a["category_id"]), annotations)
        # Remove singleton classes that can't be split
        cat_ids = funcy.lremove(lambda i: cat_ids.count(i) <= 1, cat_ids)
        annotations = funcy.lremove(lambda i: i["category_id"] not in cat_ids, annotations)

        X_train, _, X_test, _ = iterative_train_test_split(
            np.array([annotations]).T,
            np.array([cat_ids]).T,
            test_size=1 - split_ratio,
        )
        save_coco(train_path, filter_images(images, X_train.reshape(-1)), X_train.reshape(-1).tolist(), categories)
        save_coco(test_path, filter_images(images, X_test.reshape(-1)), X_test.reshape(-1).tolist(), categories)
        print(f"Saved {len(X_train)} train, {len(X_test)} test annotations")
    else:
        X_train, X_test = train_test_split(images, train_size=split_ratio)
        save_coco(train_path, X_train, filter_annotations(annotations, X_train), categories)
        save_coco(test_path, X_test, filter_annotations(annotations, X_test), categories)
        print(f"Saved {len(X_train)} train, {len(X_test)} test images")


def extract_images(annotations_path: str, source_dir: str, dest_dir: str) -> None:
    """Extract images listed in a COCO JSON to a destination directory."""
    with open(annotations_path) as f:
        coco = json.load(f)

    os.makedirs(dest_dir, exist_ok=True)
    for img in coco["images"]:
        name = img["file_name"]
        src = os.path.join(source_dir, name)
        dst = os.path.join(dest_dir, name)
        if os.path.exists(src):
            shutil.copy2(src, dst)
    print(f"Extracted {len(coco['images'])} images to {dest_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="COCO dataset utilities")
    sub = parser.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("split", help="Split COCO annotations into train/test")
    sp.add_argument("--annotations", required=True, help="Path to COCO JSON")
    sp.add_argument("--train", required=True, help="Output train JSON path")
    sp.add_argument("--test", required=True, help="Output test JSON path")
    sp.add_argument("--ratio", type=float, required=True, help="Train split ratio (0-1)")
    sp.add_argument("--having-annotations", action="store_true")
    sp.add_argument("--multi-class", action="store_true", help="Stratified multi-class split")

    ep = sub.add_parser("extract", help="Extract images from COCO JSON")
    ep.add_argument("--annotations", required=True)
    ep.add_argument("--source-dir", required=True)
    ep.add_argument("--dest-dir", required=True)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.command == "split":
        split_coco(args.annotations, args.train, args.test, args.ratio,
                    args.having_annotations, args.multi_class)
    elif args.command == "extract":
        extract_images(args.annotations, args.source_dir, args.dest_dir)
