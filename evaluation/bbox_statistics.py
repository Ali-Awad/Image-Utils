"""Analyze bounding box count distribution and filter images by density.

Loads ground-truth annotations from a pickle file, counts bounding boxes per
image, generates a histogram, and optionally filters to images below a
specified threshold.

Example:
    python -m evaluation.bbox_statistics \
        --gt-pkl pickles/ALL_gt_train_val.pickle \
        --model Original \
        --max-bboxes 20 \
        --sample 5500 \
        --output filtered_images.csv \
        --plot bbox_histogram.png
"""

from __future__ import annotations

import argparse
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def run(args: argparse.Namespace) -> pd.DataFrame:
    with open(args.gt_pkl, "rb") as f:
        all_gt = pickle.load(f)

    gt_data = all_gt[args.model]
    records = []
    for key, detections in gt_data.items():
        name = os.path.splitext(os.path.basename(key))[0] + os.path.splitext(key)[1]
        records.append({"Name": name, "BBoxes": len(detections.xyxy)})

    df = pd.DataFrame(records).set_index("Name")

    if args.max_bboxes:
        df = df[df["BBoxes"] <= args.max_bboxes]

    if args.plot:
        sns.set_style("darkgrid")
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.histplot(df["BBoxes"], bins=args.max_bboxes or 20, ax=ax)
        ax.set(xlabel="# of BBoxes", ylabel="# of Images", title="Bounding Box Distribution")
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"Histogram saved to {args.plot}")

    if args.sample and args.sample < len(df):
        df = df.sample(args.sample, random_state=42)

    if args.output:
        df.to_csv(args.output)
        print(f"Saved {len(df)} entries to {args.output}")

    print(f"\nTotal images: {len(df)}")
    print(df["BBoxes"].describe().round(2))
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bounding box count statistics")
    parser.add_argument("--gt-pkl", required=True, help="Path to ground-truth pickle")
    parser.add_argument("--model", default="Original", help="Model key in pickle dict")
    parser.add_argument("--max-bboxes", type=int, default=None, help="Filter images with more bboxes")
    parser.add_argument("--sample", type=int, default=None, help="Randomly sample N images")
    parser.add_argument("--output", default=None, help="Save filtered list to CSV")
    parser.add_argument("--plot", default=None, help="Save histogram to file")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
