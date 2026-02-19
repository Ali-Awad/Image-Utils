"""Compute detection metrics (mAP, Precision, Recall) from pickled predictions.

Loads serialized prediction and ground-truth pickle files produced by
`inference.save_predictions`, then computes mAP@50, TP, FP, FN, Precision,
and Recall for each model. Supports filtering by image list (CSV), computing
metrics for separate image groups, and comparing against a baseline model.

Example:
    python -m evaluation.compute_metrics \
        --predictions-pkl pickles/test_predictions.pickle \
        --gt-pkl pickles/test_gt.pickle \
        --models Original ACDC TEBCF BayesRet \
        --classes holothurian echinus scallop starfish fish corals diver cuttlefish turtle jellyfish \
        --mode total \
        --output results/metrics.csv
"""

from __future__ import annotations

import argparse
import os
import pickle

import numpy as np
import pandas as pd
import supervision as sv


def load_pickle(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def compute_for_detections(
    predictions: list[sv.Detections],
    targets: list[sv.Detections],
    classes: list[str],
    conf: float,
    iou: float,
) -> dict[str, float]:
    """Compute mAP, TP, FP, FN, Precision, Recall for a list of detections."""
    n = len(classes)
    mAP = sv.MeanAveragePrecision.from_detections(
        predictions=predictions, targets=targets
    ).map50

    cm = sv.ConfusionMatrix.from_detections(
        predictions=predictions, targets=targets,
        classes=classes, conf_threshold=conf, iou_threshold=iou,
    )
    tp = cm.matrix.diagonal().sum()
    fp = cm.matrix[n, :].sum()
    fn = cm.matrix[:, n].sum()
    pr = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rc = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {"mAP": mAP, "TP": tp, "FP": fp, "FN": fn, "Pr": pr, "Rc": rc}


def run_total(
    all_pred: dict, all_gt: dict, models: list[str], classes: list[str],
    conf: float, iou: float, image_csv: str | None, max_bboxes: int,
) -> pd.DataFrame:
    """Compute metrics over the full set of images (optionally filtered)."""
    image_names = None
    if image_csv:
        df = pd.read_csv(image_csv, dtype=str)
        image_names = df.iloc[:, 0].tolist() if "filename" in df.columns else df.iloc[:, 0].tolist()

    rows = {}
    for model in models:
        predictions, targets = [], []
        gt_source = all_gt.get("Original", all_gt.get(model, {}))
        pred_source = all_pred.get(model, {})

        keys = image_names if image_names else list(gt_source.keys())
        for key in keys:
            gt = gt_source.get(key)
            if gt is None or len(gt.xyxy) > max_bboxes:
                continue
            targets.append(gt)
            matched_key = next((k for k in pred_source if os.path.basename(k) == key or k == key or key in k), None)
            if matched_key:
                predictions.append(pred_source[matched_key])
            else:
                predictions.append(sv.Detections.empty())

        rows[model] = compute_for_detections(predictions, targets, classes, conf, iou)

    df = pd.DataFrame(rows).T.round(2)
    return df


def run_groups(
    all_pred: dict, all_gt: dict, models: list[str], classes: list[str],
    conf: float, iou: float, csv_files: list[str], compare_baseline: bool,
) -> pd.DataFrame:
    """Compute metrics for separate image groups defined by CSV files."""
    all_results = []
    for csv_path in csv_files:
        df_images = pd.read_csv(csv_path, dtype=str)
        rows = {}
        for model in models:
            pred_source = all_pred.get(model, {})
            gt_source = all_gt.get(model, {})
            image_keys = df_images[model].dropna().tolist() if model in df_images.columns else []

            predictions = [pred_source[k] for k in image_keys if k in pred_source]
            targets = [gt_source[k] for k in image_keys if k in gt_source]

            if predictions and targets:
                rows[model] = compute_for_detections(predictions, targets, classes, conf, iou)
        if rows:
            all_results.append(pd.DataFrame(rows).T)

    if all_results:
        result = pd.concat(all_results).groupby(level=0).first().round(2)
        if compare_baseline and "Original" in result.index:
            diff = result.sub(result.loc["Original"], axis=1)
            result = result.join(diff, rsuffix="_delta")
        return result
    return pd.DataFrame()


def run(args: argparse.Namespace) -> None:
    all_pred = load_pickle(args.predictions_pkl) if args.predictions_pkl else {}
    all_gt = load_pickle(args.gt_pkl)

    if args.mode == "total":
        df = run_total(all_pred, all_gt, args.models, args.classes,
                       args.conf, args.iou, args.image_csv, args.max_bboxes)
    elif args.mode == "groups":
        if not args.group_csvs:
            raise ValueError("--group-csvs required for mode=groups")
        df = run_groups(all_pred, all_gt, args.models, args.classes,
                        args.conf, args.iou, args.group_csvs, args.compare_baseline)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")

    print(df.to_string())
    if args.output:
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        df.to_csv(args.output)
        print(f"\nSaved to {args.output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute detection metrics from pickled predictions")
    parser.add_argument("--predictions-pkl", default=None, help="Path to predictions pickle")
    parser.add_argument("--gt-pkl", required=True, help="Path to ground-truth pickle")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--classes", nargs="+", required=True)
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--mode", choices=["total", "groups"], default="total")
    parser.add_argument("--image-csv", default=None, help="CSV with image filenames to evaluate")
    parser.add_argument("--max-bboxes", type=int, default=10000, help="Skip images with more bboxes")
    parser.add_argument("--group-csvs", nargs="+", default=None, help="CSVs defining image groups")
    parser.add_argument("--compare-baseline", action="store_true", help="Compute deltas vs first model")
    parser.add_argument("--output", default=None, help="Save results CSV")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
