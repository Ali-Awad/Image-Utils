"""Batch inference across multiple models with per-image confusion metrics.

Runs YOLO-NAS inference on every image listed in a CSV (or discovered in a
YOLO dataset directory) for each specified model. Outputs annotated images
and/or a CSV with per-image TP, FP, FN counts.

Example:
    python -m inference.batch_inference \
        --data-dir data/RUOD_Files \
        --checkpoint-dir checkpoints \
        --dataset RUOD \
        --models Original ACDC TEBCF \
        --classes holothurian echinus scallop starfish fish corals diver cuttlefish turtle jellyfish \
        --save-dir results/inference \
        --save-metrics
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import supervision as sv
import torch
from PIL import Image
from super_gradients.training import models
from tqdm import tqdm


def run(args: argparse.Namespace) -> None:
    device = "cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu"

    for model_name in args.models:
        experiment = f"{args.dataset}/{model_name}"
        location = os.path.join(args.data_dir, model_name)
        checkpoint = os.path.join(args.checkpoint_dir, experiment, "ckpt_best.pth")

        best_model = models.get(
            args.arch, num_classes=len(args.classes), checkpoint_path=checkpoint
        )
        if device == "cuda":
            best_model = best_model.cuda()

        ds = sv.DetectionDataset.from_yolo(
            images_directory_path=f"{location}/test/images",
            annotations_directory_path=f"{location}/test/labels",
            data_yaml_path=f"{location}/data.yaml",
            force_masks=False,
        )

        if args.source_csv:
            df_images = pd.read_csv(args.source_csv, dtype=str)
            image_names = df_images[model_name].dropna().tolist()
            image_paths = [
                os.path.join(location, "test", "images", name) for name in image_names
            ]
        else:
            image_paths = list(ds.image_paths)

        save_path = os.path.join(args.save_dir, model_name)
        os.makedirs(save_path, exist_ok=True)

        metrics_rows = []
        for image_path in tqdm(image_paths, desc=model_name):
            basename = os.path.splitext(os.path.basename(image_path))[0] + args.ext
            result = best_model.predict(
                image_path, iou=args.iou, conf=args.conf, nms_top_k=1000, max_predictions=300
            )
            prediction = result[0].prediction if hasattr(result, "__getitem__") else result.prediction
            detections = sv.Detections(
                xyxy=prediction.bboxes_xyxy,
                confidence=prediction.confidence,
                class_id=prediction.labels.astype(int),
            )

            if args.save_images:
                label_path = os.path.join(
                    args.data_dir, "Original", "test", "labels",
                    os.path.splitext(os.path.basename(image_path))[0] + ".txt",
                )
                if os.path.exists(label_path):
                    f = pd.read_csv(label_path, sep=" ", header=None)
                    target_class_ids = f.iloc[:, 0].values.tolist()
                    target_bboxes = np.array(f.drop(f.columns[0], axis=1).values.tolist())
                    gt_img = Image.fromarray(
                        result.draw(
                            target_bboxes_format="normalized_cxcywh",
                            target_bboxes=target_bboxes,
                            target_class_ids=target_class_ids,
                            class_names=args.classes,
                        )
                    )
                else:
                    gt_img = Image.fromarray(
                        result.draw(class_names=args.classes)
                    )
                gt_img.save(os.path.join(save_path, f"{basename}.jpg"))

            if args.save_metrics and image_path in ds.annotations:
                pred_arr = np.vstack((
                    detections.xyxy.T, detections.class_id, detections.confidence
                )).T
                targ_arr = np.vstack((
                    ds.annotations[image_path].xyxy.T,
                    ds.annotations[image_path].class_id,
                )).T
                cm = sv.ConfusionMatrix.evaluate_detection_batch(
                    predictions=pred_arr, targets=targ_arr,
                    num_classes=len(args.classes),
                    conf_threshold=args.conf, iou_threshold=args.iou,
                )
                n = len(args.classes)
                metrics_rows.append({
                    "image": basename,
                    "TP": cm.diagonal().sum(),
                    "FP": cm[n, :].sum(),
                    "FN": cm[:, n].sum(),
                })

        if args.save_metrics and metrics_rows:
            df = pd.DataFrame(metrics_rows).astype({"TP": int, "FP": int, "FN": int})
            df.to_csv(os.path.join(args.save_dir, f"{model_name}_rates.csv"), index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch YOLO-NAS inference across models")
    parser.add_argument("--data-dir", required=True, help="Root data directory with model subfolders")
    parser.add_argument("--checkpoint-dir", required=True, help="Root checkpoint directory")
    parser.add_argument("--dataset", required=True, help="Dataset name (e.g. RUOD)")
    parser.add_argument("--models", nargs="+", required=True, help="Model names to evaluate")
    parser.add_argument("--classes", nargs="+", required=True, help="Class names")
    parser.add_argument("--arch", default="yolo_nas_l")
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--ext", default=".jpg", help="Image extension")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--source-csv", default=None, help="CSV with per-model image lists")
    parser.add_argument("--save-dir", required=True, help="Output directory")
    parser.add_argument("--save-images", action="store_true", help="Save annotated images")
    parser.add_argument("--save-metrics", action="store_true", help="Save per-image TP/FP/FN CSV")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
