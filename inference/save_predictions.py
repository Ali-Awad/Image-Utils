"""Serialize model predictions and ground truth to pickle files.

Iterates over YOLO datasets for multiple models, runs inference, and saves
the resulting detections and ground-truth annotations as pickle dictionaries
for efficient downstream metric computation.

Example:
    python -m inference.save_predictions \
        --data-dir data/RUOD_Files \
        --checkpoint-dir checkpoints \
        --dataset RUOD \
        --models Original ACDC TEBCF \
        --classes holothurian echinus scallop starfish fish corals diver cuttlefish turtle jellyfish \
        --save-dir ./pickles \
        --split test \
        --gt-only
"""

from __future__ import annotations

import argparse
import os
import pickle
from pathlib import Path

import supervision as sv
import torch
from super_gradients.training import models
from tqdm import tqdm


def run(args: argparse.Namespace) -> None:
    device = "cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu"
    os.makedirs(args.save_dir, exist_ok=True)

    all_predictions: dict[str, dict] = {}
    all_gt: dict[str, dict] = {}

    for model_name in args.models:
        location = os.path.join(args.data_dir, model_name)
        ds = sv.DetectionDataset.from_yolo(
            images_directory_path=f"{location}/{args.split}/images",
            annotations_directory_path=f"{location}/{args.split}/labels",
            data_yaml_path=f"{location}/data.yaml",
            force_masks=False,
        )

        best_model = None
        if not args.gt_only:
            checkpoint = os.path.join(
                args.checkpoint_dir, args.dataset, model_name, "ckpt_best.pth"
            )
            best_model = models.get(
                args.arch, num_classes=len(args.classes), checkpoint_path=checkpoint
            )
            if device == "cuda":
                best_model = best_model.cuda()

        predictions = {}
        gt = {}
        for image_path in tqdm(ds.image_paths, desc=model_name):
            basename = os.path.splitext(os.path.basename(image_path))[0] + args.ext

            gt[image_path] = sv.Detections(
                xyxy=ds.annotations[image_path].xyxy,
                class_id=ds.annotations[image_path].class_id,
            )

            if best_model is not None:
                result = best_model.predict(
                    image_path, iou=args.iou, conf=args.conf,
                    nms_top_k=1000, max_predictions=300,
                )
                pred = result[0].prediction if hasattr(result, "__getitem__") else result.prediction
                predictions[image_path] = sv.Detections(
                    xyxy=pred.bboxes_xyxy,
                    confidence=pred.confidence,
                    class_id=pred.labels.astype(int),
                )

        if predictions:
            all_predictions[model_name] = predictions
        all_gt[model_name] = gt

    tag = args.tag or f"{args.split}"
    if all_predictions:
        with open(os.path.join(args.save_dir, f"{tag}_predictions.pickle"), "wb") as f:
            pickle.dump(all_predictions, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open(os.path.join(args.save_dir, f"{tag}_gt.pickle"), "wb") as f:
        pickle.dump(all_gt, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"Saved to {args.save_dir}/ with tag '{tag}'")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serialize predictions & GT to pickle")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint-dir", default=None, help="Required unless --gt-only")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--classes", nargs="+", required=True)
    parser.add_argument("--arch", default="yolo_nas_l")
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--ext", default=".jpg")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--split", default="test", help="Dataset split (train/val/test/All)")
    parser.add_argument("--save-dir", required=True)
    parser.add_argument("--tag", default=None, help="Output file prefix (default: split name)")
    parser.add_argument("--gt-only", action="store_true", help="Only save ground truth, skip inference")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
