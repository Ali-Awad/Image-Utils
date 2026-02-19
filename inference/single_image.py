"""Run YOLO-NAS inference on a single image with ground-truth overlay.

Loads a YOLO-NAS model and runs detection on a single image, optionally
drawing ground-truth bounding boxes alongside predictions for visual
comparison.

Example:
    python -m inference.single_image \
        --image data/RUOD/Original/test/images/000001.jpg \
        --checkpoint checkpoints/RUOD/Original/ckpt_best.pth \
        --data-yaml data/RUOD/Original/data.yaml \
        --classes holothurian echinus scallop starfish fish corals diver cuttlefish turtle jellyfish \
        --show-gt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
import torch
from PIL import Image
from super_gradients.training import models


def load_model(
    arch: str, num_classes: int, checkpoint: str, device: str = "cuda"
) -> torch.nn.Module:
    """Load a YOLO-NAS model from a checkpoint."""
    model = models.get(arch, num_classes=num_classes, checkpoint_path=checkpoint)
    return model.to(device) if device == "cuda" and torch.cuda.is_available() else model


def infer(
    model: torch.nn.Module,
    image_path: str,
    classes: list[str],
    conf: float = 0.5,
    iou: float = 0.7,
) -> sv.Detections:
    """Run inference and return supervision Detections."""
    result = model.predict(image_path, iou=iou, conf=conf, nms_top_k=1000, max_predictions=300)
    prediction = result[0].prediction if hasattr(result, "__getitem__") else result.prediction
    return sv.Detections(
        xyxy=prediction.bboxes_xyxy,
        confidence=prediction.confidence,
        class_id=prediction.labels.astype(int),
    )


def annotate_image(
    image: np.ndarray,
    detections: sv.Detections,
    classes: list[str],
    show_confidence: bool = True,
) -> np.ndarray:
    """Draw bounding boxes on an image."""
    annotator = sv.BoxAnnotator(thickness=2)
    if show_confidence and detections.confidence is not None:
        labels = [
            f"{classes[cid]} {conf:.2f}"
            for cid, conf in zip(detections.class_id, detections.confidence)
        ]
    else:
        labels = [classes[cid] for cid in detections.class_id]
    return annotator.annotate(scene=image.copy(), detections=detections, labels=labels)


def load_ground_truth(
    image_path: str, annotations_dir: str, data_yaml: str
) -> sv.Detections | None:
    """Load YOLO-format ground truth for a given image."""
    images_dir = str(Path(image_path).parent)
    try:
        ds = sv.DetectionDataset.from_yolo(
            images_directory_path=images_dir,
            annotations_directory_path=annotations_dir,
            data_yaml_path=data_yaml,
            force_masks=False,
        )
        return ds.annotations.get(image_path)
    except Exception:
        return None


def run(args: argparse.Namespace) -> Image.Image:
    """Execute single-image inference pipeline."""
    model = load_model(args.arch, len(args.classes), args.checkpoint, args.device)
    detections = infer(model, args.image, args.classes, args.conf, args.iou)
    image = cv2.imread(args.image)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    pred_frame = annotate_image(image_rgb, detections, args.classes)

    if args.show_gt and args.data_yaml:
        annotations_dir = str(Path(args.image).parent).replace("images", "labels")
        gt = load_ground_truth(args.image, annotations_dir, args.data_yaml)
        if gt is not None:
            gt_frame = annotate_image(image_rgb, gt, args.classes, show_confidence=False)
            combined = np.concatenate([gt_frame, pred_frame], axis=1)
            result_image = Image.fromarray(combined)
        else:
            result_image = Image.fromarray(pred_frame)
    else:
        result_image = Image.fromarray(pred_frame)

    if args.output:
        result_image.save(args.output)
    else:
        result_image.show()
    return result_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-image YOLO-NAS inference")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument("--data-yaml", default=None, help="Path to data.yaml (for GT loading)")
    parser.add_argument("--arch", default="yolo_nas_l", help="Model architecture")
    parser.add_argument("--classes", nargs="+", required=True, help="Class names")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.7, help="IoU threshold for NMS")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--show-gt", action="store_true", help="Show ground truth alongside predictions")
    parser.add_argument("--output", default=None, help="Save result to path (otherwise display)")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
