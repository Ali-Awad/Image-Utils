"""Extract, process, and merge image patches using sliding windows.

Uses the EMPatches library for patch extraction with configurable patch size
and stride. Supports optional border cropping and padding on individual
patches before merging them back into a full image.

Example:
    python -m tiling.patchify \
        --image input.jpg \
        --patch-size 250 \
        --stride 100 \
        --crop-border 10 \
        --pad-border 10 \
        --output-dir patches/ \
        --merge merged_output.jpg
"""

from __future__ import annotations

import argparse
import glob
import os

import cv2
import numpy as np
from empatches import EMPatches


def extract_patches(
    image_path: str,
    patch_size: int = 250,
    stride: int = 100,
    crop_border: int = 0,
    pad_border: int = 0,
    pad_value: int = 255,
) -> tuple[list[np.ndarray], list]:
    """Extract patches from an image with optional border processing."""
    emp = EMPatches()
    img = cv2.imread(image_path)
    patches, indices = emp.extract_patches(img, patchsize=patch_size, stride=stride)

    if crop_border > 0 or pad_border > 0:
        processed = []
        for patch in patches:
            p = np.uint8(patch)
            if crop_border > 0:
                b = crop_border
                p = p[b:-b, b:-b]
            if pad_border > 0:
                p = cv2.copyMakeBorder(
                    p, pad_border, pad_border, pad_border, pad_border,
                    cv2.BORDER_CONSTANT, value=pad_value,
                )
            processed.append(p)
        return processed, indices

    return [np.uint8(p) for p in patches], indices


def save_patches(patches: list[np.ndarray], output_dir: str) -> None:
    """Save individual patch images to a directory."""
    os.makedirs(output_dir, exist_ok=True)
    for i, patch in enumerate(patches):
        cv2.imwrite(os.path.join(output_dir, f"{i}.jpg"), patch)
    print(f"Saved {len(patches)} patches to {output_dir}")


def merge_patches(
    patch_dir: str, indices: list, ext: str = "jpg"
) -> np.ndarray:
    """Load patches from a directory and merge them back."""
    emp = EMPatches()
    files = sorted(
        glob.glob(os.path.join(patch_dir, f"*.{ext}")),
        key=lambda f: int(os.path.splitext(os.path.basename(f))[0]),
    )
    patches = [cv2.imread(f) for f in files]
    return emp.merge_patches(patches, indices, mode="avg").astype(np.uint8)


def run(args: argparse.Namespace) -> None:
    patches, indices = extract_patches(
        args.image,
        patch_size=args.patch_size,
        stride=args.stride,
        crop_border=args.crop_border,
        pad_border=args.pad_border,
    )

    if args.output_dir:
        save_patches(patches, args.output_dir)

    if args.merge:
        if args.output_dir:
            merged = merge_patches(args.output_dir, indices)
        else:
            emp = EMPatches()
            merged = emp.merge_patches(patches, indices, mode="avg").astype(np.uint8)
        cv2.imwrite(args.merge, merged)
        print(f"Merged image saved to {args.merge}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Image patch extraction and merging")
    parser.add_argument("--image", required=True, help="Input image path")
    parser.add_argument("--patch-size", type=int, default=250)
    parser.add_argument("--stride", type=int, default=100)
    parser.add_argument("--crop-border", type=int, default=0, help="Pixels to crop from each patch edge")
    parser.add_argument("--pad-border", type=int, default=0, help="Pixels to pad around each patch")
    parser.add_argument("--output-dir", default=None, help="Save individual patches to directory")
    parser.add_argument("--merge", default=None, help="Save merged image to path")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
