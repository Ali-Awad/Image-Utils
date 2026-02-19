"""Generate text-label images for grid visualizations.

Creates simple images with centered text, configurable size, font, colors,
and optional rotation — used as row/column labels in comparison grids.

Example:
    python -m visualization.generate_labels \
        --labels "Original" "ACDC" "TEBCF" \
        --width 800 --height 200 \
        --font-size 120 \
        --output-dir labels/
"""

from __future__ import annotations

import argparse
import os

from PIL import Image, ImageDraw, ImageFont


def generate_label(
    text: str,
    width: int = 800,
    height: int = 200,
    font_size: int = 120,
    font_path: str = "arial.ttf",
    bg_color: str = "white",
    text_color: str = "black",
    rotation: int = 0,
    y_offset: int = 0,
) -> Image.Image:
    """Create a single text-label image."""
    img = Image.new("RGB", (width, height), color=bg_color)
    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.truetype(font_path, size=font_size)
    except OSError:
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (width - tw) / 2
    y = (height - th) / 2 + y_offset

    draw.text((x, y), text, font=font, fill=text_color)

    if rotation:
        img = img.rotate(rotation, expand=True, fillcolor=bg_color)

    return img


def run(args: argparse.Namespace) -> None:
    os.makedirs(args.output_dir, exist_ok=True)

    for label in args.labels:
        img = generate_label(
            text=label,
            width=args.width,
            height=args.height,
            font_size=args.font_size,
            bg_color=args.bg_color,
            text_color=args.text_color,
            rotation=args.rotation,
            y_offset=args.y_offset,
        )
        safe_name = label.replace(" ", "_").replace("/", "_")
        out_path = os.path.join(args.output_dir, f"{safe_name}.jpg")
        img.save(out_path)
        print(f"  {out_path}")

    print(f"Generated {len(args.labels)} label images")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text-label images")
    parser.add_argument("--labels", nargs="+", required=True, help="Text labels to generate")
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--height", type=int, default=200)
    parser.add_argument("--font-size", type=int, default=120)
    parser.add_argument("--bg-color", default="white")
    parser.add_argument("--text-color", default="black")
    parser.add_argument("--rotation", type=int, default=0)
    parser.add_argument("--y-offset", type=int, default=0)
    parser.add_argument("--output-dir", required=True, help="Output directory")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
