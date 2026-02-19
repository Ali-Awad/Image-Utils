"""Create a video from a sequence of images.

Reads images from a directory in natural sort order and assembles them into
an MP4 video at the specified frame rate.

Example:
    python -m utils.video_creator \
        --image-dir frames/ \
        --output output.mp4 \
        --fps 30 \
        --ext jpg
"""

from __future__ import annotations

import argparse
import glob
import os

import moviepy.video.io.ImageSequenceClip
from natsort import natsorted


def create_video(image_dir: str, output: str, fps: int = 30, ext: str = "jpg") -> None:
    """Assemble images into a video file."""
    pattern = os.path.join(image_dir, f"*.{ext}")
    image_files = natsorted(glob.glob(pattern))

    if not image_files:
        print(f"No .{ext} files found in {image_dir}")
        return

    clip = moviepy.video.io.ImageSequenceClip.ImageSequenceClip(image_files, fps=fps)
    clip.write_videofile(output)
    print(f"Created video with {len(image_files)} frames at {fps} fps: {output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create video from image sequence")
    parser.add_argument("--image-dir", required=True, help="Directory containing images")
    parser.add_argument("--output", required=True, help="Output video path (e.g. output.mp4)")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--ext", default="jpg")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    create_video(args.image_dir, args.output, args.fps, args.ext)
