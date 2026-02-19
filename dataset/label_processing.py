"""Process YOLO label files: remap class IDs and normalize coordinates.

Reads YOLO-format `.txt` label files, applies a class ID mapping (e.g.,
to match a different annotation schema), optionally drops specific classes,
and clamps bounding box coordinates to [0, 1].

Example:
    python -m dataset.label_processing \
        --labels-dir data/RUOD/Original/test/labels \
        --mapping 5 7 6 1 4 0 9 2 3 8 \
        --drop-class 10 \
        --clamp
"""

from __future__ import annotations

import argparse
import glob
import os


def process_labels(
    labels_dir: str,
    mapping: list[str] | None = None,
    drop_classes: list[int] | None = None,
    clamp: bool = True,
    ext: str = "txt",
) -> int:
    """Process all YOLO label files in a directory.

    Returns the number of files processed.
    """
    drop_classes = set(drop_classes or [])
    files = glob.glob(os.path.join(labels_dir, f"*.{ext}"))
    count = 0

    for filepath in files:
        with open(filepath) as f:
            lines = f.readlines()

        new_lines = []
        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue

            class_id = int(float(parts[0]))

            if class_id in drop_classes:
                continue

            if mapping and class_id < len(mapping):
                parts[0] = mapping[class_id]

            if clamp:
                for i in range(1, len(parts)):
                    val = float(parts[i])
                    parts[i] = str(min(max(val, 0.0), 1.0))

            new_lines.append(" ".join(parts) + "\n")

        with open(filepath, "w") as f:
            f.writelines(new_lines)
        count += 1

    return count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Process YOLO label files")
    parser.add_argument("--labels-dir", required=True, help="Directory containing .txt label files")
    parser.add_argument("--mapping", nargs="+", default=None,
                        help="Class ID mapping: position i maps old class i to new ID")
    parser.add_argument("--drop-class", type=int, nargs="+", default=None,
                        help="Class IDs to remove entirely")
    parser.add_argument("--clamp", action="store_true", help="Clamp coordinates to [0, 1]")
    parser.add_argument("--ext", default="txt")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    n = process_labels(args.labels_dir, args.mapping, args.drop_class, args.clamp, args.ext)
    print(f"Processed {n} label files in {args.labels_dir}")
