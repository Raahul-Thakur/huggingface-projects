"""Create companion caption files for each image in a dataset folder.

Usage:
    python training/prepare_dataset.py --images-dir data/my_style --token "sks style"
"""

from __future__ import annotations

import argparse
from pathlib import Path

VALID_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", required=True, type=Path)
    parser.add_argument("--token", required=True, help="Identifier token/prompt for your custom style")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    images_dir = args.images_dir
    if not images_dir.exists():
        raise SystemExit(f"Directory does not exist: {images_dir}")

    images = [p for p in images_dir.iterdir() if p.suffix.lower() in VALID_EXTS]
    if not images:
        raise SystemExit("No images found. Expected png/jpg/jpeg/webp files.")

    for image_path in images:
        caption_path = image_path.with_suffix(".txt")
        if caption_path.exists() and not args.overwrite:
            continue
        caption_path.write_text(f"{args.token}, artwork", encoding="utf-8")

    print(f"Prepared {len(images)} images in: {images_dir}")


if __name__ == "__main__":
    main()
