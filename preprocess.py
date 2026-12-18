"""Hair removal, resizing to 256 x 256 and lesion masking (background set to black).

Usage: python preprocess.py <image_dir> <mask_dir> <output_dir> [--png-masks]
<image_dir> contains the sub-folders benign/ and malignant/. The masks are read from the same sub-folders of <mask_dir>
under the image name, or, with --png-masks, from <mask_dir>/<image name>.png (dermatologist-defined masks).
"""

import argparse
from pathlib import Path

import cv2
from tqdm import tqdm

from remove_hair import remove_hair

OUTPUT_SIZE = (256, 256)
CLASSES = ("benign", "malignant")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}


def apply_mask(image, mask):
    mask = cv2.resize(mask, OUTPUT_SIZE, interpolation=cv2.INTER_NEAREST)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    return cv2.bitwise_and(image, image, mask=mask)


def main(image_dir, mask_dir, output_dir, png_masks=False):
    tasks = [(f, c) for c in CLASSES for f in sorted((Path(image_dir) / c).iterdir()) if f.suffix.lower() in EXTENSIONS]
    for c in CLASSES:
        (Path(output_dir) / c).mkdir(parents=True, exist_ok=True)
    failed = 0
    for src, c in tqdm(tasks):
        dst = Path(output_dir) / c / src.name
        if dst.exists():
            continue
        mask_path = Path(mask_dir) / f"{src.stem}.png" if png_masks else Path(mask_dir) / c / src.name
        try:
            image = remove_hair(cv2.imread(str(src), cv2.IMREAD_COLOR))
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            cv2.imwrite(str(dst), apply_mask(image, mask))
        except Exception as e:
            tqdm.write(f"{src.name}: {e}")
            failed += 1
    print(f"images: {len(tasks)}, failed: {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image_dir")
    parser.add_argument("mask_dir")
    parser.add_argument("output_dir")
    parser.add_argument("--png-masks", action="store_true")
    args = parser.parse_args()
    main(args.image_dir, args.mask_dir, args.output_dir, args.png_masks)
