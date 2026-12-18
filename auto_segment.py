"""MedSAM-2 lesion segmentation. A single positive point at the image centre is used as the prompt; of the three
masks returned, the one with the highest predicted IoU is kept. The binary mask is written under the name of the
input image.

Usage: python auto_segment.py <image_dir> <mask_dir>
<image_dir> contains the sub-folders benign/ and malignant/; the masks are written to the same sub-folders of <mask_dir>.
"""

import argparse
import logging
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

MEDSAM2_DIR = "./MedSAM2"
MODEL_CONFIG = "sam2.1_hiera_t512.yaml"
CHECKPOINT = "./MedSAM2/checkpoints/MedSAM2_latest.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASSES = ("benign", "malignant")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}


def add_library_path():
    path = str(Path(MEDSAM2_DIR).resolve())
    if path not in sys.path:
        sys.path.insert(0, path)


def load_model(device=DEVICE):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(Path(MEDSAM2_DIR).resolve() / "sam2" / "configs"), version_base=None):
        overrides = [
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_via_stability=true",
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_delta=0.05",
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_thresh=0.98",
        ]
        cfg = compose(config_name=MODEL_CONFIG, overrides=overrides)
        OmegaConf.resolve(cfg)
        model = instantiate(cfg.model, _recursive_=True)
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["model"])
    model = model.to(device)
    model.eval()
    return SAM2ImagePredictor(model)


def segment(img_rgb, predictor):
    """Returns the boolean lesion mask and its predicted IoU."""
    h, w = img_rgb.shape[:2]
    with torch.no_grad():
        predictor.set_image(img_rgb)
    masks, iou_scores, _ = predictor.predict(
        point_coords=np.array([[w // 2, h // 2]], dtype=np.float32),
        point_labels=np.array([1]),
        multimask_output=True,
    )
    best = int(np.argmax(iou_scores))
    return masks[best].astype(bool), float(iou_scores[best])


def main(image_dir, mask_dir):
    logging.basicConfig(level=logging.WARNING)
    add_library_path()
    predictor = load_model()
    tasks = [(f, c) for c in CLASSES for f in sorted((Path(image_dir) / c).iterdir()) if f.suffix.lower() in EXTENSIONS]
    for c in CLASSES:
        (Path(mask_dir) / c).mkdir(parents=True, exist_ok=True)
    failed = 0
    for src, c in tqdm(tasks):
        dst = Path(mask_dir) / c / src.name
        if dst.exists():
            continue
        try:
            img_bgr = cv2.imread(str(src))
            mask, _ = segment(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), predictor)
            cv2.imwrite(str(dst), mask.astype(np.uint8) * 255)
        except Exception as e:
            tqdm.write(f"{src.name}: {e}")
            failed += 1
    print(f"images: {len(tasks)}, failed: {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image_dir")
    parser.add_argument("mask_dir")
    args = parser.parse_args()
    main(args.image_dir, args.mask_dir)
