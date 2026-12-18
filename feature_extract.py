"""Feature extraction from the preprocessed lesion images.

Usage: python feature_extract.py <benign_dir> <malignant_dir> <output_dir>
Writes <group>_ben.xlsx and <group>_mal.xlsx for the feature groups doku (texture), hist (histogram), sekil (shape),
frekans (frequency domain), spatial (texture + histogram + shape) and all (all four groups).
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from matlab2python.ozellik_cikarma import feat_ext_doku, feat_ext_freq, feat_ext_hist, feat_ext_shape, leveling

MAX_WORKERS = os.cpu_count() - 2
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def preprocess_image(image_path, target_size=(256, 256)):
    """Resizing, min-max normalization and k-means quantization to 32 colours."""
    img = cv2.imread(image_path)
    if img is None:
        return None
    img = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
    mn, mx = img.min(), img.max()
    if mx > mn:
        img_norm = ((img.astype(np.float32) - mn) / (mx - mn) * 255).astype(np.uint8)
    else:
        img_norm = img
    return leveling(img_norm, 32)


def _process_single_image(args):
    """args: (image_path, name, label). Returns the feature groups of one image."""
    image_path, base_name, gt_label = args
    try:
        processed_img = preprocess_image(image_path)
        if processed_img is None:
            print(f"  not readable: {image_path}")
            return None
        results = {}
        for f_name, f_func in (('doku', feat_ext_doku), ('hist', feat_ext_hist), ('sekil', feat_ext_shape),
                               ('frekans', feat_ext_freq)):
            df = f_func(processed_img)
            df['NAME'] = base_name
            df['GT'] = gt_label
            results[f_name] = df
        return results
    except Exception as e:
        print(f"  {base_name}: {e}")
        return None


def extract_and_save_features(input_dir, gt_label, file_suffix, output_dir):
    image_files = sorted(f for f in os.listdir(input_dir)
                         if os.path.isfile(os.path.join(input_dir, f)) and os.path.splitext(f)[1].lower() in EXTENSIONS)
    args_list = [(os.path.join(input_dir, f), os.path.splitext(f)[0], gt_label) for f in image_files]
    feats = {'doku': [], 'hist': [], 'sekil': [], 'frekans': []}
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(_process_single_image, a): a[1] for a in args_list}
        for future in tqdm(as_completed(futures), total=len(futures), desc=file_suffix):
            result = future.result()
            if result is not None:
                for key in feats:
                    feats[key].append(result[key])
    feats = {key: pd.concat(val, ignore_index=True) for key, val in feats.items()}

    os.makedirs(output_dir, exist_ok=True)
    for f_name, df in feats.items():
        df.to_excel(os.path.join(output_dir, f"{f_name}_{file_suffix}.xlsx"), index=False)

    def drop_meta(df):
        return df.drop(columns=['NAME', 'GT'])

    pd.concat([drop_meta(feats['doku']), drop_meta(feats['hist']), feats['sekil']], axis=1).to_excel(
        os.path.join(output_dir, f"spatial_{file_suffix}.xlsx"), index=False)
    pd.concat([drop_meta(feats['doku']), drop_meta(feats['hist']), drop_meta(feats['sekil']), feats['frekans']],
              axis=1).to_excel(os.path.join(output_dir, f"all_{file_suffix}.xlsx"), index=False)
    print(f"{file_suffix}: {len(feats['doku'])} images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("benign_dir")
    parser.add_argument("malignant_dir")
    parser.add_argument("output_dir")
    args = parser.parse_args()
    extract_and_save_features(args.benign_dir, 0, 'ben', args.output_dir)
    extract_and_save_features(args.malignant_dir, 1, 'mal', args.output_dir)
