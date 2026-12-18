"""Dice and IoU per image between the MedSAM-2 masks of the private clinical dataset (STRH;
private_dataset_segmented/{benign,malignant}) and the dermatologist-defined masks (private_dataset/mask/*.png).
Output: outputs/STRH_medsam2_dice.csv
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import cv2  # noqa: E402
import pandas as pd  # noqa: E402


def find(folder, key, exts):
    for cls in ['benign', 'malignant', '']:
        for e in exts:
            for k in [key, key.lower(), key.upper()]:
                p = os.path.join(ROOT, folder, cls, k + e)
                if os.path.exists(p):
                    return p
    return None


if __name__ == '__main__':
    from ext_common import OUT, OUT_EVAL  # noqa: E402
    pi = pd.read_csv(os.path.join(OUT_EVAL, 'external_per_image_predictions_final_models.csv'))
    keys = pi[pi.Config == 'All features + MI selection (30)'].drop_duplicates('key')[['key', 'GT', 'subtype']]
    rows = []
    for r in keys.itertuples():
        h, w = cv2.imread(find('private_dataset', r.key, ['.jpg', '.JPG'])).shape[:2]
        a = cv2.imread(find('private_dataset_segmented', r.key, ['.jpg', '.JPG']), cv2.IMREAD_GRAYSCALE) > 127
        b = cv2.imread(find(os.path.join('private_dataset', 'mask'), r.key, ['.png', '.PNG']), cv2.IMREAD_GRAYSCALE)
        b = cv2.resize(b, (w, h), interpolation=cv2.INTER_NEAREST) > 127 if b.shape != (h, w) else b > 127
        s, u = a.sum() + b.sum(), (a | b).sum()
        rows.append({'key': r.key, 'GT': r.GT, 'subtype': r.subtype, 'dice_vs_dermatologist': 2 * (a & b).sum() / s if s else 1.0,
                     'iou_vs_dermatologist': (a & b).sum() / u if u else 1.0})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'STRH_medsam2_dice.csv'), index=False)
