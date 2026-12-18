"""Pre-processing and handcrafted features of the HIBA images with the functions of the main pipeline: hair removal
(remove_hair.py), masking (preprocess.py; the masked image is written as .jpg), feature extraction
(feature_extract._process_single_image) and the column order of feature_extract.py ('all', 'spatial').
Output: external_public/HIBA/derived/{preprocessed_medsam2, features}/
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(1, ROOT)
import cv2  # noqa: E402
import pandas as pd  # noqa: E402

from feature_extract import _process_single_image  # noqa: E402
from preprocess import apply_mask  # noqa: E402
from remove_hair import remove_hair  # noqa: E402

DER = os.path.join(ROOT, 'external_public', 'HIBA', 'derived')


def preprocess(img_path, mask_path, out_path):
    image = remove_hair(cv2.imread(img_path, cv2.IMREAD_COLOR))
    cv2.imwrite(out_path, apply_mask(image, cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)))
    return out_path


def build(results):
    """Column order of feature_extract.py: spatial = texture + histogram + shape, all = all four groups."""
    f = {k: pd.concat([r[k] for r in results], ignore_index=True) for k in ['doku', 'hist', 'sekil', 'frekans']}
    nm = lambda df: df.drop(columns=['NAME', 'GT'])
    spatial = pd.concat([nm(f['doku']), nm(f['hist']), f['sekil']], axis=1)
    allf = pd.concat([nm(f['doku']), nm(f['hist']), nm(f['sekil']), f['frekans']], axis=1)
    return allf, spatial


def run(args):
    img, msk, pre, name, gt = args
    preprocess(img, msk, pre)
    return _process_single_image((pre, name, gt))


if __name__ == '__main__':
    from ext_common import OUT  # noqa: E402
    el = pd.read_csv(os.path.join(OUT, 'HIBA_eligibility.csv'))
    pre_dir, fdir = os.path.join(DER, 'preprocessed_medsam2'), os.path.join(DER, 'features')
    os.makedirs(pre_dir, exist_ok=True)
    os.makedirs(fdir, exist_ok=True)
    args = [(r.path, os.path.join(DER, 'medsam2_masks', f'{r.isic_id}.jpg'), os.path.join(pre_dir, f'{r.isic_id}.jpg'), r.isic_id, int(r.GT))
            for r in el.itertuples()]
    with ProcessPoolExecutor(max(1, os.cpu_count() - 2)) as ex:
        res = [r for r in ex.map(run, args, chunksize=4) if r is not None]
    allf, spatial = build(res)
    allf.to_csv(os.path.join(fdir, 'all_hiba_medsam2.csv'), index=False)
    spatial.to_csv(os.path.join(fdir, 'spatial_hiba_medsam2.csv'), index=False)
