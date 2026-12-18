"""MedSAM-2 masks of the eligible HIBA images with the settings of auto_segment.py. Masks are saved as 0/255 .jpg like
the ISIC masks.
Output: external_public/HIBA/derived/medsam2_masks/*.jpg
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(1, ROOT)
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ext_common import OUT  # noqa: E402

if __name__ == '__main__':
    el = pd.read_csv(os.path.join(OUT, 'HIBA_eligibility.csv'))
    mdir = os.path.join(ROOT, 'external_public', 'HIBA', 'derived', 'medsam2_masks')
    os.makedirs(mdir, exist_ok=True)
    os.chdir(ROOT)
    import auto_segment as aseg  # noqa: E402
    aseg.add_library_path()
    predictor = aseg.load_model()
    for r in el.itertuples():
        rgb = cv2.cvtColor(cv2.imread(r.path), cv2.COLOR_BGR2RGB)
        m, _ = aseg.segment(rgb, predictor)
        cv2.imwrite(os.path.join(mdir, f'{r.isic_id}.jpg'), m.astype(np.uint8) * 255)
