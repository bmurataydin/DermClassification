"""Repeated feature extraction (supplementary Section S3): the k-means quantization of feature_extract.preprocess_image
is not seeded, so features re-extracted from the same pre-processed image are not bit-identical. Features of 100 ISIC
hold-out images (50 per class) are extracted twice from the stored pre-processed images and the predictions of the
saved 30-feature ensemble are compared with those from the stored feature table.
Output: outputs/feature_reextraction_reproducibility.csv
"""
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(1, ROOT)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from feature_extract import _process_single_image  # noqa: E402
from hiba_preprocess_features import build  # noqa: E402

if __name__ == '__main__':
    from ext_common import OUT, rc  # noqa: E402
    X, y, names = rc.load_feats(rc.ISIC_FEATS, 'all')
    Xtr, Xte, ytr, yte, ntr, nte = rc.isic_split(X, y, names)
    rng = np.random.RandomState(1)
    pick = np.concatenate([rng.choice(np.where(yte.values == c)[0], 50, replace=False) for c in [0, 1]])
    nn, yy = nte.values[pick], yte.values[pick]
    args = [(os.path.join(ROOT, 'dataset_preprocessed', 'malignant' if c else 'benign', f'{n}.jpg'), n, int(c)) for n, c in zip(nn, yy)]
    with open(os.path.join(rc.MODEL_DIR, 'all__ENS.pkl'), 'rb') as f:
        pipe = pickle.load(f)
    p_stored = pipe.predict_proba(Xte.iloc[pick][pipe.feature_names_in_])[:, 1]
    rows = []
    for rep in [1, 2]:
        with ProcessPoolExecutor(max(1, os.cpu_count() - 2)) as ex:
            res = list(ex.map(_process_single_image, args))
        F = build(res)[0].set_index('NAME').loc[nn]
        p_new = pipe.predict_proba(F[pipe.feature_names_in_])[:, 1]
        dp = np.abs(p_new - p_stored)
        rows.append({'Re-extraction': rep, 'n': len(nn), 'median |dp|': np.median(dp), '95th percentile |dp|': np.percentile(dp, 95),
                     'max |dp|': dp.max(), 'decision changes at 0.5': int(((p_new >= .5) != (p_stored >= .5)).sum()),
                     'ACC stored features': ((p_stored >= .5) == yy).mean(), 'ACC re-extracted': ((p_new >= .5) == yy).mean(),
                     'ROC-AUC stored features': rc.auc_ci(yy, p_stored)[0], 'ROC-AUC re-extracted': rc.auc_ci(yy, p_new)[0]})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'feature_reextraction_reproducibility.csv'), index=False)
