"""Supplementary File 2: isic_id, class, split and duplicate_group (1-23 = groups of identical images of
evaluation/outputs/isic_phash_duplicates.csv; empty if the image has no identical copy in the development subset).
Output: outputs/Supplementary_File_2_ISIC_image_IDs.csv
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd  # noqa: E402

from ext_common import OUT, OUT_EVAL, rc  # noqa: E402

X, y, names = rc.load_feats(rc.ISIC_FEATS, 'all')
Xtr, Xte, ytr, yte, ntr, nte = rc.isic_split(X, y, names)
df = pd.DataFrame({'isic_id': list(ntr) + list(nte), 'GT': list(ytr) + list(yte), 'split': ['train'] * len(ntr) + ['hold-out'] * len(nte)})
df['class'] = df.GT.map({0: 'benign', 1: 'malignant'})
dup = pd.read_csv(os.path.join(OUT_EVAL, 'isic_phash_duplicates.csv'))
grp = {n.strip(): i for i, s in enumerate(dup.images, 1) for n in s.split(',')}
df['duplicate_group'] = df.isic_id.map(grp).astype('Int64')
df.sort_values('isic_id')[['isic_id', 'class', 'split', 'duplicate_group']].to_csv(
    os.path.join(OUT, 'Supplementary_File_2_ISIC_image_IDs.csv'), index=False)
