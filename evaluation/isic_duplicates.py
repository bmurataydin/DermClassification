"""Identical-image check in the 2000-image development subset: images with identical 256-bit perceptual hashes
(pHash, 16 x 16) computed on the original downloaded images (Section 2.1, Supplementary Table S11)."""
import os
from collections import defaultdict

import imagehash
import pandas as pd
from PIL import Image

from eval_common import ISIC_FEATS, OUT, ROOT, isic_split, load_feats

X, y, names = load_feats(ISIC_FEATS, 'all')
_, _, _, _, ntr, nte = isic_split(X, y, names)
split = {n: 'train' for n in ntr} | {n: 'hold-out' for n in nte}
lab = dict(zip(names, y))
groups = defaultdict(list)
for n in names:
    cls = 'malignant' if lab[n] == 1 else 'benign'
    with Image.open(os.path.join(ROOT, 'dataset', cls, f'{n}.jpg')) as im:
        groups[str(imagehash.phash(im.convert('RGB'), hash_size=16))].append(n)
dups = {h: v for h, v in groups.items() if len(v) > 1}
rows = [{'hash': h, 'images': ', '.join(v), 'splits': ', '.join(split[x] for x in v),
         'cross_split': len({split[x] for x in v}) > 1} for h, v in dups.items()]
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'isic_phash_duplicates.csv'), index=False)
print('identical-image groups:', len(dups))
