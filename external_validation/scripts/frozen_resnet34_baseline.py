"""Frozen ImageNet ResNet-34 baseline: 512-d embeddings of the 256 x 256 masked lesion images + standardized L2
logistic regression, fitted on the 1,600 ISIC training images. Per-image probabilities on the external datasets
(STRH, HIBA, PH2; Table S16).
Run after hiba_preprocess_features.py and ph2_preprocess_features.py.
Output: outputs/frozen_resnet34_LR_per_image_probabilities.csv
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from torchvision import models  # noqa: E402
from torchvision.transforms import v2 as T  # noqa: E402

from ext_common import OUT, ROOT, rc  # noqa: E402

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(42)


def read_rgb(path):
    return cv2.cvtColor(cv2.resize(cv2.imread(path), (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def strh_set(folder, feat_folder):
    _, yf, nf = rc.load_feats(feat_folder, 'all')
    lab = dict(zip(nf.str.upper(), yf))
    paths, ys, keys = [], [], []
    for cls in ['benign', 'malignant']:
        for f in sorted(os.listdir(os.path.join(folder, cls))):
            k = os.path.splitext(f)[0].upper()
            if k in lab:
                paths.append(os.path.join(folder, cls, f))
                ys.append(int(cls == 'malignant'))
                keys.append(k)
    return paths, ys, keys


X, y, names = rc.load_feats(rc.ISIC_FEATS, 'all')
Xtr, Xte, ytr, yte, ntr, nte = rc.isic_split(X, y, names)
tr_paths = [os.path.join(ROOT, 'dataset_preprocessed', 'malignant' if c else 'benign', f'{n}.jpg') for n, c in zip(ntr, ytr)]
hiba = pd.read_csv(os.path.join(OUT, 'HIBA_eligibility.csv'))
ph2 = pd.read_csv(os.path.join(OUT, 'PH2_eligibility_and_masks.csv'))
HDER = os.path.join(ROOT, 'external_public', 'HIBA', 'derived', 'preprocessed_medsam2')
PDER = os.path.join(ROOT, 'external_public', 'PH2', 'derived')
sets = {'STRH dermatologist masks': strh_set(os.path.join(ROOT, 'private_dataset', 'dataset_preprocessed'), rc.PRIV_DERM),
        'STRH MedSAM-2 masks': strh_set(os.path.join(ROOT, 'private_dataset_preprocessed'), rc.PRIV_MEDSAM),
        'HIBA MedSAM-2 masks': ([os.path.join(HDER, f'{k}.jpg') for k in hiba.isic_id], list(hiba.GT), list(hiba.isic_id))}
for arm, lab in [('expert', 'PH2 expert masks'), ('medsam2', 'PH2 MedSAM-2 masks')]:
    sets[lab] = ([os.path.join(PDER, f'preprocessed_{arm}', f'{k}.jpg') for k in ph2.image], list(ph2.GT), list(ph2.image))

plain = T.Compose([T.ToImage(), T.Resize(224, antialias=True), T.ToDtype(torch.float32, scale=True),
                   T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
enc = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
enc.fc = nn.Identity()
enc = enc.to(DEV).eval()


@torch.no_grad()
def embed(paths, bs=64):
    out = []
    for i in range(0, len(paths), bs):
        xb = torch.stack([plain(read_rgb(p)) for p in paths[i:i + bs]]).to(DEV)
        out.append(enc(xb).float().cpu().numpy())
    return np.concatenate(out)


E_tr = embed(tr_paths)
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, random_state=42)).fit(E_tr, ytr)
per = []
for name, (paths, ys, keys) in sets.items():
    per.append(pd.DataFrame({'Set': name, 'key': keys, 'GT': ys, 'prob': lr.predict_proba(embed(paths))[:, 1]}))
pd.concat(per).to_csv(os.path.join(OUT, 'frozen_resnet34_LR_per_image_probabilities.csv'), index=False)
