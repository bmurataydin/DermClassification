"""Test of the saved 30-feature and spatial-feature ensembles (evaluation/models/{all,spatial}__ENS.pkl) and the frozen
ResNet-34 + LR baseline (frozen_resnet34_baseline.py) on PH2 with expert and MedSAM-2 masks: predicted probabilities of
the 200 images.
Output: outputs/PH2_external_validation.xlsx (per_image)
"""
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd  # noqa: E402

from ext_common import OUT, ROOT, rc  # noqa: E402

DER = os.path.join(ROOT, 'external_public', 'PH2', 'derived')
MODELS = ['30-feature ENS', 'Spatial ENS', 'Frozen ResNet-34 + LR']
d = pd.read_csv(os.path.join(OUT, 'PH2_eligibility_and_masks.csv')).set_index('image')
P = {}
for cfg, lab in [('all', MODELS[0]), ('spatial', MODELS[1])]:
    with open(os.path.join(rc.MODEL_DIR, f'{cfg}__ENS.pkl'), 'rb') as f:
        pipe = pickle.load(f)
    for arm in ['expert', 'medsam2']:
        F = pd.read_csv(os.path.join(DER, 'features', f'{cfg}_ph2_{arm}.csv')).set_index('NAME')
        P[(lab, arm)] = pd.Series(pipe.predict_proba(F[pipe.feature_names_in_])[:, 1], index=F.index)
fr = pd.read_csv(os.path.join(OUT, 'frozen_resnet34_LR_per_image_probabilities.csv'))
for arm, s in [('expert', 'PH2 expert masks'), ('medsam2', 'PH2 MedSAM-2 masks')]:
    P[(MODELS[2], arm)] = fr[fr.Set == s].set_index('key').prob

per = d[['diagnosis', 'GT', 'dice_vs_expert', 'iou_vs_expert']].copy()
for (m, arm), s in P.items():
    per[f'{m} | {arm}'] = s
per.to_excel(os.path.join(OUT, 'PH2_external_validation.xlsx'), sheet_name='per_image')
