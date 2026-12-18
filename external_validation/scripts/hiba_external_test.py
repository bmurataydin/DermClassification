"""Test of the saved 30-feature and spatial-feature ensembles (evaluation/models/{all,spatial}__ENS.pkl) and the frozen
ResNet-34 + LR baseline (frozen_resnet34_baseline.py) on HIBA with MedSAM-2 masks: predicted probabilities of the
analysis set (one image per lesion, E6).
Output: outputs/HIBA_external_validation.xlsx (Per_image)
"""
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd  # noqa: E402

from ext_common import OUT, ROOT, rc  # noqa: E402

DER = os.path.join(ROOT, 'external_public', 'HIBA', 'derived')
MODELS = ['30-feature ENS', 'Spatial ENS', 'Frozen ResNet-34 + LR']

el = pd.read_csv(os.path.join(OUT, 'HIBA_eligibility.csv')).set_index('isic_id')
probs = {}
for cfg, lab in [('all', MODELS[0]), ('spatial', MODELS[1])]:
    with open(os.path.join(rc.MODEL_DIR, f'{cfg}__ENS.pkl'), 'rb') as f:
        pipe = pickle.load(f)
    F = pd.read_csv(os.path.join(DER, 'features', f'{cfg}_hiba_medsam2.csv')).set_index('NAME')
    probs[lab] = pd.Series(pipe.predict_proba(F[pipe.feature_names_in_])[:, 1], index=F.index)
fr = pd.read_csv(os.path.join(OUT, 'frozen_resnet34_LR_per_image_probabilities.csv'))
probs[MODELS[2]] = fr[fr.Set == 'HIBA MedSAM-2 masks'].set_index('key').prob

ids = el.index.intersection(probs[MODELS[0]].index)
prim = el.loc[ids][el.loc[ids].E6_first_image_of_lesion].index
pd.DataFrame(probs).join(el[['GT']]).loc[prim].to_excel(os.path.join(OUT, 'HIBA_external_validation.xlsx'), sheet_name='Per_image')
