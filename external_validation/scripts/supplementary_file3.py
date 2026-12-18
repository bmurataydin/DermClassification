"""Supplementary File 3: per-image data of the public external datasets (HIBA, PH2).
Columns: dataset, image identifier, lesion identifier, patient identifier (HIBA), diagnosis, class,
eligibility step at which the image was excluded (if any), in analysis set, Dice with expert mask (PH2), predicted
probabilities of the 30-feature ensemble (reference and MedSAM-2 masks), the spatial-feature ensemble, the frozen
ResNet-34 baseline and the deep reference models (3-seed mean).
HIBA: all 1,635 records of ISIC collection 176; probabilities are given for the images of the analysis set only.
Output: outputs/Supplementary_File_3_public_external_per_image.csv
"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ext_common import OUT, ROOT  # noqa: E402

NAME = {'resnet34': 'ResNet-34', 'resnet50': 'ResNet-50', 'densenet121': 'DenseNet-121', 'efficientnet_b0': 'EfficientNet-B0',
        'convnext_tiny': 'ConvNeXt-Tiny', 'swin_t': 'Swin-T', 'resnet34_unmasked': 'ResNet-34 (unmasked images)'}
D = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(OUT, 'deep_probs', '*_seed*.csv')) if not f.endswith('_history.csv')])
D = D[D.set.str.startswith(('HIBA', 'PH2'))]
deep =D.groupby(['arch', 'set', 'id']).prob.mean()


def deep_cols(ids, sets):
    out = {}
    for arch, nm in NAME.items():
        for set_, lab in sets:
            if arch.endswith('_unmasked') != set_.endswith('unmasked'):
                continue
            s = deep.loc[(arch, set_)] if (arch, set_) in deep.index.droplevel(2) else pd.Series(dtype=float)
            out[f'prob {nm} | {lab}'] = s.reindex(ids).values
    return pd.DataFrame(out)


# ---------------- HIBA
meta = pd.read_json(os.path.join(ROOT, 'external_public', 'HIBA', 'raw', 'metadata_collection_176.jsonl'), lines=True).sort_values('isic_id')
el = pd.read_csv(os.path.join(OUT, 'HIBA_eligibility.csv')).set_index('isic_id')
pi = pd.read_excel(os.path.join(OUT, 'HIBA_external_validation.xlsx'), sheet_name='Per_image', index_col=0)
derm = meta['acquisition.image_type'] == 'dermoscopic'
bm = meta['clinical.diagnosis_1'].isin(['Benign', 'Malignant'])
step = np.where(~derm, 'E1 clinical photograph (not dermoscopic)',
       np.where(~bm, 'E3 diagnosis not mappable (indeterminate)',
       np.where(~meta.isic_id.isin(el.index), 'E5 within-dataset identical duplicate',
       np.where(~meta.isic_id.map(el.E6_first_image_of_lesion).fillna(False).astype(bool), 'E6 not the first image of the lesion', ''))))
H =pd.DataFrame({'dataset': 'HIBA', 'image_id': meta.isic_id.values, 'lesion_id': meta['clinical.lesion_id'].values,
                  'patient_id': meta['clinical.patient_id'].values,
                  'diagnosis': meta['clinical.diagnosis_3'].fillna(meta['clinical.diagnosis_1']).values,
                  'class': meta['clinical.diagnosis_1'].str.lower().values, 'excluded_at_step': step,
                  'in_primary_set': np.where(step == '', 'yes', 'no')})
ids = H.image_id
H['dice_vs_expert_mask'] = np.nan
H['prob 30-feature ENS | reference mask'] = np.nan
H['prob 30-feature ENS | MedSAM-2 mask'] = pi['30-feature ENS'].reindex(ids).values
H['prob Spatial ENS | reference mask'] = np.nan
H['prob Spatial ENS | MedSAM-2 mask'] = pi['Spatial ENS'].reindex(ids).values
H['prob Frozen ResNet-34 + LR | reference mask'] = np.nan
H['prob Frozen ResNet-34 + LR | MedSAM-2 mask'] = pi['Frozen ResNet-34 + LR'].reindex(ids).values
HD = deep_cols(ids, [('HIBA MedSAM-2 masks', 'MedSAM-2 mask'), ('HIBA unmasked', 'unmasked image')])
HD.loc[H.in_primary_set.values != 'yes'] = np.nan
H = pd.concat([H.reset_index(drop=True), HD], axis=1)

# ---------------- PH2
p = pd.read_csv(os.path.join(OUT, 'PH2_eligibility_and_masks.csv'))
L = pd.read_csv(os.path.join(OUT, 'external_per_image_all_datasets.csv'))
L = L[L.dataset == 'PH2'].set_index(['model', 'mask', 'id']).prob
P = pd.DataFrame({'dataset': 'PH2', 'image_id': p.image, 'lesion_id': p.image, 'patient_id': '', 'diagnosis': p.diagnosis,
                  'class': p.GT.map({1: 'malignant', 0: 'benign'}), 'excluded_at_step': '', 'in_primary_set': 'yes'})
P['dice_vs_expert_mask'] = p.dice_vs_expert
for m in ['30-feature ENS', 'Spatial ENS', 'Frozen ResNet-34 + LR']:
    for mk, lab in [('Reference (dermatologist / expert)', 'reference mask'), ('MedSAM-2', 'MedSAM-2 mask')]:
        P[f'prob {m} | {lab}'] = L.loc[(m, mk)].reindex(p.image).values
P = pd.concat([P.reset_index(drop=True), deep_cols(p.image, [('PH2 expert masks', 'reference mask'), ('PH2 MedSAM-2 masks', 'MedSAM-2 mask'),
                                                            ('PH2 unmasked', 'unmasked image')])], axis=1)
S = pd.concat([H, P], ignore_index=True)
S.insert(S.columns.get_loc('prob 30-feature ENS | reference mask'), 'note', '')
S.loc[S.dataset == 'HIBA', 'note'] = 'HIBA: no reference masks; deep-network probabilities = mean of seeds 42/43/44'
S.loc[S.dataset == 'PH2', 'note'] = 'PH2 reference mask = expert mask; deep-network probabilities = mean of seeds 42/43/44'
S.to_csv(os.path.join(OUT, 'Supplementary_File_3_public_external_per_image.csv'), index=False, encoding='utf-8')
