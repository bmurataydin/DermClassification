"""Diagnostic subtypes of the ISIC development subset (ISIC metadata, evaluation/outputs/isic_metadata_raw.jsonl) and
of STRH (Table 2, Table S18 A), chi-square test of the malignant subtype distribution, and subtype-level results of the
30-feature ensemble at the default threshold (Table S18 B), from the saved probabilities.
Output: outputs/subtype_composition_and_shift.xlsx
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from ext_common import OUT, OUT_EVAL, STRH_GROUP, Tee, fmt_p, load_isic_meta, rc  # noqa: E402

Tee('subtype_shift_analysis.log')
CFG = 'All features + MI selection (30)'
MAL3 = ['Melanoma', 'Basal cell carcinoma', 'SCC (incl. in situ / Bowen)']

meta = load_isic_meta()
oof = pd.read_csv(os.path.join(OUT_EVAL, 'internal_oof_probabilities.csv'))
oof = oof[(oof.Config == 'all') & (oof.Model == 'ENS')].rename(columns={'NAME': 'isic_id', 'prob_malignant': 'prob'})
hold = pd.read_csv(os.path.join(OUT_EVAL, 'internal_holdout_probabilities.csv'))
hold = hold[(hold.Config == 'all') & (hold.Model == 'ENS')].rename(columns={'NAME': 'isic_id', 'prob_malignant': 'prob'})
oof['Set'], hold['Set'] = 'train', 'hold-out'
isic = pd.concat([oof, hold], ignore_index=True).merge(meta, on='isic_id', how='left')
pi = pd.read_csv(os.path.join(OUT_EVAL, 'external_per_image_predictions_final_models.csv'))
strh = {m: pi[(pi.Config == CFG) & (pi.Mask == m)].reset_index(drop=True) for m in ['Dermatologist-defined', 'MedSAM-2-generated']}
for d in strh.values():
    d['dx_group'] = d.subtype.map(STRH_GROUP).fillna(d.subtype)
derm = strh['Dermatologist-defined']


def comp(df, label_col, cls_val, name):
    s = df[df.GT == cls_val][label_col].value_counts()
    return pd.DataFrame({'Subtype': s.index, f'{name} n': s.values, f'{name} %': (100 * s.values / s.sum()).round(1)})


mal = comp(isic, 'dx_group', 1, 'ISIC all').merge(comp(isic[isic.Set == 'train'], 'dx_group', 1, 'ISIC training'), on='Subtype', how='outer') \
    .merge(comp(isic[isic.Set == 'hold-out'], 'dx_group', 1, 'ISIC hold-out'), on='Subtype', how='outer') \
    .merge(comp(derm, 'dx_group', 1, 'STRH'), on='Subtype', how='outer').fillna(0).sort_values('ISIC all n', ascending=False)
ben = comp(isic, 'dx_group', 0, 'ISIC all').merge(comp(derm, 'subtype', 0, 'STRH'), on='Subtype', how='outer').fillna(0).sort_values('Subtype')
table = np.array([[mal.set_index('Subtype').loc[g, f'{s} n'] for g in MAL3] for s in ['ISIC all', 'STRH']])
print('chi-square test of the malignant subtype distribution (melanoma, BCC, SCC), ISIC vs STRH: p '
      f'{fmt_p(stats.chi2_contingency(table)[1])}')


def cell(s, gt):
    if not len(s):
        return '-'
    k = int((s.prob >= 0.5).sum()) if gt == 1 else int((s.prob < 0.5).sum())
    lo, hi = rc.wilson(k, len(s))
    return f'{100 * k / len(s):.1f} ({100 * lo:.1f}-{100 * hi:.1f}) / n = {len(s)}; median {round(s.prob.median(), 4)}'


sets = [('ISIC cross-validation, out-of-fold (n = 1600)', isic[isic.Set == 'train']), ('ISIC hold-out (n = 400)', isic[isic.Set == 'hold-out']),
        ('STRH, dermatologist-defined masks (n = 772)', derm), ('STRH, MedSAM-2 masks (n = 772)', strh['MedSAM-2-generated'])]
s18b = []
for g, gt in [(MAL3[0], 1), (MAL3[1], 1), (MAL3[2], 1), ('Collision (>=1 malignant)', 1), ('Melanocytic nevus', 0)]:
    s18b.append({'Subtype': g, 'Metric': 'Sensitivity % (95% CI)' if gt else 'Specificity % (95% CI)',
                 **{lab: cell(df[(df.GT == gt) & (df.dx_group == g)], gt) for lab, df in sets}})
with pd.ExcelWriter(os.path.join(OUT, 'subtype_composition_and_shift.xlsx')) as w:
    mal.to_excel(w, sheet_name='Malignant_subtypes_ISIC_vs_STRH', index=False)
    ben.to_excel(w, sheet_name='Benign_subtypes_ISIC_vs_STRH', index=False)
    pd.DataFrame(s18b).to_excel(w, sheet_name='Table_S18B', index=False)
