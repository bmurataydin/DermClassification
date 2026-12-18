"""Result tables of the three external datasets (STRH, HIBA, PH2) from the saved per-image probabilities: Table 13,
Tables S13, S15, S16 and S19, the paired DeLong test of the expert-defined vs. MedSAM-2 masks on PH2 (Section 3.1), and
the per-image table of all external datasets.
  STRH: evaluation/outputs/external_per_image_predictions_final_models.csv, STRH_medsam2_dice.csv
  HIBA: HIBA_external_validation.xlsx (Per_image; one image per lesion)
  PH2:  PH2_external_validation.xlsx (per_image), PH2_eligibility_and_masks.csv
  Frozen ResNet-34 + LR: frozen_resnet34_LR_per_image_probabilities.csv
Default threshold 0.5. Fixed-specificity thresholds (Table S15): fixed on the ISIC cross-validation out-of-fold
probabilities of the 30-feature ensemble.
Output: outputs/external_results_tables.xlsx, outputs/external_per_image_all_datasets.csv
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd  # noqa: E402

from ext_common import OUT, OUT_EVAL, Tee, fmt_p, op_point, pct_ci, rc, threshold_at_spec  # noqa: E402

Tee('external_results_tables.log')
REF = 'Reference (dermatologist / expert)'
MED = 'MedSAM-2'
ENS, SPA, CNN = '30-feature ENS', 'Spatial ENS', 'Frozen ResNet-34 + LR'
MASK = {('STRH', REF): 'Dermatologist-defined', ('PH2', REF): 'Expert-defined', ('STRH', MED): MED, ('HIBA', MED): MED, ('PH2', MED): MED}

# ---------------- per-image table of all external datasets
rows = []
pi = pd.read_csv(os.path.join(OUT_EVAL, 'external_per_image_predictions_final_models.csv'))
sq = pd.read_csv(os.path.join(OUT, 'STRH_medsam2_dice.csv')).set_index('key')
for cfg, model in [('All features + MI selection (30)', ENS), ('Spatial', SPA)]:
    for msk, mlab in [('Dermatologist-defined', REF), ('MedSAM-2-generated', MED)]:
        g = pi[(pi.Config == cfg) & (pi.Mask == msk)]
        rows.append(pd.DataFrame({'dataset': 'STRH', 'model': model, 'mask': mlab, 'id': g.key.values, 'GT': g.GT.values,
                                  'subtype': g.subtype.values, 'prob': g.prob.values}))
fr = pd.read_csv(os.path.join(OUT, 'frozen_resnet34_LR_per_image_probabilities.csv'))
sub_strh = pi.drop_duplicates('key').set_index('key').subtype
for s, mlab in [('STRH dermatologist masks', REF), ('STRH MedSAM-2 masks', MED)]:
    g = fr[fr.Set == s]
    rows.append(pd.DataFrame({'dataset': 'STRH', 'model': CNN, 'mask': mlab, 'id': g.key.values, 'GT': g.GT.values,
                              'subtype': sub_strh.reindex(g.key).values, 'prob': g.prob.values}))
hb = pd.read_excel(os.path.join(OUT, 'HIBA_external_validation.xlsx'), sheet_name='Per_image', index_col=0)
for model in [ENS, SPA, CNN]:
    rows.append(pd.DataFrame({'dataset': 'HIBA', 'model': model, 'mask': MED, 'id': hb.index, 'GT': hb.GT.values,
                              'prob': hb[model].values}))
ph = pd.read_excel(os.path.join(OUT, 'PH2_external_validation.xlsx'), sheet_name='per_image', index_col=0)
for model in [ENS, SPA, CNN]:
    for arm, mlab in [('expert', REF), ('medsam2', MED)]:
        rows.append(pd.DataFrame({'dataset': 'PH2', 'model': model, 'mask': mlab, 'id': ph.index, 'GT': ph.GT.values,
                                  'subtype': ph.diagnosis.values, 'prob': ph[f'{model} | {arm}'].values}))
L = pd.concat(rows, ignore_index=True)
L.to_csv(os.path.join(OUT, 'external_per_image_all_datasets.csv'), index=False)
sel = lambda ds, mask, model: L[(L.dataset == ds) & (L['mask'] == mask) & (L.model == model)]


def metrics_row(g):
    yy = g.GT.values
    m = rc.full_report(yy, g.prob.values, thr=0.5)
    return {'n (malignant/benign)': f'{m["n"]} ({int(yy.sum())}/{int((1 - yy).sum())})',
            'ROC-AUC (95% CI)': rc.fmt_ci(m['AUC'], m['AUC_CI'], pct=False),
            'Sensitivity % (95% CI)': rc.fmt_ci(m['Sens'], m['Sens_CI']), 'Specificity % (95% CI)': rc.fmt_ci(m['Spec'], m['Spec_CI']),
            'Accuracy % (95% CI)': rc.fmt_ci(m['ACC'], m['ACC_CI']), 'Macro F1 % (95% CI)': rc.fmt_ci(m['MacroF1'], m['MacroF1_CI']),
            'PPV % (95% CI)': rc.fmt_ci(m['PPV'], m['PPV_CI']), 'NPV % (95% CI)': rc.fmt_ci(m['NPV'], m['NPV_CI']),
            'TP/FN/FP/TN': f"{m['TP']}/{m['FN']}/{m['FP']}/{m['TN']}"}


# ---------------- Table 13
t13 = []
for ds, mask in [('STRH', REF), ('STRH', MED), ('HIBA', MED), ('PH2', REF), ('PH2', MED)]:
    g = sel(ds, mask, ENS)
    m = rc.full_report(g.GT.values, g.prob.values, thr=0.5)
    t13.append({'Dataset (n; malignant)': f'{ds} ({m["n"]}; {int(g.GT.sum())})', 'Lesion mask': MASK[(ds, mask)],
                'ROC-AUC (95% CI)': rc.fmt_ci(m['AUC'], m['AUC_CI'], pct=False), 'Sens': round(100 * m['Sens'], 1),
                'Spec': round(100 * m['Spec'], 1), 'ACC': round(100 * m['ACC'], 1), 'Macro F1': round(100 * m['MacroF1'], 1)})

# ---------------- PH2: expert-defined vs. MedSAM-2 masks on the same images (paired DeLong test, Section 3.1)
a = sel('PH2', REF, ENS).set_index('id')
b = sel('PH2', MED, ENS).set_index('id').loc[a.index]
a1, a2, p = rc.delong_paired_p(a.GT.values, a.prob.values, b.prob.values)
dl = [{'Model': ENS, 'n': len(a), 'ROC-AUC expert-defined masks': round(a1, 3), 'ROC-AUC MedSAM-2 masks': round(a2, 3),
       'DeLong p (paired)': fmt_p(p)}]

# ---------------- Table S13
s13 = []
pe = pd.read_csv(os.path.join(OUT, 'PH2_eligibility_and_masks.csv'))
he = pd.read_csv(os.path.join(OUT, 'HIBA_eligibility.csv'))
for ds, flow, d, prim in [('HIBA', 'HIBA_eligibility_flow.csv', he, he[he.E6_first_image_of_lesion]), ('PH2', 'PH2_eligibility_flow.csv', pe, pe)]:
    for _, r in pd.read_csv(os.path.join(OUT, flow)).iterrows():
        s13.append({'Dataset': ds, 'Step': r['Step'], 'Value': f"{r['n remaining']} ({r['removed']})"})
    s13 += [{'Dataset': ds, 'Step': 'Final set: malignant / benign', 'Value': f'{int(prim.GT.sum())} / {int((1 - prim.GT).sum())}'},
            {'Dataset': ds, 'Step': 'Smallest Hamming distance to an ISIC-pool image (of 256 bits): minimum, median',
             'Value': f'{d.pool_min_hamming.min()}, {d.pool_min_hamming.median():.0f}'},
            {'Dataset': ds, 'Step': 'Smallest Hamming distance to a development image (n = 2000): minimum, median',
             'Value': f'{d.dev2000_min_hamming.min()}, {d.dev2000_min_hamming.median():.0f}' if ds == 'HIBA' else
             f'{d.dev2000_min_hamming.min()} (minimum)'}]

# ---------------- Tables S15 and S16
oof = pd.read_csv(os.path.join(OUT_EVAL, 'internal_oof_probabilities.csv'))
o = oof[(oof.Config == 'all') & (oof.Model == 'ENS')]
THR = {s: threshold_at_spec(o.GT.values, o.prob_malignant.values, s) for s in [0.95, 0.90, 0.80]}
s15, s16 = [], []
for ds in ['STRH', 'HIBA', 'PH2']:
    for mask in [REF, MED]:
        for model in [ENS, SPA, CNN]:
            g = sel(ds, mask, model)
            if not len(g):
                continue
            key = {'Dataset': ds, 'Mask': MASK[(ds, mask)]}
            s16.append({**key, 'Model': model, **metrics_row(g)})
            if model != ENS:
                continue
            for s in [0.95, 0.90, 0.80]:
                m = op_point(g.GT.values, g.prob.values, THR[s])
                s15.append({**key, 'Target specificity': f'{100 * s:.0f}%', 'Threshold': round(THR[s], 4),
                            'Sensitivity % (95% CI)': pct_ci(m['Sens'], m['Sens_CI']), 'Specificity % (95% CI)': pct_ci(m['Spec'], m['Spec_CI']),
                            'TP/FN/FP/TN': f"{m['TP']}/{m['FN']}/{m['FP']}/{m['TN']}"})

# ---------------- Table S19
iqr = lambda s: f'{s.median():.3f} ({s.quantile(.25):.3f}-{s.quantile(.75):.3f})'
pct = lambda k, n: f'{k} ({100 * k / n:.1f})'


def s19_row(ds, group, g):
    return {'Dataset': ds, 'Group (class / subtype)': group, 'n': len(g), 'Dice median (IQR)': iqr(g.dice),
            'IoU median (IQR)': iqr(g.iou), 'Dice < 0.5, n (%)': pct(int((g.dice < 0.5).sum()), len(g))}


s19 = []
st = sq.rename(columns={'dice_vs_dermatologist': 'dice', 'iou_vs_dermatologist': 'iou'})
for group, g in [('All images', st), ('Malignant', st[st.GT == 1]), ('  Basal cell carcinoma', st[st.subtype == 'Basal cell carcinoma']),
                 ('  Melanoma variants', st[st.subtype == 'Melanoma variants']), ('  SCC & Bowen disease', st[st.subtype == 'SCC & Bowen disease']),
                 ('Non-malignant', st[st.GT == 0])]:
    s19.append(s19_row('STRH', group, g))
pq = pe.rename(columns={'dice_vs_expert': 'dice', 'iou_vs_expert': 'iou'})
for group, g in [('All images', pq), ('Malignant (melanoma)', pq[pq.GT == 1]), ('Benign', pq[pq.GT == 0]),
                 ('  Atypical nevus', pq[pq.diagnosis == 'Atypical nevus']), ('  Common nevus', pq[pq.diagnosis == 'Common nevus'])]:
    s19.append(s19_row('PH2', group, g))

with pd.ExcelWriter(os.path.join(OUT, 'external_results_tables.xlsx')) as w:
    for name, df in [('Table_13', t13), ('DeLong_PH2_masks', dl), ('Table_S13', s13), ('Table_S15', s15), ('Table_S16', s16),
                     ('Table_S19', s19)]:
        pd.DataFrame(df).to_excel(w, sheet_name=name, index=False)
