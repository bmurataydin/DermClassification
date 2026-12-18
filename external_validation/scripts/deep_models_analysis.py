"""Evaluation of the deep reference models trained by deep_models_train.py / deep_models_train_parallel.py (Table 14,
Table S20): per seed (42/43/44) sensitivity, specificity, accuracy and macro F1 at the threshold 0.5 (mean +/- SD over
the seeds); ROC-AUC of the 3-seed mean probability with DeLong CI and paired DeLong test against the 30-feature ensemble
on the same images.
Output: outputs/deep_models_results.xlsx, outputs/deep_models_seedavg_probabilities.csv (ISIC, HIBA and PH2 images)
"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd  # noqa: E402

from ext_common import OUT, OUT_EVAL, Tee, fmt_p, rc  # noqa: E402

Tee('deep_models_analysis.log')
NAME = {'resnet34': 'ResNet-34', 'resnet50': 'ResNet-50', 'densenet121': 'DenseNet-121', 'efficientnet_b0': 'EfficientNet-B0',
        'convnext_tiny': 'ConvNeXt-Tiny', 'swin_t': 'Swin-T', 'resnet34_unmasked': 'ResNet-34 (unmasked images)'}
P = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(OUT, 'deep_probs', '*_seed*.csv')) if not f.endswith('_history.csv')])
P['arch'] = pd.Categorical(P.arch, categories=list(NAME), ordered=True)
P = P.sort_values(['arch', 'seed'], kind='stable')
hib = pd.read_csv(os.path.join(OUT, 'HIBA_eligibility.csv')).set_index('isic_id')
e6 = set(hib.index[hib.E6_first_image_of_lesion])
EVAL = [  # (label, set in the probability files, image filter)
    ('ISIC hold-out', 'ISIC hold-out', None),
    ('STRH, dermatologist masks', 'STRH dermatologist masks', None),
    ('STRH, MedSAM-2 masks', 'STRH MedSAM-2 masks', None),
    ('HIBA, MedSAM-2 masks (1 image/lesion)', 'HIBA MedSAM-2 masks', lambda i: i.isin(e6)),
    ('PH2, expert masks', 'PH2 expert masks', None),
    ('PH2, MedSAM-2 masks', 'PH2 MedSAM-2 masks', None),
    ('STRH, unmasked images', 'STRH unmasked', None),
    ('HIBA, unmasked images (1 image/lesion)', 'HIBA unmasked', lambda i: i.isin(e6)),
    ('PH2, unmasked images', 'PH2 unmasked', None)]

# 30-feature ensemble on the same images (unmasked arm: reference masks; HIBA: MedSAM-2 masks)
L = pd.read_csv(os.path.join(OUT, 'external_per_image_all_datasets.csv'))
L = L[L.model == '30-feature ENS']
hold = pd.read_csv(os.path.join(OUT_EVAL, 'internal_holdout_probabilities.csv'))
hold = hold[(hold.Config == 'all') & (hold.Model == 'ENS')].set_index('NAME').rename(columns={'prob_malignant': 'prob'})
ENSG = {'ISIC hold-out': hold[['GT', 'prob']]}
for ds, mk, lab in [('STRH', 'Reference (dermatologist / expert)', 'STRH, dermatologist masks'), ('STRH', 'MedSAM-2', 'STRH, MedSAM-2 masks'),
                    ('PH2', 'Reference (dermatologist / expert)', 'PH2, expert masks'), ('PH2', 'MedSAM-2', 'PH2, MedSAM-2 masks'),
                    ('HIBA', 'MedSAM-2', 'HIBA, MedSAM-2 masks (1 image/lesion)')]:
    ENSG[lab] = L[(L.dataset == ds) & (L['mask'] == mk)].set_index('id')[['GT', 'prob']]
ENSP = {k: v.prob for k, v in ENSG.items()}
ENSP['STRH, unmasked images'] = ENSP['STRH, dermatologist masks']
ENSP['PH2, unmasked images'] = ENSP['PH2, expert masks']
ENSP['HIBA, unmasked images (1 image/lesion)'] = ENSP['HIBA, MedSAM-2 masks (1 image/lesion)']
msd = lambda v: f'{v.mean():.3f} ± {v.std():.3f}'

s20, seedavg, t14, runs = [], [], {}, []
for arch, A in P.groupby('arch', observed=True):
    for lab, src, filt in EVAL:
        S = A[A.set == src]
        if not len(S):
            continue
        if filt is not None:
            S = S[filt(S.id.astype(str))]
        per = []
        for seed, g in S.groupby('seed'):
            m = rc.binary_metrics(g.GT, g.prob)
            per.append({'Sens': m['Sens'], 'Spec': m['Spec'], 'ACC': m['ACC'], 'MacroF1': m['MacroF1']})
        per = pd.DataFrame(per)
        avg = S.groupby('id').agg(GT=('GT', 'first'), prob=('prob', 'mean'))
        seedavg.append(avg.reset_index().assign(model=NAME[arch], set=lab))
        a, lo, hi = rc.auc_ci(avg.GT.values, avg.prob.values)
        e = ENSP[lab].reindex(avg.index.astype(str))
        ok = e.notna().values
        _, a2, p = rc.delong_paired_p(avg.GT.values[ok], avg.prob.values[ok], e.values[ok])
        s20.append({'Model': NAME[arch], 'Evaluation set': lab, 'n (malignant / benign)': f'{len(avg)} ({int(avg.GT.sum())}/{int((1 - avg.GT).sum())})',
                    'ROC-AUC, 3-seed mean probability (95% CI)': f'{a:.3f} ({lo:.3f}-{hi:.3f})', '30-feature ENS ROC-AUC, same images': round(a2, 3),
                    'DeLong p vs. ENS': '<0.0001' if p < 1e-4 else f'{p:.4f}', 'Sensitivity at 0.5': msd(per.Sens),
                    'Specificity at 0.5': msd(per.Spec), 'Accuracy at 0.5': msd(per.ACC), 'Macro F1 at 0.5': msd(per.MacroF1)})
        t14.setdefault(NAME[arch], {})[lab] = f'{a:.3f} (p = {fmt_p(p)})'.replace('p = <', 'p <')
    for seed, g in A.groupby('seed'):
        runs.append({'Model': NAME[arch], 'Seed': seed, 'Trainer': g.trainer.iloc[0], 'Wall time (s)': g.wall_time_s.iloc[0]})

COLS = [('ISIC hold-out', 'ISIC hold-out'), ('STRH, reference', 'STRH, dermatologist masks'), ('PH2, reference', 'PH2, expert masks'),
        ('STRH, MedSAM-2', 'STRH, MedSAM-2 masks'), ('PH2, MedSAM-2', 'PH2, MedSAM-2 masks'), ('HIBA, MedSAM-2', 'HIBA, MedSAM-2 masks (1 image/lesion)')]
UNM = {'STRH, reference': 'STRH, unmasked images', 'PH2, reference': 'PH2, unmasked images', 'HIBA, MedSAM-2': 'HIBA, unmasked images (1 image/lesion)'}
t14_rows = [{'Model': '30-feature ensemble', **{col: f'{rc.binary_metrics(ENSG[lab].GT.values, ENSG[lab].prob.values)["AUC"]:.3f}'
                                                for col, lab in COLS}}]
for model, cells in t14.items():
    unm = model.endswith('(unmasked images)')
    row = {'Model': 'ResNet-34, unmasked images (secondary)' if unm else model}
    for col, lab in COLS:
        key = (UNM.get(col) if col != 'ISIC hold-out' else lab) if unm else lab
        row[col] = cells.get(key, '—')
    t14_rows.append(row)
sa = pd.concat(seedavg)
sa[~sa.set.str.startswith('STRH')].to_csv(os.path.join(OUT, 'deep_models_seedavg_probabilities.csv'), index=False)
with pd.ExcelWriter(os.path.join(OUT, 'deep_models_results.xlsx')) as w:
    pd.DataFrame(t14_rows).to_excel(w, sheet_name='Table_14', index=False)
    pd.DataFrame(s20).to_excel(w, sheet_name='Table_S20', index=False)
    pd.DataFrame(runs).to_excel(w, sheet_name='training', index=False)
