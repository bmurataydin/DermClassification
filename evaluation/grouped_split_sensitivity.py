"""Sensitivity analysis for lesion/patient-level dependence in the ISIC development subset (Supplementary Table S14).

The 80/20 split was image-level. (1) The final ensembles are re-evaluated on the hold-out images whose lesion/patient
does not occur in the training subset; (2) the protocol is repeated with a grouped split (StratifiedGroupKFold,
groups = patient ID, else lesion ID, else image ID) and the resulting models are also tested on the STRH dataset.
"""
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from eval_common import (ISIC_FEATS, OUT, PRIV_DERM, PRIV_MEDSAM, RS, USE_FS, auc_ci, binary_metrics,
                         get_models, isic_split, load_feats, make_pipe)

meta = pd.read_json(os.path.join(OUT, 'isic_metadata_raw.jsonl'), lines=True).drop_duplicates('isic_id').set_index('isic_id')


def group_of(n):
    if n in meta.index:
        r = meta.loc[n]
        for col in ['clinical.patient_id', 'clinical.lesion_id']:
            v = r.get(col)
            if isinstance(v, str) and v:
                return v
    return n


def row(ds, analysis, y, prob, pred, with_ci=True):
    m = binary_metrics(y, prob, pred=pred)
    auc = f"{m['AUC']:.4f}"
    if with_ci:
        _, lo, hi = auc_ci(y, prob)
        auc += f' ({lo:.4f}-{hi:.4f})'
    return {'Feature setting': {'spatial': 'Spatial', 'all': 'Selected 30-feature'}[ds], 'Analysis': analysis, 'n': m['n'], 'ACC': m['ACC'],
            'Macro F1': m['MacroF1'], 'ROC-AUC (95% CI)': auc, 'Sensitivity': m['Sens'], 'Specificity': m['Spec']}


rows = []
hold = pd.read_csv(os.path.join(OUT, 'internal_holdout_probabilities.csv'))
for ds in ['spatial', 'all']:
    X, y, names = load_feats(ISIC_FEATS, ds)
    Xtr, Xte, ytr, yte, ntr, nte = isic_split(X, y, names)
    g_tr = set(group_of(n) for n in ntr)
    clean = np.array([group_of(n) not in g_tr for n in nte])
    h = hold[(hold.Config == ds) & (hold.Model == 'ENS')].set_index('NAME').loc[nte]
    for lab, keep in [('Original hold-out', np.ones(len(nte), bool)),
                      ('Original hold-out, overlapping lesions/patients removed', clean)]:
        rows.append(row(ds, lab, h.GT.values[keep], h.prob_malignant.values[keep], h.pred.values[keep]))

    groups = np.array([group_of(n) for n in names])
    tr_idx, te_idx = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RS).split(X, y, groups))
    Xg_tr, yg_tr, gg_tr = X.iloc[tr_idx].reset_index(drop=True), y.iloc[tr_idx].reset_index(drop=True), groups[tr_idx]
    Xg_te, yg_te = X.iloc[te_idx].reset_index(drop=True), y.iloc[te_idx].reset_index(drop=True)
    model = get_models()['Ensemble (Voting)']
    fold_acc, fold_auc = [], []
    for a, b in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RS).split(Xg_tr, yg_tr, gg_tr):
        p = make_pipe(model, USE_FS[ds]).fit(Xg_tr.iloc[a], yg_tr.iloc[a])
        m = binary_metrics(yg_tr.iloc[b], p.predict_proba(Xg_tr.iloc[b])[:, 1], pred=p.predict(Xg_tr.iloc[b]))
        fold_acc.append(m['ACC'])
        fold_auc.append(m['AUC'])
    final = make_pipe(model, USE_FS[ds]).fit(Xg_tr, yg_tr)
    rows.append(row(ds, f'Grouped re-split hold-out (grouped 5-fold CV ACC {np.mean(fold_acc):.4f} ± '
                        f'{np.std(fold_acc, ddof=1):.4f}, ROC-AUC {np.mean(fold_auc):.4f})',
                    yg_te, final.predict_proba(Xg_te)[:, 1], final.predict(Xg_te)))
    for mask_lab, folder in [('dermatologist masks', PRIV_DERM), ('MedSAM-2 masks', PRIV_MEDSAM)]:
        Xe, ye, _ = load_feats(folder, ds)
        rows.append(row(ds, f'Grouped-split model, external, {mask_lab}', ye, final.predict_proba(Xe[X.columns])[:, 1],
                        final.predict(Xe[X.columns]), with_ci=False))

pd.DataFrame(rows).to_excel(os.path.join(OUT, 'lesion_grouped_sensitivity.xlsx'), sheet_name='Table_S14', index=False)
