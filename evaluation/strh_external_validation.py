"""External validation of the saved pipelines on the private clinical dataset (STRH) with dermatologist-defined and
MedSAM-2-generated masks (Tables 8-12 and the STRH rows of Supplementary Table S10). Also writes the per-image
predictions of the two ensembles, which are read by the scripts in external_validation/scripts."""
import os
import pickle

import pandas as pd

from eval_common import (CONFIG_LABEL, MODEL_DIR, MODEL_LABEL, OUT, PRIV_DERM, PRIV_MEDSAM, binary_metrics, fmt_ci,
                         full_report, load_feats, load_gt)

DERM, MEDSAM = 'Dermatologist-defined', 'MedSAM-2-generated'
SETTING = {'spatial': 'Spatial', 'all': 'Selected 30-feature'}
MASK_LABEL = {DERM: 'Dermatologist defined', MEDSAM: 'MedSAM-2 generated'}
gt = load_gt()
gt['key'] = gt['image'].str.upper()
gt = gt.drop_duplicates('key')

rows, pi_frames = [], []
for ds in ['spatial', 'all']:
    for mask, folder in ((DERM, PRIV_DERM), (MEDSAM, PRIV_MEDSAM)):
        X, y, names = load_feats(folder, ds)
        for short in MODEL_LABEL.values():
            if mask == MEDSAM and short != 'ENS':
                continue
            with open(os.path.join(MODEL_DIR, f'{ds}__{short}.pkl'), 'rb') as f:
                pipe = pickle.load(f)
            cols = pipe.feature_names_in_ if hasattr(pipe, 'feature_names_in_') else X.columns
            p = pipe.predict_proba(X[cols])[:, 1]
            pred = pipe.predict(X[cols])
            m = binary_metrics(y, p, pred=pred)
            rows.append({'Feature setting': SETTING[ds], 'Mask type': MASK_LABEL[mask], 'Model': short, 'ACC': m['ACC'],
                         'Macro F1': m['MacroF1'], 'ROC-AUC': m['AUC'], 'Macro Prec': m['MacroPrec'], 'Macro Rec': m['MacroRec']})
            if short == 'ENS':
                d = pd.DataFrame({'key': names.str.upper().values, 'GT': y.values, 'prob': p, 'pred': pred})
                d = d.merge(gt[['key', 'record_no', 'diagnosis_tr', 'subtype']], on='key', how='left')
                d.insert(0, 'Config', CONFIG_LABEL[ds])
                d.insert(1, 'Mask', mask)
                pi_frames.append(d)
per_image = pd.concat(pi_frames, ignore_index=True)


def final_df(ds, mask):
    return per_image[(per_image.Config == CONFIG_LABEL[ds]) & (per_image.Mask == mask)].reset_index(drop=True)


s10_rows = []
for ds, label in SETTING.items():
    d = final_df(ds, DERM)
    rep = full_report(d.GT, d.prob, pred=d.pred)
    s10_rows.append({'Evaluation': 'STRH external (n = 772)', 'Feature setting': label, 'Lesion mask': DERM,
                     'ACC': fmt_ci(rep['ACC'], rep['ACC_CI_Wilson']), 'Macro F1': fmt_ci(rep['MacroF1'], rep['MacroF1_CI']),
                     'ROC-AUC': fmt_ci(rep['AUC'], rep['AUC_CI']), 'Sensitivity': fmt_ci(rep['Sens'], rep['Sens_CI']),
                     'Specificity': fmt_ci(rep['Spec'], rep['Spec_CI']), 'PPV': fmt_ci(rep['PPV'], rep['PPV_CI']),
                     'NPV': fmt_ci(rep['NPV'], rep['NPV_CI'])})

final = final_df('all', DERM)
m = binary_metrics(final.GT, final.prob, pred=final.pred)
table11 = pd.DataFrame({'Actual/Predicted': ['Non-malignant', 'Malignant', 'Total'],
                        'Predicted non-malignant': [m['TN'], m['FN'], m['TN'] + m['FN']],
                        'Predicted malignant': [m['FP'], m['TP'], m['FP'] + m['TP']],
                        'Total': [m['TN'] + m['FP'], m['FN'] + m['TP'], m['n']]})

final['error'] = (final.pred != final.GT).astype(int)
table12 = final.groupby('subtype').agg(group=('GT', 'first'), cases=('error', 'size'), errors=('error', 'sum')).reset_index()
table12 = pd.DataFrame({'Diagnostic subtype': table12.subtype.replace({'Basal cell carcinoma': 'BCC',
                                                                       'SCC & Bowen disease': 'SCC and Bowen disease'}),
                        'Clinical group': table12.group.map({1: 'Malignant', 0: 'Non-malignant'}),
                        'Cases': table12.cases,
                        'Error rate (%)': (100 * table12.errors / table12.cases).round(1)})
table12 = table12.sort_values('Error rate (%)', ascending=False, kind='stable')

with pd.ExcelWriter(os.path.join(OUT, 'strh_external_validation.xlsx')) as w:
    pd.DataFrame(rows).to_excel(w, sheet_name='Tables_8-10', index=False)
    table11.to_excel(w, sheet_name='Table_11', index=False)
    table12.to_excel(w, sheet_name='Table_12', index=False)
    pd.DataFrame(s10_rows).to_excel(w, sheet_name='Table_S10', index=False)
per_image.to_csv(os.path.join(OUT, 'external_per_image_predictions_final_models.csv'), index=False)
