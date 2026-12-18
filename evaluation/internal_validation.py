"""Internal validation on the ISIC development subset: five-fold cross-validation on the training subset and evaluation
on the hold-out subset for the six feature configurations and nine classifiers (Supplementary Tables S1b, S2-S8 and
S10). Saves the final fitted pipelines and the out-of-fold and hold-out probabilities used by the other scripts."""
import os
import pickle

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold

from eval_common import (CONFIGS, CONFIG_LABEL, ISIC_FEATS, MODEL_DIR, MODEL_LABEL, OUT, RS, USE_FS, binary_metrics,
                         fmt_ci, full_report, get_models, isic_split, load_feats, make_pipe)

METRICS = [('ACC', 'ACC'), ('MacroF1', 'Macro F1'), ('AUC', 'ROC-AUC'), ('MacroPrec', 'Macro Precision'),
           ('MacroRec', 'Macro Recall')]
S10_METRICS = [('ACC', 'ACC'), ('MacroF1', 'Macro F1'), ('AUC', 'ROC-AUC'), ('Sens', 'Sensitivity'),
               ('Spec', 'Specificity'), ('PPV', 'PPV'), ('NPV', 'NPV')]
S10_CONFIGS = {'spatial': 'Spatial', 'all': 'Selected 30-feature'}

table_rows, s8_rows, s10_rows, oof_frames, hold_frames = [], [], [], [], []
for ds in CONFIGS:
    X, y, names = load_feats(ISIC_FEATS, ds)
    Xtr, Xte, ytr, yte, ntr, nte = isic_split(X, y, names)
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=RS).split(Xtr, ytr))
    for mname, model in get_models().items():
        short = MODEL_LABEL[mname]
        oof = np.full(len(ytr), np.nan)
        per_fold = []
        for tri, vai in folds:
            pipe = make_pipe(model, USE_FS[ds]).fit(Xtr.iloc[tri], ytr.iloc[tri])
            prob = pipe.predict_proba(Xtr.iloc[vai])[:, 1]
            oof[vai] = prob
            per_fold.append(binary_metrics(ytr.iloc[vai], prob, pred=pipe.predict(Xtr.iloc[vai])))
        oof_frames.append(pd.DataFrame({'Config': ds, 'Model': short, 'NAME': ntr, 'GT': ytr, 'prob_malignant': oof}))

        final = make_pipe(model, USE_FS[ds]).fit(Xtr, ytr)
        prob = final.predict_proba(Xte)[:, 1]
        pred = final.predict(Xte)
        hold = binary_metrics(yte, prob, pred=pred)
        hold_frames.append(pd.DataFrame({'Config': ds, 'Model': short, 'NAME': nte, 'GT': yte, 'prob_malignant': prob, 'pred': pred}))
        with open(os.path.join(MODEL_DIR, f'{ds}__{short}.pkl'), 'wb') as f:
            pickle.dump(final, f)

        row = {'Feature configuration': CONFIG_LABEL[ds], 'Model': short}
        for key, label in METRICS:
            v = np.array([m[key] for m in per_fold])
            row[f'CV {label} mean'] = v.mean()
            row[f'CV {label} SD'] = v.std()  # population SD (ddof = 0)
        for key, label in METRICS:
            row[f'Hold-out {label}'] = hold[key]
        table_rows.append(row)

        if short == 'ENS' and ds in S10_CONFIGS:
            cfg = S10_CONFIGS[ds]
            cols = [('TN', 'TN'), ('FP', 'FP'), ('FN', 'FN'), ('TP', 'TP'), ('ACC', 'ACC'), ('MacroF1', 'Macro F1'),
                    ('AUC', 'ROC-AUC'), ('Sens', 'Sensitivity'), ('Spec', 'Specificity')]
            for k, m in enumerate(per_fold, 1):
                s8_rows.append({'Configuration': cfg, 'Fold': k, **{label: m[key] for key, label in cols}})
            s8_rows.append({'Configuration': cfg, 'Fold': 'Mean ± SD',
                            **{label: f'{np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}'
                               for key, label in cols[4:] for v in [[m[key] for m in per_fold]]}})

            cv = {'Evaluation': 'ISIC 5-fold CV (n = 1600)', 'Feature setting': cfg, 'Lesion mask': 'MedSAM-2'}
            for key, label in S10_METRICS:
                v = np.array([m[key] for m in per_fold])
                half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
                cv[label] = fmt_ci(v.mean(), (v.mean() - half, min(v.mean() + half, 1.0)))
            rep = full_report(yte, prob, pred=pred)
            ho = {'Evaluation': 'ISIC hold-out (n = 400)', 'Feature setting': cfg, 'Lesion mask': 'MedSAM-2',
                  'ACC': fmt_ci(rep['ACC'], rep['ACC_CI_Wilson']), 'Macro F1': fmt_ci(rep['MacroF1'], rep['MacroF1_CI']),
                  'ROC-AUC': fmt_ci(rep['AUC'], rep['AUC_CI']), 'Sensitivity': fmt_ci(rep['Sens'], rep['Sens_CI']),
                  'Specificity': fmt_ci(rep['Spec'], rep['Spec_CI']), 'PPV': fmt_ci(rep['PPV'], rep['PPV_CI']),
                  'NPV': fmt_ci(rep['NPV'], rep['NPV_CI'])}
            s10_rows += [{k: v.replace('-100.0)', '-100)') for k, v in r.items()} for r in (cv, ho)]

        if USE_FS[ds] and short == 'ENS':
            sel = list(X.columns[final.named_steps['feature_selection'].get_support()])
            pd.Series(sel, name='selected_feature').to_csv(os.path.join(OUT, 'selected_30_features.csv'), index=False)
        print(f'{ds:8s} {short:5s} hold-out ACC {hold["ACC"]:.4f}', flush=True)

s10 = pd.DataFrame(s10_rows)
s10['order'] = s10['Evaluation'].str.startswith('ISIC hold-out').astype(int)
with pd.ExcelWriter(os.path.join(OUT, 'internal_validation.xlsx')) as w:
    pd.DataFrame(table_rows).to_excel(w, sheet_name='Tables_S2-S7', index=False)
    pd.DataFrame(s8_rows).to_excel(w, sheet_name='Table_S8', index=False)
    s10.sort_values('order', kind='stable').drop(columns='order').to_excel(w, sheet_name='Table_S10', index=False)
pd.concat(oof_frames).to_csv(os.path.join(OUT, 'internal_oof_probabilities.csv'), index=False)
pd.concat(hold_frames).to_csv(os.path.join(OUT, 'internal_holdout_probabilities.csv'), index=False)
