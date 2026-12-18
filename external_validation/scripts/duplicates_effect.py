"""Effect of the 23 groups of identical images (evaluation/outputs/isic_phash_duplicates.csv) in the ISIC development
subset on the internal results of the 30-feature and spatial ensembles (Table S11), from the saved probabilities.
 (b) hold-out images whose identical copy is in the training subset are removed;
 (c) as (b), and hold-out images sharing a lesion or patient identifier with the training subset are removed;
 (e) training images whose identical copy was in another cross-validation fold are removed from the pooled
     out-of-fold probabilities (folds as in evaluation/internal_validation.py).
Output: outputs/duplicates_effect.xlsx
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from ext_common import OUT, OUT_EVAL, load_isic_meta, rc  # noqa: E402

dup = pd.read_csv(os.path.join(OUT_EVAL, 'isic_phash_duplicates.csv'))
groups = [[x.strip() for x in s.split(',')] for s in dup.images]
X, y, names = rc.load_feats(rc.ISIC_FEATS, 'all')
Xtr, Xte, ytr, yte, ntr, nte = rc.isic_split(X, y, names)
split = {n: 'train' for n in ntr} | {n: 'hold-out' for n in nte}
fold = {}
for k, (_, vai) in enumerate(StratifiedKFold(n_splits=5, shuffle=True, random_state=rc.RS).split(Xtr, ytr), 1):
    for i in vai:
        fold[ntr[i]] = k

hold_drop = {n for g in groups if len({split[x] for x in g}) > 1 for n in g if split[n] == 'hold-out'}
cv_drop = {n for g in groups for n in g if n in fold and any(fold[m] != fold[n] for m in g if m in fold and m != n)}
meta = load_isic_meta().set_index('isic_id')
lid = meta['clinical.lesion_id'].reindex(names).dropna()
pid = meta['clinical.patient_id'].reindex(names).dropna()
tr_l, tr_p = set(lid.reindex(ntr).dropna()), set(pid.reindex(ntr).dropna())
hold_drop_id = {n for n in nte if (n in lid.index and lid[n] in tr_l) or (n in pid.index and pid[n] in tr_p)}
hp = pd.read_csv(os.path.join(OUT_EVAL, 'internal_holdout_probabilities.csv'))
oof = pd.read_csv(os.path.join(OUT_EVAL, 'internal_oof_probabilities.csv'))


def rep(df, label, model):
    m = rc.full_report(df.GT.values, df.prob_malignant.values, thr=0.5)
    return {'Model': model, 'Set': label, 'n': m['n'], 'Malignant / benign': f"{int(df.GT.sum())}/{int((1 - df.GT).sum())}",
            'ACC % (95% CI)': rc.fmt_ci(m['ACC'], m['ACC_CI']), 'Macro F1 % (95% CI)': rc.fmt_ci(m['MacroF1'], m['MacroF1_CI']),
            'ROC-AUC (95% CI)': rc.fmt_ci(m['AUC'], m['AUC_CI'], pct=False),
            'Sensitivity % (95% CI)': rc.fmt_ci(m['Sens'], m['Sens_CI']), 'Specificity % (95% CI)': rc.fmt_ci(m['Spec'], m['Spec_CI']),
            'TP/FN/FP/TN': f"{m['TP']}/{m['FN']}/{m['FP']}/{m['TN']}"}


res = []
for cfg, model in [('all', '30-feature ENS'), ('spatial', 'Spatial ENS')]:
    h = hp[(hp.Config == cfg) & (hp.Model == 'ENS')]
    o = oof[(oof.Config == cfg) & (oof.Model == 'ENS')]
    res += [rep(h, '(a) Hold-out, original (n=400)', model),
            rep(h[~h.NAME.isin(hold_drop)], '(b) Hold-out, pHash duplicates of training images removed', model),
            rep(h[~h.NAME.isin(hold_drop | hold_drop_id)], '(c) Hold-out, pHash duplicates + shared lesion/patient ID removed', model),
            rep(o, '(d) CV pooled out-of-fold, original (n=1600)', model),
            rep(o[~o.NAME.isin(cv_drop)], '(e) CV pooled out-of-fold, images with a duplicate in another fold removed', model)]
pd.DataFrame(res).to_excel(os.path.join(OUT, 'duplicates_effect.xlsx'), sheet_name='Table_S11', index=False)
