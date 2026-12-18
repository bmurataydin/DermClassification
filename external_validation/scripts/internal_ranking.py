"""Table 7: classifier with the highest ISIC hold-out accuracy per feature configuration (from the Tables S2-S7 sheet of
evaluation/outputs/internal_validation.xlsx), and the paired DeLong test of the hold-out ROC-AUCs of texture LRL2 and
spatial ENS (Section 3).
Output: outputs/internal_ranking.xlsx
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd  # noqa: E402

from ext_common import OUT, OUT_EVAL, rc  # noqa: E402

t = pd.read_excel(os.path.join(OUT_EVAL, 'internal_validation.xlsx'), sheet_name='Tables_S2-S7')
best = t.loc[t.groupby('Feature configuration', sort=False)['Hold-out ACC'].idxmax(),
             ['Feature configuration', 'Model', 'Hold-out ACC', 'Hold-out Macro F1', 'Hold-out ROC-AUC']].round(4)
hp = pd.read_csv(os.path.join(OUT_EVAL, 'internal_holdout_probabilities.csv'))
a = hp[(hp.Config == 'doku') & (hp.Model == 'LRL2')].set_index('NAME')
b = hp[(hp.Config == 'spatial') & (hp.Model == 'ENS')].set_index('NAME').loc[a.index]
auc1, auc2, p = rc.delong_paired_p(a.GT.values, a.prob_malignant.values, b.prob_malignant.values)
with pd.ExcelWriter(os.path.join(OUT, 'internal_ranking.xlsx')) as w:
    best.to_excel(w, sheet_name='Table_7', index=False)
    pd.DataFrame([{'Comparison (ISIC hold-out, n = 400)': 'Texture LRL2 vs spatial ENS', 'ROC-AUC texture LRL2': round(auc1, 4),
                   'ROC-AUC spatial ENS': round(auc2, 4), 'DeLong p': round(p, 2)}]).to_excel(w, sheet_name='DeLong_texture_vs_spatial', index=False)
