"""Shared paths and helpers of the external-validation scripts; the helpers of evaluation/eval_common.py are imported.
Results are written to external_validation/outputs and console logs to external_validation/logs."""
import os
import sys
from decimal import ROUND_HALF_UP, Decimal

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
ROOT = os.path.dirname(BASE)
EVAL_DIR = os.path.join(ROOT, 'evaluation')
if EVAL_DIR not in sys.path:
    sys.path.insert(0, EVAL_DIR)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

import eval_common as rc  # noqa: E402

OUT_EVAL = os.path.join(EVAL_DIR, 'outputs')
OUT = os.path.join(BASE, 'outputs')
LOGS = os.path.join(BASE, 'logs')
os.makedirs(OUT, exist_ok=True)
os.makedirs(LOGS, exist_ok=True)

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass
pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 40)
pd.set_option('display.max_colwidth', 80)

# ISIC 'clinical.diagnosis_3' -> subtype groups of the tables
ISIC_GROUP = {
    'Melanoma, NOS': 'Melanoma', 'Melanoma Invasive': 'Melanoma', 'Melanoma in situ': 'Melanoma',
    'Melanoma metastasis': 'Melanoma',
    'Basal cell carcinoma': 'Basal cell carcinoma',
    'Squamous cell carcinoma, NOS': 'SCC (incl. in situ / Bowen)', 'Squamous cell carcinoma in situ': 'SCC (incl. in situ / Bowen)',
    'Squamous cell carcinoma, Invasive': 'SCC (incl. in situ / Bowen)',
    'Collision - At least one malignant proliferation': 'Collision (>=1 malignant)',
    'Nevus': 'Melanocytic nevus', 'Seborrheic keratosis': 'Seborrheic keratosis',
    'Lentigo NOS': 'Lentigo', 'Solar lentigo': 'Lentigo', 'Lentigo simplex': 'Lentigo',
    'Hemangioma': 'Vascular lesions', 'Dermatofibroma': 'Other benign lesions', 'Scar': 'Other benign lesions',
    'Benign': 'Benign, NOS', 'Collision - Only benign proliferations': 'Other benign lesions',
    'Lichen planus like keratosis': 'Seborrheic keratosis',
}
# STRH subtype groups (eval_common.SUBTYPE_GROUPS) -> the same names
STRH_GROUP = {'Basal cell carcinoma': 'Basal cell carcinoma', 'Melanoma variants': 'Melanoma',
              'SCC & Bowen disease': 'SCC (incl. in situ / Bowen)', 'Merkel cell carcinoma': 'Merkel cell carcinoma'}


class Tee:
    """Mirror stdout to a log file in external_validation/logs."""

    def __init__(self, name):
        self.f = open(os.path.join(LOGS, name), 'w', encoding='utf-8')
        self.o = sys.stdout
        sys.stdout = self

    def write(self, s):
        self.o.write(s)
        self.f.write(s)

    def flush(self):
        self.o.flush()
        self.f.flush()


def development_ids():
    """isic_id of the 2000 ISIC development images."""
    return set(rc.load_feats(rc.ISIC_FEATS, 'all')[2])


def load_isic_meta():
    m = pd.read_json(os.path.join(OUT_EVAL, 'isic_metadata_raw.jsonl'), lines=True).drop_duplicates('isic_id')
    m['dx'] = m['clinical.diagnosis_3'].fillna(m['clinical.diagnosis_2']).fillna(m['clinical.diagnosis_1'])
    m['dx_group'] = m['dx'].map(ISIC_GROUP).fillna(m['dx'])
    return m


def threshold_at_spec(y, p, target_spec):
    """Lowest threshold t (p >= t -> malignant) with specificity >= target, i.e. the maximum-sensitivity operating
    point subject to specificity >= target."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    fpr, tpr, thr = roc_curve(y, p, drop_intermediate=False)
    ok = np.where(1 - fpr >= target_spec - 1e-12)[0]
    best = ok[np.argmax(tpr[ok])]
    t = thr[best]
    return float(min(t, 1.0 + 1e-9)) if np.isfinite(t) else float(p.max() + 1e-9)


def op_point(y, p, t):
    m = rc.binary_metrics(y, p, thr=t)
    m['Sens_CI'] = rc.wilson(m['TP'], m['TP'] + m['FN'])
    m['Spec_CI'] = rc.wilson(m['TN'], m['TN'] + m['FP'])
    return m


def pct_ci(v, ci, nd=1):
    return f'{100 * v:.{nd}f} ({100 * ci[0]:.{nd}f}-{100 * ci[1]:.{nd}f})'


def fmt_p(p):
    """p as reported in the tables: rounded to 4 decimals, then to 3 (p < 0.1) or 2 decimals."""
    if p < 0.001:
        return '< 0.001'
    d = Decimal(f'{p:.4f}')
    return str(d.quantize(Decimal('0.001') if d < Decimal('0.1') else Decimal('0.01'), ROUND_HALF_UP))
