"""Shared settings and helpers of the evaluation scripts: data folders, classifiers, train/hold-out split, metrics and
95% confidence intervals."""
import os
import sys
import warnings
from functools import partial

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings('ignore')
try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'evaluation', 'outputs')
MODEL_DIR = os.path.join(ROOT, 'evaluation', 'models')
os.makedirs(OUT, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

ISIC_FEATS = os.path.join(ROOT, 'dataset_features')                     # ISIC development subset
PRIV_DERM = os.path.join(ROOT, 'private_dataset', 'dataset_features')    # STRH, dermatologist-defined masks
PRIV_MEDSAM = os.path.join(ROOT, 'private_dataset_features')             # STRH, MedSAM-2-generated masks
GT_XLSX = os.path.join(ROOT, 'private_dataset', 'GoruntuBilgileri_GT.xlsx')

RS = 42
MI_SEED = 0
K_SELECT = 30

CONFIGS = ['doku', 'hist', 'sekil', 'frekans', 'spatial', 'all']
USE_FS = {'doku': False, 'hist': False, 'sekil': False, 'frekans': False, 'spatial': False, 'all': True}
CONFIG_LABEL = {'doku': 'Texture', 'hist': 'Histogram', 'sekil': 'Shape', 'frekans': 'Frequency',
                'spatial': 'Spatial', 'all': 'All features + MI selection (30)'}
MODEL_LABEL = {'Decision Tree': 'DT', 'Random Forest': 'RF', 'AdaBoost': 'AdB', 'Gradient Boosting': 'GB',
               'LDA': 'LDA', 'QDA': 'QDA', 'LinSVC (L2)': 'LSVC', 'LogReg (L2)': 'LRL2', 'Ensemble (Voting)': 'ENS'}
REPORTED = list(MODEL_LABEL.values())

SUBTYPE_GROUPS = {   # diagnosis groups of the STRH dataset (Table 2)
    'Basal cell carcinoma': ['bcc'],
    'Melanoma variants': ['malign melanom', 'melanom', 'lentigo maligna'],
    'SCC & Bowen disease': ['scc', 'bowen'],
    'Merkel cell carcinoma': ['merkel hucreli karsinom'],
    'Melanocytic nevus': ['melonositik nevus', 'melanositik nevus', 'melonositik nevus+ seboreik keratoz',
                          'mukozal melanositik nevus', 'blue nevus', 'spitz nevus', 'displastik nevus', 'nevus  spilus'],
    'Seborrheic keratosis': ['seboreik keratoz', 'seboreik keratoz ??', 'liken planus benzeri keratoz', 'seboreik dermatit'],
    'Lentigo': ['lentigo'],
    'Vascular lesions': ['anjiom', 'anjiokeratom', 'hemanjiom', 'kavernoz hemanjiom', 'piyojenik granulom',
                         'piyojenik granulom,silindrom?'],
    'Actinic keratosis': ['aktinik keratoz', 'pigmente aktinik keratoz'],
    'Keratoacanthoma': ['keratoakantom'],
    'Other benign lesions': ['dermatofibrom', 'hidroadenom', 'triko epitelyoma', 'trikalemmal kist', 'ekrin poroma?'],
}
SUBTYPE_ORDER = list(SUBTYPE_GROUPS)


# ----------------------------------------------------------------------------- data
def load_feats(folder, ds):
    b = pd.read_excel(os.path.join(folder, f'{ds}_ben.xlsx'))
    m = pd.read_excel(os.path.join(folder, f'{ds}_mal.xlsx'))
    a = pd.concat([b, m], ignore_index=True)
    X = a.drop(columns=['GT', 'NAME'])
    return X, a['GT'].astype(int), a['NAME'].astype(str)


def isic_split(X, y, names):
    """Stratified 80/20 split into training and hold-out subsets."""
    Xtr, Xte, ytr, yte, ntr, nte = train_test_split(X, y, names, test_size=0.20, stratify=y, random_state=RS)
    return (Xtr.reset_index(drop=True), Xte.reset_index(drop=True), ytr.reset_index(drop=True),
            yte.reset_index(drop=True), ntr.reset_index(drop=True), nte.reset_index(drop=True))


def normalize_tur(x):
    import unicodedata
    if pd.isna(x):
        return x
    nfkd = unicodedata.normalize('NFKD', str(x))
    return ''.join(c for c in nfkd if not unicodedata.combining(c)).lower().strip()


def subtype_of(tur_norm):
    for g, lst in SUBTYPE_GROUPS.items():
        if tur_norm in lst:
            return g
    return 'Unassigned'


def load_gt():
    gt = pd.read_excel(GT_XLSX)
    cols = list(gt.columns)
    gt = gt.rename(columns={cols[0]: 'record_no', cols[1]: 'image', cols[4]: 'diagnosis_tr', cols[6]: 'GT'})
    gt = gt[['record_no', 'image', 'diagnosis_tr', 'GT']]
    gt['image'] = gt['image'].astype(str).str.strip()
    gt['subtype'] = gt['diagnosis_tr'].apply(normalize_tur).apply(lambda t: subtype_of(t) if isinstance(t, str) else 'Unassigned')
    return gt


# ----------------------------------------------------------------------------- models
def get_models():
    """Classifiers and hyperparameters (Table 6). LRL1 and LSVC-L1 are base learners of the ensemble only."""
    lda = LinearDiscriminantAnalysis()
    qda = QuadraticDiscriminantAnalysis(reg_param=0.01)
    l1 = LogisticRegression(penalty='l1', solver='liblinear', random_state=RS, max_iter=1500)
    l2 = LogisticRegression(penalty='l2', solver='lbfgs', random_state=RS, max_iter=1500)
    s1 = CalibratedClassifierCV(LinearSVC(penalty='l1', dual=False, max_iter=10000, random_state=RS), method='sigmoid')
    s2 = CalibratedClassifierCV(LinearSVC(penalty='l2', max_iter=10000, random_state=RS), method='sigmoid')
    ens = VotingClassifier([('lda', lda), ('lr_l1', l1), ('lr_l2', l2), ('linsvc_l1', s1), ('linsvc_l2', s2)], voting='soft')
    return {
        'Decision Tree': DecisionTreeClassifier(random_state=RS),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=RS),
        'AdaBoost': AdaBoostClassifier(random_state=RS),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=RS),
        'LDA': lda, 'QDA': qda, 'LinSVC (L2)': s2, 'LogReg (L2)': l2, 'Ensemble (Voting)': ens,
    }


def make_pipe(model, use_fs):
    steps = [('scaler', StandardScaler())]
    if use_fs:
        steps.append(('feature_selection', SelectKBest(score_func=partial(mutual_info_classif, random_state=MI_SEED), k=K_SELECT)))
    steps.append(('classifier', clone(model)))
    return Pipeline(steps)


# ----------------------------------------------------------------------------- metrics & CIs
def binary_metrics(y, prob, thr=0.5, pred=None):
    y = np.asarray(y).astype(int)
    prob = np.asarray(prob, dtype=float)
    if pred is None:
        pred = (prob >= thr).astype(int)
    pred = np.asarray(pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    try:
        auc = roc_auc_score(y, prob)
    except ValueError:
        auc = np.nan
    return dict(n=len(y), TP=int(tp), FN=int(fn), FP=int(fp), TN=int(tn),
                ACC=accuracy_score(y, pred), MacroF1=f1_score(y, pred, average='macro', zero_division=0),
                AUC=auc, MacroPrec=precision_score(y, pred, average='macro', zero_division=0),
                MacroRec=recall_score(y, pred, average='macro', zero_division=0),
                Sens=tp / (tp + fn) if tp + fn else np.nan, Spec=tn / (tn + fp) if tn + fp else np.nan,
                PPV=tp / (tp + fp) if tp + fp else np.nan, NPV=tn / (tn + fn) if tn + fn else np.nan)


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def _midrank(x):
    J = np.argsort(x, kind='mergesort')
    Z = x[J]
    N = len(x)
    T = np.zeros(N)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1)
        i = j
    out = np.empty(N)
    out[J] = T + 1
    return out


def delong(y, *probs):
    """Fast DeLong (Sun & Xu 2014). Returns aucs (k,), covariance (k,k)."""
    y = np.asarray(y).astype(int)
    order = np.argsort(-y, kind='mergesort')
    m = int(y.sum())
    preds = np.vstack([np.asarray(p, dtype=float)[order] for p in probs])
    n = preds.shape[1] - m
    k = preds.shape[0]
    tx, ty, tz = np.empty((k, m)), np.empty((k, n)), np.empty((k, m + n))
    for r in range(k):
        tx[r] = _midrank(preds[r, :m])
        ty[r] = _midrank(preds[r, m:])
        tz[r] = _midrank(preds[r])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return aucs, cov


def auc_ci(y, prob):
    aucs, cov = delong(y, prob)
    se = np.sqrt(cov[0, 0])
    return aucs[0], max(0.0, aucs[0] - 1.96 * se), min(1.0, aucs[0] + 1.96 * se)


def delong_paired_p(y, p1, p2):
    aucs, cov = delong(y, p1, p2)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else np.nan
    return aucs[0], aucs[1], 2 * stats.norm.sf(abs(z))


def bootstrap_ci(y, prob, pred=None, n_boot=2000, seed=RS, keys=('ACC', 'MacroF1')):
    """Stratified (by class) bootstrap."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    prob = np.asarray(prob, dtype=float)
    pred = (prob >= 0.5).astype(int) if pred is None else np.asarray(pred).astype(int)
    vals = {k: [] for k in keys}
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        m = binary_metrics(y[idx], prob[idx], pred=pred[idx])
        for k in keys:
            vals[k].append(m[k])
    return {k: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)) for k, v in vals.items()}


def full_report(y, prob, thr=0.5, pred=None):
    """Point estimates and 95% CIs: Wilson (sensitivity, specificity, PPV, NPV; accuracy in ACC_CI_Wilson),
    DeLong (AUC), stratified bootstrap (accuracy in ACC_CI, macro F1)."""
    m = binary_metrics(y, prob, thr=thr, pred=pred)
    pos, neg = m['TP'] + m['FN'], m['TN'] + m['FP']
    m['Sens_CI'] = wilson(m['TP'], pos)
    m['Spec_CI'] = wilson(m['TN'], neg)
    m['PPV_CI'] = wilson(m['TP'], m['TP'] + m['FP'])
    m['NPV_CI'] = wilson(m['TN'], m['TN'] + m['FN'])
    m['ACC_CI_Wilson'] = wilson(m['TP'] + m['TN'], m['n'])
    _, lo, hi = auc_ci(y, prob)
    m['AUC_CI'] = (lo, hi)
    bs = bootstrap_ci(y, prob, pred=pred if pred is not None else (np.asarray(prob) >= thr).astype(int))
    for k, v in bs.items():
        m[f'{k}_CI'] = v
    return m


def fmt_ci(v, ci, pct=True, nd=1):
    if pct:
        return f'{100 * v:.{nd}f} ({100 * ci[0]:.{nd}f}-{100 * ci[1]:.{nd}f})'
    return f'{v:.3f} ({ci[0]:.3f}-{ci[1]:.3f})'
