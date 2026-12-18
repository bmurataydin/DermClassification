"""Per-image computation time of each pipeline stage on 50 randomly selected STRH images (the first one is a warm-up
run and excluded), MedSAM-2 on the CPU, and model sizes (Supplementary Table S9)."""
import os
import pickle
import platform
import random
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'evaluation'))
from eval_common import MODEL_DIR, OUT  # noqa: E402
import auto_segment as aseg  # noqa: E402
from remove_hair import remove_hair  # noqa: E402
from feature_extract import preprocess_image  # noqa: E402
from matlab2python.ozellik_cikarma import feat_ext_doku, feat_ext_hist, feat_ext_shape, feat_ext_freq  # noqa: E402


def cpu_name():
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as k:
            return f"{winreg.QueryValueEx(k, 'ProcessorNameString')[0].strip()} ({winreg.QueryValueEx(k, '~MHz')[0] / 1000:.2f} GHz)"
    except OSError:
        return platform.processor()


random.seed(42)
aseg.add_library_path()
predictor = aseg.load_model()
with open(os.path.join(MODEL_DIR, 'all__ENS.pkl'), 'rb') as f:
    ens = pickle.load(f)
files = []
for cls in ['benign', 'malignant']:
    files += [os.path.join(ROOT, 'private_dataset', cls, f) for f in sorted(os.listdir(os.path.join(ROOT, 'private_dataset', cls)))]
files = random.sample(files, 50)
tmp = os.path.join(OUT, '_tmp_timing.png')
times = {k: [] for k in ['hair_removal', 'medsam2_gpu', 'masking', 'feature_extraction', 'classification']}
cuda = torch.cuda.is_available()
for fp in files:
    img = cv2.imread(fp)
    t = time.perf_counter(); hf = remove_hair(img); times['hair_removal'].append(time.perf_counter() - t)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if cuda:
        torch.cuda.synchronize()
    t = time.perf_counter(); m, _ = aseg.segment(rgb, predictor)
    if cuda:
        torch.cuda.synchronize()
    times['medsam2_gpu'].append(time.perf_counter() - t)
    t = time.perf_counter()
    m256 = cv2.resize(m.astype(np.uint8) * 255, (256, 256), interpolation=cv2.INTER_NEAREST)
    masked = cv2.bitwise_and(hf, hf, mask=m256)
    times['masking'].append(time.perf_counter() - t)
    cv2.imwrite(tmp, masked)
    t = time.perf_counter()
    p = preprocess_image(tmp)
    feats = pd.concat([feat_ext_doku(p), feat_ext_hist(p), feat_ext_shape(p), feat_ext_freq(p)], axis=1)
    times['feature_extraction'].append(time.perf_counter() - t)
    t = time.perf_counter(); ens.predict_proba(feats[ens.feature_names_in_]); times['classification'].append(time.perf_counter() - t)
os.remove(tmp)

predictor.model.to('cpu')
try:
    predictor.device = torch.device('cpu')
except AttributeError:
    pass
cpu_t = []
for fp in files[:10]:
    rgb = cv2.cvtColor(cv2.imread(fp), cv2.COLOR_BGR2RGB)
    t = time.perf_counter()
    aseg.segment(rgb, predictor)
    cpu_t.append(time.perf_counter() - t)
times['medsam2_cpu'] = cpu_t

rows = []
for k, v in times.items():
    v = np.array(v[1:]) * 1000
    rows.append({'Stage': k, 'Mean (ms/image)': round(v.mean(), 1), 'SD': round(v.std(), 1), 'Median': round(np.median(v), 1)})
ens_coef = 0
for est in ens.named_steps['classifier'].estimators_:
    for attr in ['coef_', 'intercept_']:
        if hasattr(est, attr):
            ens_coef += np.size(getattr(est, attr))
    if hasattr(est, 'calibrated_classifiers_'):
        for cc in est.calibrated_classifiers_:
            ens_coef += np.size(cc.estimator.coef_) + np.size(cc.estimator.intercept_) + 2
items = pd.DataFrame([
    ('CPU', cpu_name()), ('GPU', torch.cuda.get_device_name(0) if cuda else 'none'),
    ('Python', platform.python_version()), ('PyTorch', torch.__version__),
    ('MedSAM-2 parameters', f'{sum(p.numel() for p in predictor.model.parameters()) / 1e6:.1f} M'),
    ('Final ensemble learned parameters (approx.)', ens_coef),
    ('MedSAM-2 config / checkpoint', f'{aseg.MODEL_CONFIG} / {os.path.basename(aseg.CHECKPOINT)}'),
], columns=['Item', 'Value'])
with pd.ExcelWriter(os.path.join(OUT, 'runtime_analysis.xlsx')) as w:
    pd.DataFrame(rows).to_excel(w, sheet_name='Table_S9_time', index=False)
    items.to_excel(w, sheet_name='Table_S9_items', index=False)
