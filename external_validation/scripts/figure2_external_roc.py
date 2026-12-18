"""Figure 2: ROC curves of the 30-feature ensemble (ENS) on (a) the ISIC hold-out set and STRH (dermatologist-defined and
MedSAM-2 masks), (b) HIBA (MedSAM-2 masks, primary set) and (c) PH2 (expert-defined and MedSAM-2 masks). Markers on the
ENS curves: default threshold 0.5 (open circle) and the thresholds for 95/90/80% specificity fixed on the ISIC
cross-validation out-of-fold probabilities (filled triangle / square / diamond), as in Table S15. In (b) and (c) also the
six fine-tuned deep networks (3-seed mean probability, deep_models_analysis.py) on the HIBA MedSAM-2 masks and the PH2
expert masks.
Output: outputs/Figure2_external_ROC.{png,pdf,tif} (300 dpi)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from ext_common import OUT, OUT_EVAL, rc, threshold_at_spec  # noqa: E402

L = pd.read_csv(os.path.join(OUT, 'external_per_image_all_datasets.csv'))
L = L[L.model == '30-feature ENS']
oof = pd.read_csv(os.path.join(OUT_EVAL, 'internal_oof_probabilities.csv'))
oof = oof[(oof.Config == 'all') & (oof.Model == 'ENS')]
hold = pd.read_csv(os.path.join(OUT_EVAL, 'internal_holdout_probabilities.csv'))
hold = hold[(hold.Config == 'all') & (hold.Model == 'ENS')]
TARGETS, MK = [0.95, 0.90, 0.80], ['^', 's', 'D']
THR = [threshold_at_spec(oof.GT, oof.prob_malignant, t) for t in TARGETS]
avg = pd.read_csv(os.path.join(OUT, 'deep_models_seedavg_probabilities.csv'))
DEEP = [('ResNet-34', '#00b894'), ('ResNet-50', '#f2a600'), ('DenseNet-121', '#ee7fac'), ('EfficientNet-B0', '#008a17'),
        ('ConvNeXt-Tiny', '#6a4ce2'), ('Swin-T', '#ec4647')]
REF, MED = 'Reference (dermatologist / expert)', 'MedSAM-2'

plt.rcParams.update({'font.family': 'Arial', 'font.size': 7.5, 'axes.linewidth': 0.6})
fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.45), dpi=300)


def ens_curve(ax, yy, pp, lab, col, ls, lw=1.8, fixed=True):
    f, t, _ = roc_curve(yy, pp)
    a, lo, hi = rc.auc_ci(yy, pp)
    ax.plot(f, t, color=col, ls=ls, lw=lw, label=f'{lab}, AUC {a:.3f} ({lo:.3f}-{hi:.3f})', zorder=4)
    m = rc.binary_metrics(yy, pp, thr=0.5)
    ax.plot(1 - m['Spec'], m['Sens'], 'o', ms=4.5, mfc='white', mec=col, mew=1.3, zorder=6)
    if fixed:
        for thr, mk in zip(THR, MK):
            m = rc.binary_metrics(yy, pp, thr=thr)
            ax.plot(1 - m['Spec'], m['Sens'], mk, ms=4, color=col, mec='white', mew=0.5, zorder=7)


def deep_curves(ax, ev):
    for name, col in DEEP:
        g = avg[(avg.model == name) & (avg.set == ev)]
        f, t, _ = roc_curve(g.GT, g.prob)
        ax.plot(f, t, color=col, lw=0.9, label=f'{name}, AUC {rc.auc_ci(g.GT.values, g.prob.values)[0]:.3f}', zorder=3)


def finish(ax, title, ylabel):
    ax.plot([0, 1], [0, 1], color='#bdbdbd', lw=0.6, zorder=0)
    ax.set_title(title, fontsize=7.5, loc='left')
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_aspect('equal')
    ax.set_xlabel('1 - specificity')
    ax.set_ylabel('Sensitivity' if ylabel else '')
    ax.grid(color='#ececec', lw=0.4)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='lower right', fontsize=5.0, frameon=False, handlelength=1.8, labelspacing=0.25, borderaxespad=0.2)


ax = axes[0]
ens_curve(ax, hold.GT.values, hold.prob_malignant.values, 'ISIC hold-out (n = 400)', '#9c9c9c', '-', lw=1.0, fixed=False)
s = L[L.dataset == 'STRH']
ens_curve(ax, s[s['mask'] == REF].GT.values, s[s['mask'] == REF].prob.values, 'STRH, dermatologist masks', '#257de0', '-')
ens_curve(ax, s[s['mask'] == MED].GT.values, s[s['mask'] == MED].prob.values, 'STRH, MedSAM-2 masks', '#f47230', '--')
n1 = int(s[s['mask'] == REF].GT.sum())
finish(ax, f'(a) ISIC hold-out and STRH\nSTRH n = 772 ({n1} mal. / {772 - n1} non-mal.)', True)

ax = axes[1]
h = L[L.dataset == 'HIBA']
ens_curve(ax, h.GT.values, h.prob.values, '30-feature ENS', '#f47230', '--')
deep_curves(ax, 'HIBA, MedSAM-2 masks (1 image/lesion)')
finish(ax, f'(b) HIBA, MedSAM-2 masks\nn = {len(h)} ({int(h.GT.sum())} mal. / {int((1 - h.GT).sum())} benign)', False)

ax = axes[2]
p = L[L.dataset == 'PH2']
ens_curve(ax, p[p['mask'] == REF].GT.values, p[p['mask'] == REF].prob.values, 'ENS, expert masks', '#257de0', '-')
ens_curve(ax, p[p['mask'] == MED].GT.values, p[p['mask'] == MED].prob.values, 'ENS, MedSAM-2 masks', '#f47230', '--')
deep_curves(ax, 'PH2, expert masks')
n1 = int(p[p['mask'] == REF].GT.sum())
finish(ax, f'(c) PH2 (deep networks: expert masks)\nn = 200 ({n1} melanoma / {200 - n1} nevi)', False)

h1 = [plt.Line2D([], [], ls='', marker='o', ms=4.5, mfc='white', mec='#666666', mew=1.3)] + \
     [plt.Line2D([], [], ls='', marker=m, ms=4, color='#666666') for m in MK]
fig.legend(h1, ['ENS at threshold 0.5'] + [f'ENS at ISIC-CV threshold for {int(100 * t)}% specificity' for t in TARGETS],
           loc='lower center', ncol=4, fontsize=6.0, frameon=False, handletextpad=0.3, columnspacing=1.2)
fig.tight_layout(w_pad=1.0, rect=(0, 0.05, 1, 1))
for ext in ['png', 'pdf', 'tif']:
    kw = {'pil_kwargs': {'compression': 'tiff_lzw'}} if ext == 'tif' else {}
    fig.savefig(os.path.join(OUT, f'Figure2_external_ROC.{ext}'), dpi=300, **kw)
