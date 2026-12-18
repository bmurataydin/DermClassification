"""Deep reference models; analysis protocol specified before training.
Common training budget (no per-architecture tuning):
  ISIC 1,600/400 split (eval_common.isic_split); internal validation = 10% of the training images, class-stratified,
  random_state = seed (n=160); input = the same pre-processed masked 256x256 lesion images, Resize/RandomResizedCrop to
  224; the same augmentation for all networks (`aug`); 25 epochs; AdamW lr 1e-4, wd 1e-4; cosine annealing (T_max=25); batch 32
  (on CUDA OOM: 16 + gradient accumulation 2 = effective 32); AMP; BCE loss on a single logit; best epoch = highest
  internal-validation AUC. External sets are never used for any choice.
Architectures (torchvision official ImageNet weights, IMAGENET1K_V1 for every network): ResNet-34, ResNet-50,
DenseNet-121, EfficientNet-B0, ConvNeXt-Tiny, Swin-T. Seeds 42, 43, 44.
Secondary arm (specified before training): ResNet-34 on UNMASKED images (same pre-processing - remove_hair + 256x256 - without the
mask step), trained and evaluated on unmasked ISIC / STRH / HIBA / PH2 images.
Saves for every run: best weights (external_validation/models/deep_<arch>_seed<s>.pt) and per-image probabilities of the
internal-validation, ISIC hold-out and all external images (external_validation/outputs/deep_probs/<arch>_seed<s>.csv).
Resumable: a run whose probability file exists is skipped. Usage: python deep_models_train.py [arch ...]
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(1, ROOT)
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from torchvision import models  # noqa: E402
from torchvision.transforms import v2 as T  # noqa: E402

from ext_common import OUT, BASE, Tee, rc  # noqa: E402

DEV = 'cuda'
EPOCHS, BS, LR, WD = 25, 32, 1e-4, 1e-4
SEEDS = [42, 43, 44]
MODELS_DIR = os.path.join(BASE, 'models')
PROB_DIR = os.path.join(OUT, 'deep_probs')
EXT = os.path.join(ROOT, 'external_public')
ARCHS = {
    'resnet34': lambda: models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1),
    'resnet50': lambda: models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1),
    'densenet121': lambda: models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1),
    'efficientnet_b0': lambda: models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1),
    'convnext_tiny': lambda: models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1),
    'swin_t': lambda: models.swin_t(weights=models.Swin_T_Weights.IMAGENET1K_V1),
}
ARCHS['resnet34_unmasked'] = ARCHS['resnet34']


def build(arch):
    net = ARCHS[arch]()
    if arch.startswith('resnet'):
        net.fc = nn.Linear(net.fc.in_features, 1)
    elif arch == 'densenet121':
        net.classifier = nn.Linear(net.classifier.in_features, 1)
    elif arch == 'efficientnet_b0':
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, 1)
    elif arch == 'convnext_tiny':
        net.classifier[2] = nn.Linear(net.classifier[2].in_features, 1)
    elif arch == 'swin_t':
        net.head = nn.Linear(net.head.in_features, 1)
    return net.to(DEV)


def read_rgb(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def find(folder, key, exts=('.jpg', '.JPG', '.png', '.bmp')):
    for e in exts:
        for k in (key, key.lower(), key.upper()):
            p = os.path.join(folder, k + e)
            if os.path.exists(p):
                return p
    return None


def unmasked_dir(ds):
    return os.path.join(BASE, 'derived', 'unmasked', ds) if ds in ('isic', 'strh') else os.path.join(EXT, ds.upper(), 'derived', 'unmasked')


def make_unmasked(items, ds):
    """remove_hair (same as preprocess.py) WITHOUT the mask step -> 256x256 .jpg."""
    from remove_hair import remove_hair
    out = unmasked_dir(ds)
    os.makedirs(out, exist_ok=True)
    for key, src in items:
        dst = os.path.join(out, f'{key}.jpg')
        if not os.path.exists(dst):
            cv2.imwrite(dst, remove_hair(cv2.imread(src, cv2.IMREAD_COLOR)))
    return out


def load_sets(unmasked):
    X, y, names = rc.load_feats(rc.ISIC_FEATS, 'all')
    Xtr, Xte, ytr, yte, ntr, nte = rc.isic_split(X, y, names)
    cls = {0: 'benign', 1: 'malignant'}
    pi = pd.read_csv(os.path.join(rc.OUT, 'external_per_image_predictions_final_models.csv')).drop_duplicates('key')
    hib = pd.read_csv(os.path.join(OUT, 'HIBA_eligibility.csv'))
    ph2 = pd.read_csv(os.path.join(OUT, 'PH2_eligibility_and_masks.csv'))
    S = {}
    if not unmasked:
        S['ISIC train'] = (list(ntr), ytr.values, [os.path.join(ROOT, 'dataset_preprocessed', cls[c], f'{n}.jpg') for n, c in zip(ntr, ytr)])
        S['ISIC hold-out'] = (list(nte), yte.values, [os.path.join(ROOT, 'dataset_preprocessed', cls[c], f'{n}.jpg') for n, c in zip(nte, yte)])
        S['STRH dermatologist masks'] = (list(pi.key), pi.GT.values, [find(os.path.join(ROOT, 'private_dataset', 'dataset_preprocessed', cls[c]), k)
                                                                      for k, c in zip(pi.key, pi.GT)])
        S['STRH MedSAM-2 masks'] = (list(pi.key), pi.GT.values, [find(os.path.join(ROOT, 'private_dataset_preprocessed', cls[c]), k) for k, c in zip(pi.key, pi.GT)])
        S['HIBA MedSAM-2 masks'] = (list(hib.isic_id), hib.GT.values, [os.path.join(EXT, 'HIBA', 'derived', 'preprocessed_medsam2', f'{i}.jpg') for i in hib.isic_id])
        S['PH2 expert masks'] = (list(ph2.image), ph2.GT.values, [os.path.join(EXT, 'PH2', 'derived', 'preprocessed_expert', f'{i}.jpg') for i in ph2.image])
        S['PH2 MedSAM-2 masks'] = (list(ph2.image), ph2.GT.values, [os.path.join(EXT, 'PH2', 'derived', 'preprocessed_medsam2', f'{i}.jpg') for i in ph2.image])
    else:
        src = {'isic': [(n, os.path.join(ROOT, 'dataset', cls[c], f'{n}.jpg')) for n, c in zip(list(ntr) + list(nte), list(ytr) + list(yte))],
               'strh': [(k, find(os.path.join(ROOT, 'private_dataset', cls[c]), k)) for k, c in zip(pi.key, pi.GT)],
               'hiba': list(zip(hib.isic_id, hib.path)), 'ph2': list(zip(ph2.image, ph2.img_path))}
        d ={ds: make_unmasked(it, ds) for ds, it in src.items()}
        S['ISIC train'] = (list(ntr), ytr.values, [os.path.join(d['isic'], f'{n}.jpg') for n in ntr])
        S['ISIC hold-out'] = (list(nte), yte.values, [os.path.join(d['isic'], f'{n}.jpg') for n in nte])
        S['STRH unmasked'] = (list(pi.key), pi.GT.values, [os.path.join(d['strh'], f'{k}.jpg') for k in pi.key])
        S['HIBA unmasked'] = (list(hib.isic_id), hib.GT.values, [os.path.join(d['hiba'], f'{i}.jpg') for i in hib.isic_id])
        S['PH2 unmasked'] = (list(ph2.image), ph2.GT.values, [os.path.join(d['ph2'], f'{i}.jpg') for i in ph2.image])
    bad = {k: sum(p is None for p in v[2]) for k, v in S.items()}
    assert not any(bad.values()), bad
    return {k: (ids, yy, np.stack([read_rgb(p) for p in paths])) for k, (ids, yy, paths) in S.items()}


MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
aug = T.Compose([T.ToImage(), T.RandomResizedCrop(224, scale=(0.8, 1.0), antialias=True), T.RandomHorizontalFlip(),
                 T.RandomVerticalFlip(), T.RandomApply([T.RandomRotation(180)], p=0.5),
                 T.ColorJitter(0.1, 0.1, 0.1, 0.02), T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])
plain = T.Compose([T.ToImage(), T.Resize(224, antialias=True), T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])


@torch.no_grad()
def predict(net, imgs, bs=64):
    net.eval()
    out = []
    for i in range(0, len(imgs), bs):
        xb = torch.stack([plain(im) for im in imgs[i:i + bs]]).to(DEV)
        with torch.autocast(DEV):
            out.append(torch.sigmoid(net(xb).float().squeeze(1)).cpu().numpy())
    return np.concatenate(out)


def train_one(arch, seed, S, accum):
    tr_ids, ytr, tr_imgs = S['ISIC train']
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    i_fit, i_val = train_test_split(np.arange(len(ytr)), test_size=0.10, stratify=ytr, random_state=seed)
    net = build(arch)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.amp.GradScaler()
    lossf = nn.BCEWithLogitsLoss()
    best, best_state, best_ep, hist = -1, None, -1, []
    yfit = torch.tensor(ytr[i_fit], dtype=torch.float32)
    mb = BS // accum
    for ep in range(EPOCHS):
        net.train()
        perm = np.random.permutation(len(i_fit))
        losses = []
        for s in range(0, len(perm), BS):
            opt.zero_grad()
            chunk = perm[s:s + BS]
            for c in range(0, len(chunk), mb):
                sub = chunk[c:c + mb]
                xb = torch.stack([aug(im) for im in tr_imgs[i_fit[sub]]]).to(DEV)
                yb = yfit[sub].to(DEV)
                with torch.autocast(DEV):
                    loss = lossf(net(xb).squeeze(1), yb) * len(sub) / len(chunk)
                scaler.scale(loss).backward()
                losses.append(loss.item())
            scaler.step(opt)
            scaler.update()
        sched.step()
        v_auc = roc_auc_score(ytr[i_val], predict(net, tr_imgs[i_val]))
        tl = float(np.sum(losses) / max(1, int(np.ceil(len(perm) / BS))))
        hist.append((ep + 1, tl, v_auc))
        if not np.isfinite(tl):
            print(f'  NaN/inf training loss at epoch {ep + 1} ({arch}, seed {seed}) - reported, not tuned', flush=True)
        if v_auc > best:
            best, best_ep, best_state = v_auc, ep + 1, {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net, i_val, best, best_ep, hist


if __name__ == '__main__':
    Tee(f'deep_models_train_{"_".join(sys.argv[1:]) or "all"}.log')
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(PROB_DIR, exist_ok=True)
    print('torch', torch.__version__, '| GPU', torch.cuda.get_device_name(0), flush=True)
    archs = sys.argv[1:] or list(ARCHS)
    cache = {}
    for arch in archs:
        unm = arch.endswith('_unmasked')
        if unm not in cache:
            cache[unm] = load_sets(unm)
        S = cache[unm]
        for seed in SEEDS:
            pf = os.path.join(PROB_DIR, f'{arch}_seed{seed}.csv')
            if os.path.exists(pf):
                continue
            t0 = time.time()
            accum = 1
            while True:
                try:
                    net, i_val, best, best_ep, hist = train_one(arch, seed, S, accum)
                    break
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if accum == 2:
                        raise
                    accum = 2
                    print(f'  {arch} seed {seed}: CUDA OOM at batch 32 -> batch 16 x accumulation 2 (effective 32)', flush=True)
            torch.save(net.state_dict(), os.path.join(MODELS_DIR, f'deep_{arch}_seed{seed}.pt'))
            rows = []
            tr_ids, ytr, tr_imgs = S['ISIC train']
            rows.append(pd.DataFrame({'set': 'ISIC internal validation', 'id': np.array(tr_ids)[i_val], 'GT': ytr[i_val],
                                      'prob': predict(net, tr_imgs[i_val])}))
            for k, (ids, yy, imgs) in S.items():
                if k != 'ISIC train':
                    rows.append(pd.DataFrame({'set': k, 'id': ids, 'GT': yy, 'prob': predict(net, imgs)}))
            P = pd.concat(rows).assign(arch=arch, seed=seed, batch=BS // accum, accum=accum, best_epoch=best_ep, best_val_auc=best,
                                       trainer='deep_models_train', wall_time_s=round(time.time() - t0))
            P.to_csv(pf, index=False)
            pd.DataFrame(hist, columns=['epoch', 'train_loss', 'val_auc']).to_csv(os.path.join(PROB_DIR, f'{arch}_seed{seed}_history.csv'), index=False)
            print(f'{arch} seed {seed}: best val AUC {best:.4f} @ epoch {best_ep}, {time.time() - t0:.0f}s', flush=True)
            del net
            torch.cuda.empty_cache()
