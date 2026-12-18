"""Deep reference models trained as in deep_models_train.py (same architectures, weights, image sets, augmentation,
hyperparameters, seeds, model selection and output files), with the training augmentation run in a parallel data loader
(NUM_WORKERS worker processes); the augmentation random stream therefore differs from deep_models_train.py
(Table S17, dagger). Runs whose probability file exists are skipped.
Usage: python deep_models_train_parallel.py [arch ...]
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

import deep_models_train as B  # noqa: E402
from ext_common import Tee  # noqa: E402

NUM_WORKERS = 6


class AugSet(torch.utils.data.Dataset):
    """Holds the uint8 256x256 RGB training images in memory (picklable for spawn); returns aug(image), label."""

    def __init__(self, imgs, y):
        self.imgs, self.y = imgs, torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        return B.aug(self.imgs[i]), self.y[i]


class EpochBatches(torch.utils.data.Sampler):
    """Batch sampler iterated in the main process: yields the micro-batches set for the current epoch."""

    def __init__(self):
        self.batches = []

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


def _worker_init(_):
    torch.set_num_threads(1)


def train_one(arch, seed, S, accum):
    tr_ids, ytr, tr_imgs = S['ISIC train']
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    i_fit, i_val = train_test_split(np.arange(len(ytr)), test_size=0.10, stratify=ytr, random_state=seed)
    net = B.build(arch)
    opt = torch.optim.AdamW(net.parameters(), lr=B.LR, weight_decay=B.WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=B.EPOCHS)
    scaler = torch.amp.GradScaler()
    lossf = nn.BCEWithLogitsLoss()
    best, best_state, best_ep, hist = -1, None, -1, []
    mb = B.BS // accum
    sampler = EpochBatches()
    loader = torch.utils.data.DataLoader(AugSet(tr_imgs[i_fit], ytr[i_fit]), batch_sampler=sampler, num_workers=NUM_WORKERS,
                                         persistent_workers=True, pin_memory=True, worker_init_fn=_worker_init,
                                         generator=torch.Generator().manual_seed(seed))
    for ep in range(B.EPOCHS):
        net.train()
        perm = np.random.permutation(len(i_fit))
        steps = [perm[s:s + B.BS] for s in range(0, len(perm), B.BS)]
        sampler.batches = [chunk[c:c + mb].tolist() for chunk in steps for c in range(0, len(chunk), mb)]
        it = iter(loader)
        losses = []
        for chunk in steps:
            opt.zero_grad()
            for c in range(0, len(chunk), mb):
                xb, yb = next(it)
                xb, yb = xb.to(B.DEV, non_blocking=True), yb.to(B.DEV, non_blocking=True)
                with torch.autocast(B.DEV):
                    loss = lossf(net(xb).squeeze(1), yb) * len(yb) / len(chunk)
                scaler.scale(loss).backward()
                losses.append(loss.item())
            scaler.step(opt)
            scaler.update()
        sched.step()
        v_auc = roc_auc_score(ytr[i_val], B.predict(net, tr_imgs[i_val]))
        tl = float(np.sum(losses) / max(1, len(steps)))
        hist.append((ep + 1, tl, v_auc))
        if not np.isfinite(tl):
            print(f'  NaN/inf training loss at epoch {ep + 1} ({arch}, seed {seed}) - reported, not tuned', flush=True)
        if v_auc > best:
            best, best_ep, best_state = v_auc, ep + 1, {k: v.detach().clone() for k, v in net.state_dict().items()}
    del loader
    net.load_state_dict(best_state)
    return net, i_val, best, best_ep, hist


if __name__ == '__main__':
    Tee(f'deep_models_train_parallel_{"_".join(sys.argv[1:]) or "all"}.log')
    print('torch', torch.__version__, '| GPU', torch.cuda.get_device_name(0), flush=True)
    os.makedirs(B.MODELS_DIR, exist_ok=True)
    os.makedirs(B.PROB_DIR, exist_ok=True)
    archs = sys.argv[1:] or list(B.ARCHS)
    cache = {}
    for arch in archs:
        unm = arch.endswith('_unmasked')
        todo = [s for s in B.SEEDS if not os.path.exists(os.path.join(B.PROB_DIR, f'{arch}_seed{s}.csv'))]
        if not todo:
            continue
        if unm not in cache:
            cache[unm] = B.load_sets(unm)
        S = cache[unm]
        for seed in todo:
            pf = os.path.join(B.PROB_DIR, f'{arch}_seed{seed}.csv')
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
            torch.save(net.state_dict(), os.path.join(B.MODELS_DIR, f'deep_{arch}_seed{seed}.pt'))
            tr_ids, ytr, tr_imgs = S['ISIC train']
            rows = [pd.DataFrame({'set': 'ISIC internal validation', 'id': np.array(tr_ids)[i_val], 'GT': ytr[i_val],
                                  'prob': B.predict(net, tr_imgs[i_val])})]
            for k, (ids, yy, imgs) in S.items():
                if k != 'ISIC train':
                    rows.append(pd.DataFrame({'set': k, 'id': ids, 'GT': yy, 'prob': B.predict(net, imgs)}))
            P = pd.concat(rows).assign(arch=arch, seed=seed, batch=B.BS // accum, accum=accum, best_epoch=best_ep, best_val_auc=best,
                                       trainer='deep_models_train_parallel', wall_time_s=round(time.time() - t0))
            P.to_csv(pf, index=False)
            pd.DataFrame(hist, columns=['epoch', 'train_loss', 'val_auc']).to_csv(os.path.join(B.PROB_DIR, f'{arch}_seed{seed}_history.csv'), index=False)
            print(f'{arch} seed {seed}: best val AUC {best:.4f} @ epoch {best_ep}, {time.time() - t0:.0f}s', flush=True)
            del net
            torch.cuda.empty_cache()
