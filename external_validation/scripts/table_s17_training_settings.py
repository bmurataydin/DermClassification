"""Table S17: training settings of the deep reference models, from deep_models_train.py / deep_models_train_parallel.py,
the wall times of the runs (sheet training of deep_models_results.xlsx) and the parameter counts of the torchvision
models with the single-logit head.
Output: outputs/Table_S17_deep_training_settings.xlsx
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import deep_models_train as B  # noqa: E402
import deep_models_train_parallel as BB  # noqa: E402
from ext_common import OUT  # noqa: E402

tr = pd.read_excel(os.path.join(OUT, 'deep_models_results.xlsx'), sheet_name='training')
NAME = {'resnet34': 'ResNet-34', 'resnet50': 'ResNet-50', 'densenet121': 'DenseNet-121', 'efficientnet_b0': 'EfficientNet-B0',
        'convnext_tiny': 'ConvNeXt-Tiny', 'swin_t': 'Swin-T', 'resnet34_unmasked': 'ResNet-34 (unmasked images)'}
B.DEV = 'cpu'
par, times = [], []
for a, nm in NAME.items():
    t = tr[tr.Model == nm]
    dag = '†' if (t.Trainer == 'deep_models_train_parallel').any() else ''
    times.append(f'{"unmasked ResNet-34" if a.endswith("_unmasked") else nm} {t["Wall time (s)"].mean() / 60:.1f} min{dag}')
    if not a.endswith('_unmasked'):
        par.append(f'{nm} {sum(p.numel() for p in B.build(a).parameters()) / 1e6:.1f} M')
rows = [
    ('Pretrained weights', 'ImageNet-1k, official torchvision weights (IMAGENET1K_V1) for every architecture; classification head replaced by a single-logit linear layer'),
    ('Input', 'the same pre-processed, masked 256 × 256 lesion images as the handcrafted pipeline (hair removal + lesion mask), resized to 224 × 224; ImageNet mean/SD normalization. '
              'Secondary arm, specified in the analysis protocol before training: ResNet-34 on unmasked images (same pre-processing without the mask step)'),
    ('Split', 'the same ISIC split as the handcrafted models (1600 training / 400 hold-out); 10% of the training images (n = 160, 80 malignant / 80 benign; class-stratified, '
              'random state = seed) as internal validation; external datasets never used for any choice'),
    ('Epochs', f'{B.EPOCHS} (no early stopping)'),
    ('Optimizer, learning rate, weight decay', f'AdamW, {B.LR:g}, {B.WD:g}'),
    ('Schedule', f'cosine annealing over {B.EPOCHS} epochs (T_max = {B.EPOCHS}); mixed precision (AMP)'),
    ('Batch size', f'{B.BS} (fallback 16 with gradient accumulation 2 on GPU memory error; not needed in any run)'),
    ('Loss', 'binary cross-entropy on a single logit'),
    ('Augmentation', 'random resized crop to 224 (scale 0.8-1.0), horizontal and vertical flips, random rotation up to 180° (p = 0.5), '
                     'color jitter (brightness, contrast, saturation 0.1; hue 0.02)'),
    ('Fine-tuned layers', 'all layers (full fine-tuning)'),
    ('Model selection', 'epoch with the highest internal-validation ROC-AUC'),
    ('Seeds', '42, 43, 44 for every architecture (3 runs each; 21 runs in total)'),
    ('Hardware and time', f'one NVIDIA GeForce RTX 3060 Laptop GPU (6 GB), PyTorch {torch.__version__}; mean wall time per run '
                          f'(training + prediction of all evaluation sets): {"; ".join(times)}; total {tr["Wall time (s)"].sum() / 3600:.1f} h '
                          f'for {len(tr)} runs. † Runs (all or some seeds) used a parallel data loader ({BB.NUM_WORKERS} worker processes) for the '
                          'same augmentation; transformations and hyperparameters were identical.'),
    ('Parameters per architecture', '; '.join(par)),
]
pd.DataFrame(rows, columns=['Setting', 'Value']).to_excel(os.path.join(OUT, 'Table_S17_deep_training_settings.xlsx'), sheet_name='Table_S17', index=False)
