"""Pre-processing and handcrafted features of the PH2 images (hiba_preprocess_features.run) for two mask arms:
  expert  = PH2 expert lesion mask (<IMD>_lesion.bmp)
  medsam2 = MedSAM-2 mask of ph2_prepare.py (.jpg, like the ISIC and HIBA MedSAM-2 masks)
The PH2 originals are .bmp; the masked 256 x 256 image is written as .jpg like all pre-processed inputs of the pipeline.
Output: external_public/PH2/derived/{preprocessed_<arm>, features/<configuration>_ph2_<arm>.csv}
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(1, ROOT)
import pandas as pd  # noqa: E402

from hiba_preprocess_features import build, run  # noqa: E402

DER = os.path.join(ROOT, 'external_public', 'PH2', 'derived')

if __name__ == '__main__':
    from ext_common import OUT  # noqa: E402
    d = pd.read_csv(os.path.join(OUT, 'PH2_eligibility_and_masks.csv'))
    os.makedirs(os.path.join(DER, 'features'), exist_ok=True)
    for arm in ['expert', 'medsam2']:
        pre = os.path.join(DER, f'preprocessed_{arm}')
        os.makedirs(pre, exist_ok=True)
        args = [(r.img_path, r.expert_mask if arm == 'expert' else os.path.join(DER, 'medsam2_masks', f'{r.image}.jpg'),
                 os.path.join(pre, f'{r.image}.jpg'), r.image, int(r.GT)) for r in d.itertuples()]
        with ProcessPoolExecutor(max(1, os.cpu_count() - 2)) as ex:
            res = [x for x in ex.map(run, args, chunksize=2) if x is not None]
        allf, spatial = build(res)
        allf.to_csv(os.path.join(DER, 'features', f'all_ph2_{arm}.csv'), index=False)
        spatial.to_csv(os.path.join(DER, 'features', f'spatial_ph2_{arm}.csv'), index=False)
