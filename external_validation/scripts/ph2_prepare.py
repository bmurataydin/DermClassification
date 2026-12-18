"""PH2: labels, eligibility flow, perceptual-hash overlap with the ISIC pool, MedSAM-2 masks, and agreement of the
MedSAM-2 masks with the expert lesion masks (Table S13, Table S19).
PH2 was obtained from a public mirror of the dataset (external_public/PH2/raw/PH2Dataset).

Labels (PH2_dataset.txt, 'Clinical Diagnosis'): 0 common nevus, 1 atypical nevus -> benign (GT 0); 2 melanoma -> GT 1.
Eligibility (as for HIBA):
  P0 all lesion folders
  P1 diagnosis label present (0, 1 or 2)
  P2 dermoscopic image and expert lesion mask present, decodable and of the same size
  P3 not identical (pHash 16 x 16, Hamming distance 0) to an image of the ISIC pool
  P4 within-PH2 identical duplicates removed (the lowest IMD number is kept); PH2 has one image per lesion.
MedSAM-2: settings of auto_segment.py. Agreement with the expert mask: Dice and IoU at full resolution.
Output: external_public/PH2/derived/medsam2_masks/*.jpg, outputs/PH2_eligibility_and_masks.csv,
outputs/PH2_eligibility_flow.csv
"""
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(1, ROOT)
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PH2 = os.path.join(ROOT, 'external_public', 'PH2', 'raw', 'PH2Dataset')
DER = os.path.join(ROOT, 'external_public', 'PH2', 'derived')
DX = {0: 'Common nevus', 1: 'Atypical nevus', 2: 'Melanoma'}


def parse_labels():
    rows = []
    with open(os.path.join(PH2, 'PH2_dataset.txt'), encoding='utf-8', errors='replace') as f:
        for line in f:
            if line.strip().startswith('|| IMD'):
                p = [x.strip() for x in line.strip().strip('|').split('||')]
                rows.append({'image': p[0], 'histological_dx': p[1], 'clinical_dx_code': p[2]})
    return pd.DataFrame(rows)


if __name__ == '__main__':
    from ext_common import OUT, Tee, development_ids  # noqa: E402
    from hiba_eligibility_overlap import bits, phash  # noqa: E402
    Tee('ph2_prepare.log')
    os.makedirs(os.path.join(DER, 'medsam2_masks'), exist_ok=True)
    folders = sorted(os.path.basename(d) for d in glob.glob(os.path.join(PH2, 'PH2 Dataset images', 'IMD*')))
    d = pd.DataFrame({'image': folders}).merge(parse_labels(), on='image', how='left')
    steps = [('P0 lesion folders', len(d))]
    d['clinical_dx_code'] = pd.to_numeric(d.clinical_dx_code, errors='coerce')
    d = d[d.clinical_dx_code.isin([0, 1, 2])].copy()
    steps.append(('P1 diagnosis label present', len(d)))
    d['diagnosis'] = d.clinical_dx_code.map(DX)
    d['GT'] = (d.clinical_dx_code == 2).astype(int)
    print('diagnoses:', d.diagnosis.value_counts().to_dict())
    print('images with a histological diagnosis:', int(d.histological_dx.replace('', np.nan).notna().sum()))
    d['img_path'] = [os.path.join(PH2, 'PH2 Dataset images', n, f'{n}_Dermoscopic_Image', f'{n}.bmp') for n in d.image]
    d['expert_mask'] = [os.path.join(PH2, 'PH2 Dataset images', n, f'{n}_lesion', f'{n}_lesion.bmp') for n in d.image]
    ok = []
    for r in d.itertuples():
        im = cv2.imread(r.img_path) if os.path.exists(r.img_path) else None
        mk = cv2.imread(r.expert_mask, cv2.IMREAD_GRAYSCALE) if os.path.exists(r.expert_mask) else None
        ok.append(im is not None and mk is not None and im.shape[:2] == mk.shape[:2])
    d = d[np.array(ok)].copy()
    steps.append(('P2 image and expert mask present and decodable', len(d)))
    d['phash'] = [phash(p) for p in d.img_path]
    ph = pd.read_csv(os.path.join(ROOT, 'external_public', 'HIBA', 'derived', 'isic_pool_19995_phash16.csv'))
    A, B = bits(d.phash), bits(ph.phash)
    dist = np.concatenate([(A[i:i + 16, None, :] != B[None, :, :]).sum(-1) for i in range(0, len(A), 16)])
    d['pool_min_hamming'] = dist.min(1)
    d['dev2000_min_hamming'] = dist[:, ph.isic_id.isin(development_ids()).values].min(1)
    print(f'Hamming distance to the closest ISIC-pool image: minimum {d.pool_min_hamming.min()}, median {d.pool_min_hamming.median():.0f}; '
          f'images with distance <= 32: {int((d.pool_min_hamming <= 32).sum())}; '
          f'to the closest development image: minimum {d.dev2000_min_hamming.min()}')
    d = d[d.pool_min_hamming > 0].copy()
    steps.append(('P3 not identical to an ISIC-pool image', len(d)))
    d = d.sort_values('image').drop_duplicates('phash', keep='first')
    steps.append(('P4 within-PH2 identical duplicates removed', len(d)))
    st = pd.DataFrame(steps, columns=['Step', 'n remaining'])
    st['removed'] = (-st['n remaining'].diff()).fillna(0).astype(int)
    print(st.to_string(index=False))

    cwd = os.getcwd()
    os.chdir(ROOT)
    import auto_segment as aseg  # noqa: E402
    aseg.add_library_path()
    predictor = aseg.load_model()
    rows = []
    for r in d.itertuples():
        m, _ = aseg.segment(cv2.cvtColor(cv2.imread(r.img_path), cv2.COLOR_BGR2RGB), predictor)
        cv2.imwrite(os.path.join(DER, 'medsam2_masks', f'{r.image}.jpg'), m.astype(np.uint8) * 255)
        e = cv2.imread(r.expert_mask, cv2.IMREAD_GRAYSCALE) > 127
        inter, union = (m & e).sum(), (m | e).sum()
        rows.append({'image': r.image,
                     'dice_vs_expert': 2 * inter / (m.sum() + e.sum()) if (m.sum() + e.sum()) else 1.0,
                     'iou_vs_expert': inter / union if union else 1.0})
    os.chdir(cwd)
    d = d.merge(pd.DataFrame(rows), on='image')
    d.drop(columns=['phash']).to_csv(os.path.join(OUT, 'PH2_eligibility_and_masks.csv'), index=False)
    st.to_csv(os.path.join(OUT, 'PH2_eligibility_flow.csv'), index=False)
