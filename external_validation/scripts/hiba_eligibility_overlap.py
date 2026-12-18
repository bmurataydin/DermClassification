"""HIBA eligibility flow (fixed before any model output was computed) and perceptual-hash (pHash) overlap with the ISIC
pool (19,995 downloaded images, which contain the 2,000 development images) (Table S13).

  E0 all records of ISIC collection 176 (contains collection 251)
  E1 dermoscopic images only (acquisition.image_type == 'dermoscopic'), as for the ISIC pool
  E2 image file downloaded and decodable
  E3 class from clinical.diagnosis_1 (Malignant / Benign), as for the ISIC pool; 'Indeterminate' (actinic keratosis)
     is excluded
  E4 not identical (pHash 16 x 16, Hamming distance 0) to an image of the ISIC pool
  E5 within-HIBA identical duplicates removed (the lowest isic_id of each group is kept)
  E6 one image per lesion (clinical.lesion_id; the lowest isic_id is kept) = primary analysis set
Output: outputs/HIBA_eligibility.csv (per image), outputs/HIBA_eligibility_flow.csv,
external_public/HIBA/derived/isic_pool_19995_phash16.csv
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import imagehash  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from ext_common import OUT, ROOT, Tee, development_ids  # noqa: E402

RAW = os.path.join(ROOT, 'external_public', 'HIBA', 'raw')
IMG = os.path.join(RAW, 'images')
DER = os.path.join(ROOT, 'external_public', 'HIBA', 'derived')
POOL_HASH = os.path.join(DER, 'isic_pool_19995_phash16.csv')


def phash(path):
    try:
        im = Image.open(path)
        im.draft('RGB', (512, 512))
        return str(imagehash.phash(im.convert('RGB'), hash_size=16))
    except Exception:
        return None


def bits(hexes):
    return np.unpackbits(np.array([np.frombuffer(bytes.fromhex(h), np.uint8) for h in hexes]), axis=1).astype(bool)


if __name__ == '__main__':
    Tee('hiba_eligibility_overlap.log')
    os.makedirs(DER, exist_ok=True)
    meta = pd.read_json(os.path.join(RAW, 'metadata_collection_176.jsonl'), lines=True).sort_values('isic_id').reset_index(drop=True)
    steps = [('E0 all records, ISIC collection 176', len(meta))]
    d = meta[meta['acquisition.image_type'] == 'dermoscopic'].copy()
    steps.append(('E1 dermoscopic images only', len(d)))
    d['path'] = [os.path.join(IMG, f'{i}.jpg') for i in d.isic_id]
    with ProcessPoolExecutor(8) as ex:
        d['phash'] = list(ex.map(phash, d.path, chunksize=16))
    d = d[d.phash.notna()].copy()
    steps.append(('E2 downloaded and decodable', len(d)))
    d = d[d['clinical.diagnosis_1'].isin(['Benign', 'Malignant'])].copy()
    steps.append(('E3 diagnosis_1 Benign / Malignant', len(d)))
    d['GT'] = (d['clinical.diagnosis_1'] == 'Malignant').astype(int)

    if os.path.exists(POOL_HASH):
        ph = pd.read_csv(POOL_HASH)
    else:
        paths = [(os.path.splitext(f)[0], os.path.join(ROOT, 'dataset', c, f)) for c in ['benign', 'malignant']
                 for f in sorted(os.listdir(os.path.join(ROOT, 'dataset', c)))]
        with ProcessPoolExecutor(8) as ex:
            hs = list(ex.map(phash, [p for _, p in paths], chunksize=32))
        ph = pd.DataFrame({'isic_id': [n for n, _ in paths], 'path': [p for _, p in paths], 'phash': hs}).dropna()
        ph.to_csv(POOL_HASH, index=False)
    print(f'ISIC pool images with a pHash: {len(ph)}')
    A, B = bits(d.phash), bits(ph.phash)
    dev = ph.isic_id.isin(development_ids()).values
    dmin, devmin = np.empty(len(A), int), np.empty(len(A), int)
    for i in range(0, len(A), 16):
        dist = (A[i:i + 16, None, :] != B[None, :, :]).sum(-1)
        dmin[i:i + 16], devmin[i:i + 16] = dist.min(1), dist[:, dev].min(1)
    d['pool_min_hamming'], d['dev2000_min_hamming'] = dmin, devmin
    print(f'Hamming distance to the closest ISIC-pool image: minimum {dmin.min()}, median {np.median(dmin):.0f}; '
          f'images with distance <= 32: {(dmin <= 32).sum()}')
    d = d[d.pool_min_hamming > 0].copy()
    steps.append(('E4 not identical to an ISIC-pool image', len(d)))
    d = d.sort_values('isic_id').drop_duplicates('phash', keep='first')
    steps.append(('E5 within-HIBA identical duplicates removed', len(d)))
    d['E6_first_image_of_lesion'] = ~d.duplicated('clinical.lesion_id', keep='first') | d['clinical.lesion_id'].isna()
    steps.append(('E6 one image per lesion (primary analysis set)', int(d.E6_first_image_of_lesion.sum())))
    Ah = bits(d.phash)
    dd = (Ah[:, None, :] != Ah[None, :, :]).sum(-1)
    np.fill_diagonal(dd, 999)
    print(f'within-HIBA pairs with Hamming distance <= 16: {int((dd <= 16).sum() // 2)}')
    st = pd.DataFrame(steps, columns=['Step', 'n remaining'])
    st['removed'] = (-st['n remaining'].diff()).fillna(0).astype(int)
    print(st.to_string(index=False))
    e6 = d[d.E6_first_image_of_lesion]
    print('primary set by class and subtype:')
    print(e6.groupby(['GT', e6['clinical.diagnosis_3'].fillna(e6['clinical.diagnosis_2'])]).size().to_string())
    keep = ['isic_id', 'GT', 'clinical.diagnosis_1', 'clinical.diagnosis_2', 'clinical.diagnosis_3', 'clinical.diagnosis_confirm_type',
            'clinical.lesion_id', 'phash', 'pool_min_hamming', 'dev2000_min_hamming', 'E6_first_image_of_lesion', 'path']
    d[keep].to_csv(os.path.join(OUT, 'HIBA_eligibility.csv'), index=False)
    st.to_csv(os.path.join(OUT, 'HIBA_eligibility_flow.csv'), index=False)
