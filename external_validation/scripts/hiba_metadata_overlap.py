"""HIBA (Hospital Italiano de Buenos Aires) metadata from the ISIC Archive API and ISIC identifier overlap with the
ISIC pool (19,995 downloaded images) and the 2,000-image development subset (Tables S12 and S13).
Collections: 251 = "Hospital Italiano de Buenos Aires - Skin Lesions Images (2019-2022)" (DOI 10.34970/587329),
176 = "Hospital Italiano de Buenos Aires Skin Lesions" (DOI 10.34970/432362).
Output: external_public/HIBA/raw/metadata_collection_<id>.jsonl, outputs/HIBA_ISIC_overlap.xlsx
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd  # noqa: E402
import requests  # noqa: E402

from ext_common import OUT, ROOT, Tee, development_ids  # noqa: E402

Tee('hiba_metadata_overlap.log')
API = 'https://api.isic-archive.com/api/v2/images/search/'
RAW = os.path.join(ROOT, 'external_public', 'HIBA', 'raw')
os.makedirs(RAW, exist_ok=True)


def flatten(it, coll):
    r = {'collection': coll, 'isic_id': it.get('isic_id'), 'attribution': it.get('attribution'),
         'license': it.get('copyright_license'), 'url': ((it.get('files') or {}).get('full') or {}).get('url'),
         'size_bytes': ((it.get('files') or {}).get('full') or {}).get('size')}
    for grp, d in (it.get('metadata') or {}).items():
        if isinstance(d, dict):
            for k, v in d.items():
                r[f'{grp}.{k}'] = v
    return r


frames = []
for coll in [251, 176]:
    path = os.path.join(RAW, f'metadata_collection_{coll}.jsonl')
    if not os.path.exists(path):
        url, params = API, {'collections': coll, 'limit': 100}
        with open(path, 'w', encoding='utf-8') as fh:
            while url:
                for attempt in range(5):
                    try:
                        r = requests.get(url, params=params if url == API else None, timeout=60)
                        r.raise_for_status()
                        break
                    except requests.RequestException:
                        time.sleep(5)
                data = r.json()
                for it in data.get('results', []):
                    fh.write(json.dumps(flatten(it, coll)) + '\n')
                url = data.get('next')
                time.sleep(0.3)
    frames.append(pd.read_json(path, lines=True))
meta = pd.concat(frames, ignore_index=True)

pool = set()
for cls in ['benign', 'malignant']:
    pool |= {os.path.splitext(f)[0] for f in os.listdir(os.path.join(ROOT, 'dataset', cls))}
dev = development_ids()
meta['in_pool'] = meta.isic_id.isin(pool)
meta['in_dev'] = meta.isic_id.isin(dev)
ov = meta.groupby('collection').agg(records=('isic_id', 'size'), dermoscopic=('acquisition.image_type', lambda s: (s == 'dermoscopic').sum()),
                                    in_pool=('in_pool', 'sum'), in_development_subset=('in_dev', 'sum'))
s251, s176 = set(meta[meta.collection == 251].isic_id), set(meta[meta.collection == 176].isic_id)
print(ov.to_string())
print(f'records of collection 251 contained in collection 176: {len(s251 & s176)} of {len(s251)}')
ov.reset_index().to_excel(os.path.join(OUT, 'HIBA_ISIC_overlap.xlsx'), sheet_name='ID_overlap', index=False)
