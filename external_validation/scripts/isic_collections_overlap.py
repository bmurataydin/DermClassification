"""Overlap of the ISIC pool (19,995 images) and the development subset (2,000 images) with other ISIC Archive
collections (212 HAM10000, 249 BCN20000, 425 MILK10k, 406 PAD-UFES-20, 399 DERM12345, 176 HIBA): ISIC identifiers and
contributor attribution (Table S12). Collection records are read from the ISIC API (metadata only).
Output: external_public/ISIC_collections/raw/collection_<id>.csv, outputs/ISIC_collections_overlap.xlsx
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd  # noqa: E402
import requests  # noqa: E402

from ext_common import OUT, OUT_EVAL, ROOT, development_ids  # noqa: E402

API = 'https://api.isic-archive.com/api/v2/'
COLL = [212, 249, 425, 406, 399, 176]
RAW = os.path.join(ROOT, 'external_public', 'ISIC_collections', 'raw')
os.makedirs(RAW, exist_ok=True)


def get(url, params=None):
    for attempt in range(5):
        try:
            r = requests.get(url, params=params, timeout=60)
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            time.sleep(5)
    raise SystemExit(f'API not reachable: {url}')


pool = set()
for cls in ['benign', 'malignant']:
    pool |= {os.path.splitext(f)[0] for f in os.listdir(os.path.join(ROOT, 'dataset', cls))}
dev = development_ids()
pm = pd.read_json(os.path.join(OUT_EVAL, 'isic_metadata_raw.jsonl'), lines=True)
pm = pm[pm.isic_id.isin(pool)].drop_duplicates('isic_id')
rows = []
for c in COLL:
    info = get(f'{API}collections/{c}/')
    path = os.path.join(RAW, f'collection_{c}.csv')
    if not os.path.exists(path):
        recs, url, params = [], f'{API}images/search/', {'collections': c, 'limit': 100}
        while url:
            data = get(url, params if params else None)
            recs += [{'isic_id': it.get('isic_id'), 'attribution': it.get('attribution'), 'license': it.get('copyright_license')}
                     for it in data.get('results', [])]
            url, params = data.get('next'), None
            time.sleep(0.2)
        pd.DataFrame(recs).to_csv(path, index=False)
    ids = pd.read_csv(path)
    attr = set(ids.attribution.dropna())
    rows.append({'collection': c, 'name': info.get('name'), 'records': len(ids), 'in pool (ID)': int(ids.isic_id.isin(pool).sum()),
                 'in development subset (ID)': int(ids.isic_id.isin(dev).sum()),
                 'pool images with the same attribution': int(pm.attribution.isin(attr).sum()), 'attribution': ' | '.join(sorted(attr))})
pd.DataFrame(rows).to_excel(os.path.join(OUT, 'ISIC_collections_overlap.xlsx'), sheet_name='Table_S12', index=False)
