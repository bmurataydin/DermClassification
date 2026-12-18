"""ISIC Archive metadata of the downloaded image pool (isic_metadata_raw.jsonl) and the lesion and patient identifiers
of the 2000 development images: number of images with an identifier and number of identifiers present in both the
training and the hold-out subset (Section 2.5, Supplementary Table S14)."""
import json
import os
import time

import pandas as pd
import requests

from eval_common import ISIC_FEATS, OUT, ROOT, isic_split, load_feats

API = 'https://api.isic-archive.com/api/v2/images/search/'
RAW = os.path.join(OUT, 'isic_metadata_raw.jsonl')


def flatten(item):
    row = {'isic_id': item.get('isic_id'), 'attribution': item.get('attribution'),
           'copyright_license': item.get('copyright_license')}
    for group, d in (item.get('metadata') or {}).items():
        if isinstance(d, dict):
            for k, v in d.items():
                row[f'{group}.{k}'] = v
    return row


if not os.path.exists(RAW):
    with open(RAW, 'w', encoding='utf-8') as fh:
        for cls, query in [('malignant', 'diagnosis_1:Malignant AND image_type:dermoscopic'),
                           ('benign', 'diagnosis_1:Benign AND image_type:dermoscopic')]:
            need = set(os.path.splitext(f)[0] for f in os.listdir(os.path.join(ROOT, 'dataset', cls)))
            url, params, got = API, {'query': query, 'limit': 100}, 0
            while url and need and got < 15000:
                for attempt in range(5):
                    try:
                        r = requests.get(url, params=params if url == API else None, timeout=60)
                        r.raise_for_status()
                        break
                    except requests.RequestException:
                        time.sleep(5)
                data = r.json()
                for it in data.get('results', []):
                    fh.write(json.dumps({'cls': cls, **flatten(it)}) + '\n')
                    need.discard(it.get('isic_id'))
                    got += 1
                url = data.get('next')
                time.sleep(0.3)

meta = pd.read_json(RAW, lines=True).drop_duplicates('isic_id')
X, y, names = load_feats(ISIC_FEATS, 'all')
_, _, _, _, ntr, nte = isic_split(X, y, names)
sub = meta[meta.isic_id.isin(set(names))].set_index('isic_id')
rows = []
for col in ['clinical.lesion_id', 'clinical.patient_id']:
    tr_ids = set(sub.loc[sub.index.intersection(ntr), col].dropna())
    te_ids = set(sub.loc[sub.index.intersection(nte), col].dropna())
    rows.append({'Identifier': col, 'images with identifier': int(sub[col].notna().sum()),
                 'identifiers present in both training and hold-out': len(tr_ids & te_ids)})
pd.DataFrame(rows).to_excel(os.path.join(OUT, 'isic_lesion_patient_ids.xlsx'), index=False)
