"""Download of the dermoscopic HIBA images of ISIC collection 176 (files.full.url of the API records saved by
hiba_metadata_overlap.py) to external_public/HIBA/raw/images/<isic_id>.jpg. Collection 176 contains every record of
collection 251 plus 19 more. Clinical (non-dermoscopic) images are not downloaded.
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd  # noqa: E402
import requests  # noqa: E402

from ext_common import ROOT, Tee  # noqa: E402

Tee('hiba_download.log')
RAW = os.path.join(ROOT, 'external_public', 'HIBA', 'raw')
IMG = os.path.join(RAW, 'images')
os.makedirs(IMG, exist_ok=True)
meta = pd.read_json(os.path.join(RAW, 'metadata_collection_176.jsonl'), lines=True)
derm = meta[meta['acquisition.image_type'] == 'dermoscopic']


def get(row):
    path = os.path.join(IMG, f'{row.isic_id}.jpg')
    if os.path.exists(path):
        return 'exists'
    for _ in range(3):
        try:
            r = requests.get(row.url, stream=True, timeout=60)
            r.raise_for_status()
            with open(path, 'wb') as f:
                for ch in r.iter_content(65536):
                    f.write(ch)
            return 'ok'
        except requests.RequestException:
            pass
    return 'failed'


with ThreadPoolExecutor(8) as ex:
    res = [f.result() for f in as_completed([ex.submit(get, r) for r in derm.itertuples()])]
print(pd.Series(res).value_counts().to_string())
