"""Requests the metadata of 10000 malignant and the same number of benign dermoscopic images from the ISIC Archive
API and writes isic_metadata.csv (isic_id, class, image_url)."""

import time

import pandas as pd
import requests

TARGET_COUNT = 10000
API_URL = "https://api.isic-archive.com/api/v2/images/search/"


def fetch_metadata(query, max_count):
    rows = []
    next_url = API_URL
    while next_url and len(rows) < max_count:
        try:
            if next_url == API_URL:
                response = requests.get(next_url, params={'query': query, 'limit': 100}, timeout=30)
            else:
                response = requests.get(next_url, timeout=30)
            response.raise_for_status()
        except requests.exceptions.HTTPError:
            if response.status_code == 400:
                raise
            time.sleep(5)
            continue
        except requests.exceptions.RequestException:
            time.sleep(5)
            continue
        data = response.json()
        results = data.get('results', [])
        if not results:
            break
        for item in results:
            if len(rows) >= max_count:
                break
            image_url = item.get('files', {}).get('full', {}).get('url')
            if image_url:
                diagnosis_1 = item.get('metadata', {}).get('clinical', {}).get('diagnosis_1', 'Unknown')
                rows.append({'isic_id': item.get('isic_id'), 'class': diagnosis_1.lower(), 'image_url': image_url})
        print(f"{query}: {len(rows)} / {max_count}")
        next_url = data.get('next')
        time.sleep(0.5)
    return rows


if __name__ == "__main__":
    malignant = fetch_metadata('diagnosis_1:Malignant AND image_type:dermoscopic', TARGET_COUNT)
    benign = fetch_metadata('diagnosis_1:Benign AND image_type:dermoscopic', len(malignant))
    pd.DataFrame(malignant + benign).to_csv("isic_metadata.csv", index=False)
