"""Downloads the images listed in isic_metadata.csv to dataset/<class>/<isic_id>.jpg."""

import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
from tqdm import tqdm

CSV_FILE = "isic_metadata.csv"
DATASET_DIR = "dataset"


def download_image(row):
    file_path = os.path.join(DATASET_DIR, row['class'], f"{row['isic_id']}.jpg")
    if os.path.exists(file_path):
        return True
    try:
        response = requests.get(row['image_url'], stream=True, timeout=15)
        response.raise_for_status()
        with open(file_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        return True
    except Exception:
        return False


if __name__ == "__main__":
    df = pd.read_csv(CSV_FILE)
    for c in df['class'].unique():
        os.makedirs(os.path.join(DATASET_DIR, c), exist_ok=True)
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(download_image, row) for _, row in df.iterrows()]
        ok = sum(f.result() for f in tqdm(as_completed(futures), total=len(futures)))
    print(f"downloaded: {ok} / {len(df)}")
