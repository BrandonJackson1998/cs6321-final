"""Download and unzip the NYT lead-paragraphs dataset from Kaggle into data/raw/.

Needs a Kaggle API token in ~/.kaggle/access_token (Kaggle -> Settings -> API).
Dataset: https://www.kaggle.com/datasets/parsonsandrew1/nytimes-article-lead-paragraphs-18512017
About 1.1 GB zipped / 2.8 GB unzipped.

Usage: python src/download_data.py
"""
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
URL = "https://www.kaggle.com/api/v1/datasets/download/parsonsandrew1/nytimes-article-lead-paragraphs-18512017"
CSV = RAW / "nytimes_lead_paragraphs_Sep-1851-July-2017.csv"


def main():
    if CSV.exists():
        print(f"Already downloaded: {CSV}")
        return
    RAW.mkdir(parents=True, exist_ok=True)
    token = (Path.home() / ".kaggle/access_token").read_text().strip()
    zpath = RAW / "nyt.zip"
    with requests.get(URL, headers={"Authorization": f"Bearer {token}"}, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(zpath, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as bar:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    with zipfile.ZipFile(zpath) as z:
        z.extractall(RAW)
    zpath.unlink()
    print(f"Saved {CSV}")


if __name__ == "__main__":
    main()
