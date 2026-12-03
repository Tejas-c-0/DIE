"""Fetch the exact public CSVs listed in the published manifest. Verify before caching."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import requests

from prepare_data import BASE, CACHE


def restore(record):
    path = CACHE / f"{record['id']}.csv"
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]:
        return
    response = requests.get(record["download"], timeout=90)
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != record["sha256"]:
        raise ValueError(f"UCI record {record['id']} differs from the recorded dataset")
    temp = path.with_suffix(".download")
    temp.write_bytes(response.content)
    temp.replace(path)


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    manifest = json.loads((BASE / "dataset_manifest.json").read_text())
    records = [record for record in manifest if "sha256" in record]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(restore, records))
    print(f"Verified {len(records)} dataset files.")
