from pathlib import Path
import argparse
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
import requests
import pandas as pd
import numpy as np

BASE = Path(__file__).resolve().parent
CACHE = BASE / ".dataset-cache"
# Fixed assignments by UCI record ID. Related tasks may never cross these groups.
SOURCE = [52, 151, 17, 94, 159, 267, 236, 43, 110, 148]
TARGET = [15, 42, 146, 149, 150, 161, 174, 244, 329, 342, 374, 468, 545, 572, 327, 332, 390, 426, 445, 484, 508, 509, 602, 603, 850, 863, 942, 925]
# Omit diagnostic Wisconsin (15) because its task family appeared in pilot development.
EXCLUDED = {174: "Repeated recordings per person require group-aware splits", 15: "Wisconsin breast cancer family appeared in pilot"}


def download(i):
    row = dict(id=i, role="source" if i in SOURCE else "target")
    if i in EXCLUDED:
        return dict(row, excluded=EXCLUDED[i])
    try:
        response = requests.get("https://archive.ics.uci.edu/api/dataset", params={"id": i}, timeout=25)
        response.raise_for_status()
        meta = response.json()["data"]
        row.update(name=meta["name"], url=meta["repository_url"], doi=meta.get("dataset_doi"),
                   download=meta.get("data_url"))
        variables = meta["variables"]
        features = [v for v in variables if v["role"]=="Feature"]
        targets = [v["name"] for v in variables if v["role"]=="Target"]
        if (not row["download"] or len(targets)!=1 or "Classification" not in str(meta.get("tasks"))
                or len(features)<2 or len(features)>200):
            return dict(row, excluded="Requires one classification target, 2-200 features and a CSV")
        if any(v["type"] not in ("Continuous","Integer","Binary","Real") for v in features):
            return dict(row, excluded="Contains nonnumeric feature types")
        response = requests.get(row["download"],timeout=60)
        response.raise_for_status()
        content = response.content
        df = pd.read_csv(io.BytesIO(content))
        cols = [v["name"] for v in features]
        x = df[cols].apply(pd.to_numeric, errors="raise")
        y = df[targets[0]]
        if not np.isfinite(x).all().all() or y.isna().any() or y.value_counts().min()<10 or y.nunique()<2:
            return dict(row, excluded="Missing, nonfinite, or fewer than 10 rows in a class")
        row.update(rows=len(x), columns=len(cols), classes=y.nunique(), target=targets[0], features=cols,
                   sha256=hashlib.sha256(content).hexdigest())
        (CACHE/f"{i}.csv").write_bytes(content)
        return row
    except Exception as e:
        return dict(row, excluded=f"{type(e).__name__}: {str(e)[:240]}")


if __name__=="__main__":
    CACHE.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        records = list(pool.map(download, SOURCE+TARGET))
    (BASE/"dataset_manifest.json").write_text(json.dumps(records, indent=2))
    for record in records:
        print(record["role"],record["id"],record.get("name"),record.get("excluded","eligible"))

