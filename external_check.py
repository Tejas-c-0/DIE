"""Evaluate the unchanged, published memory bank once on additional UCI tasks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from forecast import forecast
from prepare_data import BASE, CACHE, download
from restore_data import restore
from train_timed import load, measure, METHODS

CANDIDATES = [12, 39, 59, 95, 107, 176, 212, 257, 350, 372, 563, 697, 763, 827]
ROOT = BASE/"external"


def prepare():
    ROOT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    manifest = ROOT/"manifest.json"
    with ThreadPoolExecutor(max_workers=4) as pool:
        if manifest.exists():
            rows = json.loads(manifest.read_text())
            list(pool.map(restore, [row for row in rows if "sha256" in row]))
        else:
            rows = list(pool.map(download,CANDIDATES))
            manifest.write_text(json.dumps(rows,indent=2))
    return manifest


def run(out):
    manifest = prepare()
    datasets = load(manifest)
    names = {r["id"]:r.get("name","") for r in json.loads(manifest.read_text())}
    bank = json.loads((BASE/"replication"/"source_bank.json").read_text())
    assert not set(datasets) & {r["id"] for r in bank["sources"]}
    splits = {i:train_test_split(x,y,test_size=.3,stratify=y,random_state=101)
              for i,(_,x,y) in datasets.items()}
    models = ("logistic","forest")
    out.mkdir(parents=True,exist_ok=True)
    saved = pd.concat([forecast(s[0],bank,m).assign(id=i,model=m) for m in models for i,s in splits.items()],
                      ignore_index=True)
    saved.to_csv(out/"forecasts.csv",index=False)
    rows = []
    for m in models:
        for i,split in splits.items():
            clean,drops=measure(split,m,101)
            rows.extend(dict(model=m,id=i,**condition,clean=clean,drop=loss)
                        for condition,loss in zip(bank["conditions"],drops))
    actual=pd.DataFrame(rows)
    actual.to_csv(out/"observed.csv",index=False)
    combined = saved.merge(actual,on=["id","model","family","rate"],validate="one_to_one")
    assert len(combined)==len(datasets)*len(models)*9 and np.isfinite(combined[list(METHODS)]).all().all()
    scores = combined.assign(**{m:(combined[m]-combined["drop"]).abs() for m in METHODS})
    per_task=scores.groupby(["model","id"])[list(METHODS)].mean().reset_index()
    per_task["name"]=per_task.id.map(names)
    per_task.to_csv(out/"by_dataset.csv",index=False)
    overall=per_task.groupby("model")[list(METHODS)].mean()
    overall["relative_gain_pct"]=100*(1-overall.weighted/overall.pooled)
    overall.to_csv(out/"overall.csv")
    audit=[dict(id=r["id"],name=r.get("name",""),used_rows=len(datasets[r["id"]][2]) if r["id"] in datasets else 0,
                status="included" if r["id"] in datasets else r.get("excluded","post-filter class support"),
                url=r.get("url","")) for r in json.loads(manifest.read_text())]
    pd.DataFrame(audit).to_csv(out/"eligibility.csv",index=False)
    print(overall.round(3).to_string())
    print(f"{len(datasets)} external tasks, {len(combined)} target evaluations")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT)
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.out)
