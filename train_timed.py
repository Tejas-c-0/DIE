"""Rebuild source profiles, forecast unseen tasks, then measure paired target losses."""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from pilot import FAMILIES, RATES, descriptor
from prepare_data import BASE, CACHE

METHODS = ("pooled", "weighted", "nearest")
# Additional exclusions from schema and provenance review before training.
SKIP = {}


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def load(manifest=None):
    records = json.loads((manifest or BASE/"dataset_manifest.json").read_text())
    datasets = {}
    for r in records:
        i = r["id"]
        if "excluded" in r or i in SKIP:
            continue
        path = CACHE/f"{i}.csv"
        if hashlib.sha256(path.read_bytes()).hexdigest()!=r["sha256"]:
            raise ValueError(f"Dataset {i} differs from frozen input")
        frame = pd.read_csv(path).drop_duplicates(subset=r["features"], keep=False)
        x, y = frame[r["features"]].to_numpy(dtype=float), frame[r["target"]].to_numpy()
        if len(y)<30 or len(np.unique(y))<2 or np.unique(y,return_counts=True)[1].min()<4:
            continue
        if len(y)>2400:
            x, _, y, _ = train_test_split(x, y, train_size=2400, stratify=y, random_state=20261203)
        if np.unique(y,return_counts=True)[1].min()<4:
            continue
        datasets[i] = (r["role"], x, y)
    return datasets


def measure(split, model_name, seed):
    x, v, y, labels = split
    if model_name=="logistic":
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500))
    else:
        model = RandomForestClassifier(n_estimators=48,min_samples_leaf=2,n_jobs=1,random_state=seed)
    model.fit(x,y)
    def score(data):
        return 100*balanced_accuracy_score(labels,model.predict(data))
    clean = score(v)
    rng = np.random.default_rng(seed)
    mask = rng.random(v.shape)
    donors = x[rng.integers(len(x),size=v.shape),np.arange(v.shape[1])]
    spikes = v + rng.choice([-1,1],size=v.shape)*5*x.std(axis=0)
    observed = [clean-score(np.where(mask<rate, repl, v)) for repl in (np.median(x,axis=0),donors,spikes)
                for rate in RATES]
    return clean, np.array(observed)


def block(datasets, folder, seed, model):
    folder.mkdir()
    splits = {i:train_test_split(x,y,stratify=y,test_size=.3,random_state=seed)
              for i,(_,x,y) in datasets.items()}
    ids = [i for i,(role,_,_) in datasets.items() if role=="source"]
    targets = [i for i in datasets if i not in ids]
    features = np.array([descriptor(splits[i][0]) for i in ids])
    source_clean, source_losses = zip(*(measure(splits[i],model,seed) for i in ids))
    profiles = np.array(source_losses)
    pd.DataFrame([dict(id=i,clean=c,family=f,rate=r,drop=profile[j*3+k])
                  for i,c,profile in zip(ids,source_clean,profiles) for j,f in enumerate(FAMILIES)
                  for k,r in enumerate(RATES)]).to_csv(folder/"source_profiles.csv",index=False)
    rows = []
    for i in targets:
        scale = features.std(axis=0)
        dist = np.linalg.norm((features-descriptor(splits[i][0]))/np.where(scale>0,scale,1),axis=1)
        weights = 1/np.maximum(dist,1e-12)
        predictions = (profiles.mean(axis=0),np.average(profiles,axis=0,weights=weights),profiles[dist.argmin()])
        for j,f in enumerate(FAMILIES):
            for k,r in enumerate(RATES):
                rows.append(dict(id=i,family=f,rate=r,donor=ids[dist.argmin()],
                                 **{m:p[j*3+k] for m,p in zip(METHODS,predictions)}))
    forecast = pd.DataFrame(rows)
    forecast.to_csv(folder/"forecasts.csv",index=False)
    observations = []
    for i in targets:
        clean, loss = measure(splits[i],model,seed)
        observations.extend(dict(id=i, family=f,rate=r,clean=clean, drop=loss[j*3+k])
                            for j,f in enumerate(FAMILIES) for k,r in enumerate(RATES))
    pd.DataFrame(observations).to_csv(folder/"observed.csv",index=False)
    return len(datasets),len(observations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stop = parser.add_mutually_exclusive_group()
    stop.add_argument("--seconds",type=int)
    stop.add_argument("--pairs",type=int,help="Reproduce a fixed number of seed pairs on another machine")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.seconds is None and args.pairs is None:
        args.seconds = 1800
    if (args.seconds is not None and args.seconds<=0) or (args.pairs is not None and args.pairs<=0):
        parser.error("The selected stopping limit must be positive")
    datasets = load()
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    state = dict(started_utc=timestamp(),seconds_requested=args.seconds or 0, pairs_requested=args.pairs,
                 source=[i for i,v in datasets.items() if v[0]=="source"],
                 target=[i for i,v in datasets.items() if v[0]=="target"],blocks=[])
    def save():
        path = args.out/"progress.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state,indent=2))
        tmp.replace(path)
    save()
    pair = 0
    while (pair < args.pairs if args.pairs is not None else time.monotonic()-start < args.seconds):
        seed = 101+pair
        for model in ("logistic","forest"):
            name = f"{seed}-{model}"
            fits, count = block(datasets,args.out/name,seed,model)
            state["blocks"].append(dict(name=name, fits=fits,target_measurements=count,
                                        finished_utc=timestamp(),elapsed_s=round(time.monotonic()-start,3)))
            save()
        pair += 1
    state.update(completed_utc=timestamp(),elapsed_s=round(time.monotonic()-start,3))
    save()


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()



