"""Verify a completed run and aggregate its evidence for distribution."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from train_timed import METHODS

KEY = ["id", "family", "rate"]
DOMAIN = {545:"seed_morphology", 602:"seed_morphology", 850:"seed_morphology"}
SHORT_NAMES = {146:"Landsat Satellite", 329:"Diabetic Retinopathy", 545:"Rice",
               572:"Taiwanese Bankruptcy", 327:"Phishing Websites", 602:"Dry Bean",
               850:"Raisin", 863:"Maternal Health Risk"}


def check_block(run, block, progress):
    folder = run / block["name"]
    pred = pd.read_csv(folder / "forecasts.csv")
    obs = pd.read_csv(folder / "observed.csv")
    source = pd.read_csv(folder / "source_profiles.csv")
    seed, model = block["name"].split("-")
    assert set(source.id) == set(progress["source"]) and set(obs.id) == set(progress["target"])
    assert set(pred.donor).issubset(set(source.id))
    assert not (set(obs.id) & set(source.id))
    assert len(source)==len(progress["source"])*9 and not source.duplicated(KEY).any()
    frame = pred.merge(obs,on=KEY,how="outer",validate="one_to_one",indicator=True)
    assert frame["_merge"].eq("both").all() and len(frame)==len(progress["target"])*9
    assert np.isfinite(frame[[*METHODS,"drop","clean"]]).all().all()
    assert frame.clean.between(0,100).all()
    assert (frame.clean-frame["drop"]).between(-1e-8,100.00000001).all()
    assert all(frame.groupby("id").size()==9)
    assert (source.groupby(["family","rate"])["drop"].mean()
            .sub(frame.groupby(["family","rate"]).pooled.first()).abs().max() < 1e-9)
    reference = source.rename(columns={"id":"donor","drop":"donor_drop"})
    matched = frame.merge(reference[["donor","family","rate","donor_drop"]],on=["donor","family","rate"],validate="many_to_one")
    assert np.allclose(matched.nearest,matched.donor_drop)
    return (frame.drop(columns="_merge").assign(model=model,seed=int(seed)),
            source.assign(model=model,seed=int(seed)))


def summarize(frame):
    errors = frame.assign(**{m:(frame[m]-frame["drop"]).abs() for m in METHODS})
    per_task = errors.groupby(["model","id"])[list(METHODS)].mean().reset_index()
    per_task.insert(2,"name",per_task.id.map(SHORT_NAMES))
    overall = []
    for model, scores in per_task.groupby("model"):
        # Cluster resampling preserves equal task weights even with unequal family sizes.
        s = scores.assign(cluster=scores.id.map(lambda i: DOMAIN.get(i,str(i))))
        clusters = s.groupby("cluster").agg(base=("pooled","sum"),memory=("weighted","sum"))
        rng = np.random.default_rng(20261203)
        samples = rng.integers(len(clusters),size=(10000,len(clusters)))
        ratios = 100*(1-clusters.memory.to_numpy()[samples].sum(axis=1)/clusters.base.to_numpy()[samples].sum(axis=1))
        low,high = np.percentile(ratios,[2.5,97.5])
        overall.append(dict(model=model, **scores[list(METHODS)].mean().to_dict(),
                            relative_gain_pct=100*(1-scores.weighted.mean()/scores.pooled.mean()),
                            lower_pct=low,upper_pct=high,clusters=len(clusters),
                            wins=int((scores.weighted < scores.pooled).sum()),tasks=len(scores)))
    return per_task,pd.DataFrame(overall)


def decision_scores(frame):
    families = ["median","resample","spike"]
    av = frame.groupby(["model","seed","id","family"])[[*METHODS,"drop"]].mean()
    truth = av["drop"].unstack().reindex(columns=families)
    result = []
    for method in METHODS:
        predictions = av[method].unstack().reindex(columns=families)
        chosen = predictions.to_numpy().argmax(axis=1)
        rows = np.arange(len(chosen))
        regret = truth.max(axis=1).to_numpy() - truth.to_numpy()[rows,chosen]
        result.append(truth.reset_index()[["model","seed","id"]].assign(method=method,regret=regret,
                      picked=np.asarray(families)[chosen],observed_worst=truth.idxmax(axis=1).to_numpy()))
    return pd.concat(result,ignore_index=True)


def aggregate(run,out):
    state=json.loads((run/"progress.json").read_text())
    assert state["elapsed_s"] >= state["seconds_requested"] and state["completed_utc"]
    seeds = [b["name"].split("-") for b in state["blocks"]]
    assert len({(seed,model) for seed,model in seeds})==len(seeds)
    assert {int(s) for s,m in seeds if m=="logistic"} == {int(s) for s,m in seeds if m=="forest"}
    records,sources = zip(*(check_block(run,b,state) for b in state["blocks"]))
    frame = pd.concat(records,ignore_index=True)
    assert len(frame)==sum(b["target_measurements"] for b in state["blocks"])
    out.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(run/"progress.json",out/"progress.json")
    frame.to_csv(out/"target_records.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.concat(sources,ignore_index=True).to_csv(out/"source_profiles.csv.gz",index=False,
                                               compression={"method":"gzip","mtime":0})
    by,overall=summarize(frame)
    by.to_csv(out/"by_dataset.csv",index=False)
    overall.to_csv(out/"overall.csv",index=False)
    decisions=decision_scores(frame)
    decisions.groupby(["model","method"]).regret.mean().to_csv(out/"family_regret.csv")
    print(overall.round(3).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    aggregate(args.run,args.out)
