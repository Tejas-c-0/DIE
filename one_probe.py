"""Historical replay of forecasts conditional on one measured target corruption."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROBE = ("median", 0.1)
KEY = ["family", "rate"]


def forecast(source, probe_drop):
    """Inputs are source profiles and a single scalar from the target."""
    probes = source[PROBE].to_numpy()
    bank = source.drop(columns=[PROBE]).to_numpy()
    pooled = bank.mean(axis=0)
    offset = probe_drop - probes.mean()
    scale = probes.std()
    weights = np.ones(len(probes)) if scale == 0 else 1 / (1 + ((probes-probe_drop)/scale)**2)
    return {"pool": pooled, "offset": pooled + offset,
            "probe_match": np.average(bank, axis=0, weights=weights)}


def evaluate(sources, targets, panel):
    source_groups = sources.groupby(["model", "seed"])
    rows = []
    for (model, seed), group in targets.groupby(["model", "seed"]):
        source = source_groups.get_group((model, seed)).pivot(index="id", columns=KEY, values="drop")
        target = group.pivot(index="id", columns=KEY, values="drop").reindex(columns=source.columns)
        assert source.shape == (7, 9) and not source.index.intersection(target.index).size
        assert np.isfinite(source.values).all() and np.isfinite(target.values).all()
        for task, profile in target.iterrows():
            preds = forecast(source, profile.loc[PROBE])
            truth = profile.drop(index=PROBE).to_numpy()
            assert len(truth) == 8
            for method, pred in preds.items():
                rows.append(dict(panel=panel, model=model, seed=seed, id=task, method=method,
                                 mae=np.abs(pred-truth).mean(),
                                 regret=truth.max()-truth[pred.argmax()]))
    return pd.DataFrame(rows)


def main(out):
    sources = pd.read_csv(ROOT/"replication"/"source_profiles.csv.gz")
    timed = pd.read_csv(ROOT/"replication"/"target_records.csv.gz")
    external = pd.read_csv(ROOT/"external"/"observed.csv").assign(seed=101)
    scores = pd.concat([evaluate(sources, timed, "eight_task"),
                        evaluate(sources[sources.seed == 101], external, "eleven_task")])
    tasks = scores.groupby(["panel", "model", "id", "method"])[["mae", "regret"]].mean()
    overall = tasks.groupby(["panel", "model", "method"]).mean()
    out.mkdir(exist_ok=True, parents=True)
    tasks.to_csv(out/"by_task.csv")
    overall.to_csv(out/"summary.csv")
    print(overall.round(3).to_string())


if __name__=="__main__":
    main(ROOT/"one_probe")
