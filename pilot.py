"""Offline, paired leave-one-dataset-out pilot. Run with Python from any directory."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
from importlib.metadata import version

import numpy as np
from sklearn import datasets
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

LOADERS = dict(iris=datasets.load_iris, wine=datasets.load_wine,
               breast_cancer=datasets.load_breast_cancer, digits=datasets.load_digits)
FAMILIES = ("median", "resample", "spike")
RATES = (0.1, 0.3, 0.5)
SEEDS = (11, 29, 47, 71, 97)


def descriptor(x):
    nonconstant = x[:, x.std(axis=0) > 0]
    corr = np.corrcoef(nonconstant.T)
    return np.array([np.log(len(x)), np.log(x.shape[1]),
                     np.mean(np.abs(corr[np.triu_indices(len(corr), 1)])),
                     np.mean(x == 0)])


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    profiles, descriptors, raw, provenance = {}, {}, [], {}
    for name, loader in LOADERS.items():
        x, y = loader(return_X_y=True)
        digest = hashlib.sha256(x.astype("<f8").tobytes() + y.astype("<i8").tobytes()).hexdigest()
        provenance[name] = dict(shape=x.shape, classes=len(np.unique(y)), sha256=digest)
        for seed in SEEDS:
            train, test, yt, yv = train_test_split(x, y, test_size=0.3, stratify=y, random_state=seed)
            descriptors[name, seed] = descriptor(train)
            scaler = StandardScaler().fit(train)
            model = LogisticRegression(max_iter=2000).fit(scaler.transform(train), yt)
            def score(values):
                return 100 * balanced_accuracy_score(yv, model.predict(scaler.transform(values)))
            clean = score(test)
            rng = np.random.default_rng(seed)
            draws = rng.random(test.shape)
            donor = train[rng.integers(len(train), size=test.shape), np.arange(x.shape[1])]
            spike = test + rng.choice([-1, 1], size=test.shape) * 5 * train.std(axis=0)
            values = []
            for family, replacement in zip(FAMILIES, (np.median(train, axis=0), donor, spike)):
                for rate in RATES:
                    mask = draws < rate
                    dirty = score(np.where(mask, replacement, test))
                    values.append(clean - dirty)
                    raw.append(dict(dataset=name, seed=seed, family=family, rate=rate,
                                    masked_cells=int(mask.sum()), test_cells=test.size,
                                    clean=clean, corrupted=dirty, drop=clean-dirty))
            profiles[name, seed] = values

    predictions, metrics = [], []
    for name in LOADERS:
        others = [d for d in LOADERS if d != name]
        for seed in SEEDS:
            # Each deployment uses only one target training partition for its signature.
            source_x = np.array([descriptors[d, seed] for d in others])
            source_y = np.array([profiles[d, seed] for d in others])
            scale = source_x.std(axis=0)
            distances = np.linalg.norm((source_x - descriptors[name, seed]) / np.where(scale > 0, scale, 1), axis=1)
            nearest = int(distances.argmin())
            observed = np.array(profiles[name, seed])
            methods = dict(memory=source_y[nearest], pooled=source_y.mean(axis=0),
                           median_source=np.median(source_y, axis=0), zero=np.zeros_like(observed))
            for method, pred in methods.items():
                # Average across severities, then select one family. Family order breaks ties.
                family_loss = observed.reshape(3, 3).mean(axis=1)
                choice = int(pred.reshape(3, 3).mean(axis=1).argmax())
                metrics.append(dict(dataset=name, seed=seed, method=method,
                                    mae=np.abs(pred-observed).mean(), chosen=FAMILIES[choice],
                                    regret=family_loss.max()-family_loss[choice]))
                for i, (estimate, actual) in enumerate(zip(pred, observed)):
                    predictions.append(dict(dataset=name, seed=seed, method=method,
                                            donor=others[nearest] if method=="memory" else "",
                                            family=FAMILIES[i//3], rate=RATES[i%3],
                                            estimate=estimate, observed=actual))
    write_csv(out/"measurements.csv", raw)
    write_csv(out/"predictions.csv", predictions)
    write_csv(out/"scores.csv", metrics)
    write_csv(out/"signatures.csv", [dict(dataset=n, seed=s, log_rows=v[0], log_columns=v[1],
                                          mean_abs_corr=v[2], zero_fraction=v[3])
                                     for (n,s),v in descriptors.items()])
    manifest = dict(python=platform.python_version(), packages={p:version(p) for p in
                    ("numpy","scipy","scikit-learn","threadpoolctl","joblib")}, datasets=provenance)
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent/"results")
    with threadpool_limits(limits=1):
        run(parser.parse_args().out)
