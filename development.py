"""Development comparison on the four pilot tasks. Run from any directory."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parent


def compare():
    signatures = pd.read_csv(ROOT / "results/signatures.csv").set_index(["seed", "dataset"])
    raw = pd.read_csv(ROOT / "results/measurements.csv")
    profiles = raw.pivot(index=["seed", "dataset"], columns=["family", "rate"], values="drop")
    rows = []
    for seed in profiles.index.get_level_values("seed").unique():
        features = signatures.loc[seed].sort_index()
        losses = profiles.loc[seed].loc[features.index]
        for target in features.index:
            sources = features.index.drop(target)
            train = features.loc[sources]
            scale = train.std(ddof=0).replace(0, 1)
            ztrain = (train - train.mean()) / scale
            ztarget = (features.loc[target] - train.mean()) / scale
            source_profiles = losses.loc[sources].to_numpy()
            distance = np.linalg.norm(ztrain - ztarget, axis=1)
            weights = 1 / np.maximum(distance, 1e-12)
            ridge = Ridge(alpha=1).fit(ztrain.to_numpy(), source_profiles)
            forecasts = {
                "pooled": source_profiles.mean(axis=0),
                "nearest": source_profiles[distance.argmin()],
                "inverse_distance": np.average(source_profiles, axis=0, weights=weights),
                "ridge": ridge.predict(ztarget.to_numpy()[None, :])[0],
            }
            actual = losses.loc[target].to_numpy()
            errors = {method: np.mean(abs(pred - actual)) for method, pred in forecasts.items()}
            # Uniformly permuting profile labels leaves each possible nearest donor equally likely.
            errors["random_donor_expected"] = np.mean(abs(source_profiles - actual))
            for method, error in errors.items():
                rows.append(dict(dataset=target, seed=seed, method=method, mae=error))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    scores = compare()
    scores.to_csv(ROOT / "development_scores.csv", index=False)
    summary = scores.pivot_table(index="dataset", columns="method", values="mae")
    summary.loc["Equal-task mean"] = summary.mean()
    print(summary.round(3).to_string())
