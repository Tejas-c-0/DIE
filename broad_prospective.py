"""Forecast-and-score phases for the broader prospective one-probe panel."""
import argparse
import hashlib
import json
import time
from io import BytesIO, StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
PANEL = json.loads(
    (ROOT / "broad_preflight" / "frozen_panel.json").read_text(encoding="utf-8")
)
CACHE = ROOT / ".broad-dataset-cache"
OUT = ROOT / "broad_results"
BANK = json.loads((ROOT / "replication" / "source_bank.json").read_text(encoding="utf-8"))
CONDITIONS = [(row["family"], row["rate"]) for row in BANK["conditions"]]
PROBE = ("median", 0.1)
METHODS = ("pool", "offset", "probe_match")
SEED = 101
SPLIT_SEED = 20261203
PROBE_SEED = 41001
SCORE_SEED = 42001
BOOTSTRAP_SEED = 20261205


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def load_dataset(row):
    matches = list(CACHE.glob(f"{row['id']}-*.parquet"))
    if not matches:
        matches = list(CACHE.glob(f"{row['id']}-*.arff"))
    if len(matches) != 1:
        raise AssertionError(f"Expected one cached data file for {row['id']}, found {len(matches)}")
    path = matches[0]
    if path.suffix == ".parquet":
        frame = pd.read_parquet(path)
    else:
        frame = pd.DataFrame(arff.loadarff(StringIO(path.read_text(encoding="utf-8")))[0])
    feature_names = row["feature_names"]
    target_name = row["target_name"]
    x = np.column_stack([np.asarray(frame[name], dtype=float) for name in feature_names])
    y_values = frame[target_name].to_numpy()
    y = np.asarray([
        value.decode("utf-8") if isinstance(value, bytes)
        else value.item() if isinstance(value, np.generic)
        else value
        for value in y_values
    ])
    original_rows = np.arange(len(y), dtype=np.int64)
    _, inverse, frequencies = np.unique(x, axis=0, return_inverse=True, return_counts=True)
    keep = frequencies[inverse] == 1
    x, y, original_rows = x[keep], y[keep], original_rows[keep]
    if len(y) > 2400:
        kept, _ = train_test_split(
            np.arange(len(y)),
            train_size=2400,
            stratify=y,
            random_state=20261204,
        )
        x, y, original_rows = x[kept], y[kept], original_rows[kept]
    train_idx, hold_idx = train_test_split(
        np.arange(len(y)),
        test_size=0.4,
        stratify=y,
        random_state=SPLIT_SEED,
    )
    probe_idx, score_idx = train_test_split(
        hold_idx,
        test_size=0.5,
        stratify=y[hold_idx],
        random_state=SPLIT_SEED,
    )
    train_rows = original_rows[train_idx]
    probe_rows = original_rows[probe_idx]
    score_rows = original_rows[score_idx]
    assert not np.intersect1d(train_rows, probe_rows).size
    assert not np.intersect1d(train_rows, score_rows).size
    assert not np.intersect1d(probe_rows, score_rows).size
    return {
        "row": row,
        "x": x,
        "y": y,
        "train_idx": train_idx,
        "probe_idx": probe_idx,
        "score_idx": score_idx,
        "train_rows": train_rows,
        "probe_rows": probe_rows,
        "score_rows": score_rows,
    }


def make_model(model_name):
    if model_name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500))
    if model_name == "forest":
        return RandomForestClassifier(
            n_estimators=48,
            min_samples_leaf=2,
            n_jobs=1,
            random_state=SEED,
        )
    raise ValueError(model_name)


def condition_seed(root, dataset_id, model_name, condition_index):
    model_code = 0 if model_name == "logistic" else 1
    return np.random.SeedSequence([root, dataset_id, model_code, condition_index])


def corrupt(train_x, eval_x, family, rate, seed):
    rng = np.random.default_rng(seed)
    mask = rng.random(eval_x.shape) < rate
    changed = eval_x.copy()
    if family == "median":
        replacement = np.median(train_x, axis=0)
        changed[mask] = np.broadcast_to(replacement, eval_x.shape)[mask]
    elif family == "resample":
        row_draws = rng.integers(len(train_x), size=eval_x.shape)
        column_draws = np.broadcast_to(np.arange(eval_x.shape[1]), eval_x.shape)
        changed[mask] = train_x[row_draws, column_draws][mask]
    elif family == "spike":
        signs = rng.choice((-1.0, 1.0), size=eval_x.shape)
        changed[mask] = (
            eval_x + signs * (5 * train_x.std(axis=0))
        )[mask]
    else:
        raise ValueError(family)
    return changed


def source_profiles(model_name):
    columns = pd.MultiIndex.from_tuples(CONDITIONS, names=("family", "rate"))
    values = [
        source["profiles"][model_name]
        for source in BANK["sources"]
    ]
    return pd.DataFrame(values, columns=columns)


def forecast(source, probe_drop):
    probes = source[PROBE].to_numpy()
    bank = source.drop(columns=[PROBE]).to_numpy()
    pooled = bank.mean(axis=0)
    offset = pooled + probe_drop - probes.mean()
    scale = probes.std()
    weights = (
        np.ones(len(probes))
        if scale == 0
        else 1 / (1 + ((probes - probe_drop) / scale) ** 2)
    )
    matching = np.average(bank, axis=0, weights=weights)
    return {"pool": pooled, "offset": offset, "probe_match": matching}


def write_csv(path, frame):
    frame.to_csv(path, index=False, lineterminator="\n")


def prepare_forecast(dataset, model_name):
    split = dataset
    row = dataset["row"]
    train_x = dataset["x"][dataset["train_idx"]]
    train_y = dataset["y"][dataset["train_idx"]]
    probe_x = dataset["x"][dataset["probe_idx"]]
    probe_y = dataset["y"][dataset["probe_idx"]]

    model = make_model(model_name)
    fit_start = time.perf_counter()
    model.fit(train_x, train_y)
    fit_seconds = time.perf_counter() - fit_start

    clean_start = time.perf_counter()
    clean = 100 * balanced_accuracy_score(probe_y, model.predict(probe_x))
    clean_seconds = time.perf_counter() - clean_start
    probe_start = time.perf_counter()
    dirty_x = corrupt(
        train_x,
        probe_x,
        PROBE[0],
        PROBE[1],
        condition_seed(PROBE_SEED, row["id"], model_name, CONDITIONS.index(PROBE)),
    )
    corrupted = 100 * balanced_accuracy_score(probe_y, model.predict(dirty_x))
    probe_seconds = time.perf_counter() - probe_start
    probe_drop = clean - corrupted

    predicted = forecast(source_profiles(model_name), probe_drop)
    remaining = [index for index, condition in enumerate(CONDITIONS) if condition != PROBE]
    forecast_rows = []
    for method in METHODS:
        values = np.asarray(predicted[method])
        if len(values) != 8:
            raise AssertionError("Forecast rule did not produce eight conditions")
        for condition_index, value in zip(remaining, values):
            family, rate = CONDITIONS[condition_index]
            forecast_rows.append({
                "id": row["id"],
                "name": row["name"],
                "dataset_family": row["family"],
                "model": model_name,
                "method": method,
                "condition_family": family,
                "rate": rate,
                "forecast": float(value),
                "probe_drop": float(probe_drop),
                "probe_clean_balanced_accuracy": float(clean),
                "probe_corrupted_balanced_accuracy": float(corrupted),
            })
    timing = {
        "id": row["id"],
        "name": row["name"],
        "dataset_family": row["family"],
        "model": model_name,
        "fit_seconds": fit_seconds,
        "clean_probe_seconds": clean_seconds,
        "probe_corruption_seconds": probe_seconds,
        "train_rows": len(dataset["train_rows"]),
        "probe_rows": len(dataset["probe_rows"]),
        "score_rows": len(dataset["score_rows"]),
        "row_overlap_checked": True,
    }
    return model, train_x, timing, forecast_rows


def forecast_phase():
    OUT.mkdir(exist_ok=False)
    forecasts = []
    timing = []
    for panel_row in PANEL:
        dataset = load_dataset(panel_row)
        for model_name in ("logistic", "forest"):
            _, _, pair_timing, pair_forecasts = prepare_forecast(dataset, model_name)
            timing.append(pair_timing)
            forecasts.extend(pair_forecasts)
    frame = pd.DataFrame(forecasts)
    if len(frame) != 7 * 2 * 3 * 8:
        raise AssertionError(f"Expected 336 forecasts, got {len(frame)}")
    write_csv(OUT / "forecasts.csv", frame)
    write_csv(OUT / "forecast_timing.csv", pd.DataFrame(timing))
    digest = sha256((OUT / "forecasts.csv").read_bytes())
    (OUT / "forecast_sha256.txt").write_text(digest + "\n", encoding="ascii")
    print(digest)
    print(f"Wrote {len(frame)} forecasts")


def score_phase():
    if not (OUT / "forecasts.csv").exists():
        raise RuntimeError("Run forecast phase before score")
    forecasts = pd.read_csv(OUT / "forecasts.csv")
    outcomes = []
    timing = []
    for panel_row in PANEL:
        dataset = load_dataset(panel_row)
        train_x = dataset["x"][dataset["train_idx"]]
        score_x = dataset["x"][dataset["score_idx"]]
        score_y = dataset["y"][dataset["score_idx"]]
        for model_name in ("logistic", "forest"):
            model = make_model(model_name)
            fit_start = time.perf_counter()
            model.fit(train_x, dataset["y"][dataset["train_idx"]])
            fit_seconds = time.perf_counter() - fit_start
            started = time.perf_counter()
            clean = 100 * balanced_accuracy_score(
                score_y, model.predict(score_x)
            )
            clean_seconds = time.perf_counter() - started
            suite_start = time.perf_counter()
            for condition_index, (family, rate) in enumerate(CONDITIONS):
                dirty_x = corrupt(
                    train_x,
                    score_x,
                    family,
                    rate,
                    condition_seed(SCORE_SEED, panel_row["id"], model_name, condition_index),
                )
                corrupted = 100 * balanced_accuracy_score(
                    score_y, model.predict(dirty_x)
                )
                outcomes.append({
                    "id": panel_row["id"],
                    "name": panel_row["name"],
                    "dataset_family": panel_row["family"],
                    "model": model_name,
                    "condition_family": family,
                    "rate": rate,
                    "clean_balanced_accuracy": clean,
                    "corrupted_balanced_accuracy": corrupted,
                    "drop": clean - corrupted,
                    "mask_seed_root": SCORE_SEED,
                })
            suite_seconds = time.perf_counter() - suite_start
            timing.append({
                "id": panel_row["id"],
                "name": panel_row["name"],
                "dataset_family": panel_row["family"],
                "model": model_name,
                "fit_seconds": fit_seconds,
                "clean_scoring_seconds": clean_seconds,
                "full_nine_condition_suite_seconds": suite_seconds,
                "train_rows": len(dataset["train_rows"]),
                "probe_rows": len(dataset["probe_rows"]),
                "score_rows": len(dataset["score_rows"]),
                "row_overlap_checked": True,
            })
    outcome_frame = pd.DataFrame(outcomes)
    write_csv(OUT / "outcomes.csv", outcome_frame)
    write_csv(OUT / "scoring_timing.csv", pd.DataFrame(timing))
    (OUT / "forecasts_after_score_sha256.txt").write_text(
        sha256((OUT / "forecasts.csv").read_bytes()) + "\n",
        encoding="ascii",
    )
    summarize(forecasts, outcome_frame)


def summarize(forecasts, outcomes):
    probe = outcomes[
        (outcomes.condition_family == PROBE[0]) & (outcomes.rate == PROBE[1])
    ]
    remaining = outcomes[
        ~((outcomes.condition_family == PROBE[0]) & (outcomes.rate == PROBE[1]))
    ]
    frame = remaining.merge(
        forecasts,
        on=["id", "name", "dataset_family", "model", "condition_family", "rate"],
        validate="one_to_many",
    )
    task_rows = []
    regret_rows = []
    for keys, group in frame.groupby(
        ["id", "name", "dataset_family", "model", "method"], sort=False
    ):
        dataset_id, name, family, model_name, method = keys
        truth = group["drop"].to_numpy(dtype=float)
        predicted = group["forecast"].to_numpy(dtype=float)
        chosen = int(np.argmax(predicted))
        actual_best = float(np.max(truth))
        task_rows.append({
            "id": dataset_id,
            "name": name,
            "dataset_family": family,
            "model": model_name,
            "method": method,
            "mae": float(np.mean(np.abs(predicted - truth))),
            "top1": int(chosen == int(np.argmax(truth))),
            "regret": actual_best - float(truth[chosen]),
        })
    write_csv(OUT / "by_dataset.csv", pd.DataFrame(task_rows))
    family_rows = []
    uncertainty = []
    tasks = pd.DataFrame(task_rows)
    for model_name, subset in tasks.groupby("model"):
        family_means = subset.groupby(["dataset_family", "method"])["mae"].mean()
        families = []
        for family in family_means.index.get_level_values(0).unique():
            vals = family_means.loc[family]
            families.append({
                "model": model_name,
                "dataset_family": family,
                "pool_mae": vals["pool"],
                "offset_mae": vals["offset"],
                "probe_match_mae": vals["probe_match"],
            })
        family_frame = pd.DataFrame(families)
        family_rows.extend(families)
        names = family_frame["dataset_family"].tolist()
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        samples = []
        for _ in range(10_000):
            chosen_names = rng.choice(names, size=len(names), replace=True)
            resample = family_frame[
                family_frame.dataset_family.isin(chosen_names)
            ]
            # Reweight repeated family selections by occurrence.
            pooled = {"pool": [], "offset": [], "probe_match": []}
            for name in chosen_names:
                row = family_frame[family_frame.dataset_family == name].iloc[0]
                pooled["pool"].append(row.pool_mae)
                pooled["offset"].append(row.offset_mae)
                pooled["probe_match"].append(row.probe_match_mae)
            samples.append([np.mean(pooled[key]) for key in ("pool", "offset", "probe_match")])
        samples = np.asarray(samples)
        for baseline, challenger in (
            ("pool", "offset"),
            ("pool", "probe_match"),
            ("offset", "probe_match"),
        ):
            b = ("pool", "offset", "probe_match").index(baseline)
            c = ("pool", "offset", "probe_match").index(challenger)
            point_base = family_frame[f"{baseline}_mae"].mean()
            point_challenger = family_frame[f"{challenger}_mae"].mean()
            point = 100 * (1 - point_challenger / point_base)
            bootstrap = 100 * (1 - samples[:, c] / samples[:, b])
            uncertainty.append({
                "model": model_name,
                "comparison": f"{challenger}_vs_{baseline}",
                "relative_mae_reduction_pct": point,
                "ci95_lower_pct": float(np.percentile(bootstrap, 2.5)),
                "ci95_upper_pct": float(np.percentile(bootstrap, 97.5)),
                "dataset_count": int(subset.id.nunique()),
                "family_count": len(names),
                "interval_scope": "exploratory; fewer than 10 families",
                "resamples": 10000,
                "bootstrap_seed": BOOTSTRAP_SEED,
            })
        overall = subset.groupby("method")["mae"].mean().to_dict()
        for method in METHODS:
            family_rows.append({
                "model": model_name,
                "method": method,
                "mean_absolute_forecast_error": overall[method],
            })
    write_csv(OUT / "family_results.csv", pd.DataFrame(family_rows))
    write_csv(OUT / "uncertainty.csv", pd.DataFrame(uncertainty))
    print(pd.DataFrame(uncertainty).to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("forecast", "score", "summarize"))
    args = parser.parse_args()
    if args.phase == "forecast":
        forecast_phase()
    elif args.phase == "score":
        score_phase()
    else:
        forecasts = pd.read_csv(OUT / "forecasts.csv")
        outcomes = pd.read_csv(OUT / "outcomes.csv")
        summarize(forecasts, outcomes)


if __name__ == "__main__":
    main()
