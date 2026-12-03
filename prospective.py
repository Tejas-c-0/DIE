"""Prospective replication: one training-median corruption probe per new task."""
import argparse
import hashlib
import io
import json
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from one_probe import forecast


ROOT = Path(__file__).resolve().parent
API = "https://archive.ics.uci.edu/api/dataset"
CACHE = ROOT / ".prospective-cache"
SEED = 20261203
PROBE_SEED = 41001
SCORE_SEED = 42001
MAX_SECONDS = 1800
PROBE = ("median", 0.1)
NUMERIC_TYPES = {"Continuous", "Integer", "Binary", "Real"}
MODELS = ("logistic", "forest")
METHODS = ("pool", "offset", "probe_match")

# Image Segmentation and Skin Segmentation share one bootstrap family.
PANEL = (
    (78, "document_layout", None),
    (31, "forest_cover", None),
    (193, "fetal_cardiotocography", "NSP"),
    (264, "eeg_state", None),
    (50, "image_pixels", None),
    (225, "liver_disease", None),
    (172, "atmospheric_measurements", None),
    (229, "image_pixels", None),
)
REPLACEMENTS = (
    (33, "dermatology", None),
    (47, "horse_colic", None),
    (102, "thyroid", None),
    (34, "diabetes", None),
)
PRIOR_RELATED = {
    15: "Wisconsin breast cancer family appeared in pilot",
    16: "Wisconsin breast cancer family appeared in pilot",
    17: "Wisconsin breast cancer is in the source bank and pilot",
    53: "Iris was used in the pilot",
    59: "handwritten character data appeared in the external panel",
    80: "handwritten digits are related to the pilot digits data",
    81: "handwritten digits are related to the pilot digits data",
    96: "SPECTF Heart is related to the prior SPECT Heart task",
    109: "Wine was used in the pilot",
    147: "alternate Statlog version of Image Segmentation (50)",
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)


def prior_ids():
    found = set()
    for path in (ROOT / "dataset_manifest.json", ROOT / "external" / "manifest.json"):
        for row in json.loads(path.read_text(encoding="utf-8")):
            if "id" in row:
                found.add(int(row["id"]))
    bank = json.loads((ROOT / "replication" / "source_bank.json").read_text(encoding="utf-8"))
    found.update(int(source["id"]) for source in bank["sources"])
    return found


def fetch_record(dataset_id, family, selected_target, previous_ids):
    row = {
        "id": dataset_id,
        "family": family,
        "status": "excluded",
        "name": "",
        "url": f"https://archive.ics.uci.edu/dataset/{dataset_id}",
        "license": "",
        "data_url": "",
        "sha256": "",
        "rows_downloaded": "",
        "features": "",
        "classes": "",
        "reason": "",
    }
    if dataset_id in previous_ids:
        row["reason"] = "Exact UCI ID already appears in a prior manifest or source bank"
        return row, None
    if dataset_id in PRIOR_RELATED:
        row["reason"] = PRIOR_RELATED[dataset_id]
        return row, None
    try:
        response = requests.get(API, params={"id": dataset_id}, timeout=30)
        response.raise_for_status()
        metadata = response.json().get("data")
    except (requests.RequestException, ValueError) as error:
        row["reason"] = f"UCI metadata request failed: {type(error).__name__}: {error}"
        return row, None
    if not metadata:
        row["reason"] = "UCI API returned no dataset record"
        return row, None

    row["name"] = metadata.get("name", "")
    row["url"] = metadata.get("repository_url", row["url"])
    row["license"] = metadata.get("license") or "Not specified by UCI API"
    row["data_url"] = metadata.get("data_url") or ""
    targets = [v["name"] for v in metadata.get("variables", []) if v.get("role") == "Target"]
    feature_rows = [v for v in metadata.get("variables", []) if v.get("role") == "Feature"]
    row["features"] = len(feature_rows)
    row["target"] = selected_target
    if "Classification" not in metadata.get("tasks", []):
        row["reason"] = "UCI metadata does not identify a classification task"
        return row, None
    if selected_target is None:
        if len(targets) != 1:
            row["reason"] = f"Expected exactly one classification target; metadata lists {targets}"
            return row, None
        selected_target = targets[0]
    elif selected_target not in targets:
        row["reason"] = f"Predeclared target {selected_target!r} is absent; metadata lists {targets}"
        return row, None
    row["target"] = selected_target
    if len(feature_rows) < 2 or len(feature_rows) > 200:
        row["reason"] = f"Requires 2-200 numeric features; metadata lists {len(feature_rows)}"
        return row, None
    nonnumeric = [
        f"{v.get('name')} ({v.get('type')})"
        for v in feature_rows
        if v.get("type") not in NUMERIC_TYPES
    ]
    if nonnumeric:
        row["reason"] = f"Contains nonnumeric feature metadata: {nonnumeric}"
        return row, None
    if not row["data_url"]:
        row["reason"] = "UCI metadata provides no downloadable data URL"
        return row, None

    try:
        response = requests.get(row["data_url"], timeout=120)
        response.raise_for_status()
        content = response.content
        raw_hash = sha256(content)
        row["sha256"] = raw_hash
        CACHE.mkdir(exist_ok=True)
        (CACHE / f"{dataset_id}-{raw_hash}.csv").write_bytes(content)
        frame = pd.read_csv(io.BytesIO(content), na_values=["?", "NA"])
    except (requests.RequestException, ValueError, pd.errors.ParserError) as error:
        row["reason"] = f"Dataset download or CSV parse failed: {type(error).__name__}: {error}"
        return row, None
    row["rows_downloaded"] = len(frame)

    feature_names = [v["name"] for v in feature_rows]
    missing_columns = [name for name in feature_names + [selected_target] if name not in frame.columns]
    if missing_columns:
        row["reason"] = f"Downloaded CSV is missing declared columns: {missing_columns}"
        return row, None
    try:
        x_frame = frame[feature_names].apply(pd.to_numeric, errors="raise")
    except (ValueError, TypeError) as error:
        row["reason"] = f"Declared numeric features could not be parsed: {error}"
        return row, None
    y_series = frame[selected_target]
    if x_frame.isna().any().any() or y_series.isna().any():
        row["reason"] = "Feature or target values are missing"
        return row, None
    x_all = x_frame.to_numpy(dtype=float)
    y_all = y_series.to_numpy()
    row["classes"] = len(np.unique(y_all))
    if not np.isfinite(x_all).all():
        row["reason"] = "Feature values contain non-finite numbers"
        return row, None
    if len(np.unique(y_all)) < 2:
        row["reason"] = "Target has fewer than two classes"
        return row, None
    if pd.Series(y_all).value_counts().min() < 10:
        row["reason"] = "At least one class has fewer than 10 observations"
        return row, None

    data = pd.DataFrame(x_all, columns=feature_names)
    data["_target"] = y_all
    data["_original_row"] = np.arange(len(data))
    keep = ~data.duplicated(subset=feature_names, keep=False)
    data = data.loc[keep]
    if len(data) < 30:
        row["reason"] = "Fewer than 30 rows remain after removing repeated feature vectors"
        return row, None
    x = data[feature_names].to_numpy(dtype=float)
    y = data["_target"].to_numpy()
    original_rows = data["_original_row"].to_numpy(dtype=int)
    if len(np.unique(y)) < 2 or pd.Series(y).value_counts().min() < 4:
        row["reason"] = "Fewer than four observations remain in a class after duplicate removal"
        return row, None
    if len(y) > 2400:
        selected, _ = train_test_split(
            np.arange(len(y)),
            train_size=2400,
            stratify=y,
            random_state=SEED,
        )
        x, y, original_rows = x[selected], y[selected], original_rows[selected]
    row.update(
        status="candidate",
        target=selected_target,
        rows_after_duplicates=int(keep.sum()),
        rows_sampled=len(y),
        reason="",
    )
    return row, {
        "id": dataset_id,
        "name": row["name"],
        "family": family,
        "url": row["url"],
        "license": row["license"],
        "data_url": row["data_url"],
        "sha256": raw_hash,
        "features": feature_names,
        "target": selected_target,
        "x": x,
        "y": y,
        "original_rows": original_rows,
        "source_row_count": len(frame),
        "rows_after_duplicates": int(keep.sum()),
    }


def split_dataset(dataset):
    x, y = dataset["x"], dataset["y"]
    indices = np.arange(len(y))
    train_idx, hold_idx = train_test_split(
        indices, test_size=0.4, stratify=y, random_state=SEED
    )
    probe_idx, score_idx = train_test_split(
        hold_idx, test_size=0.5, stratify=y[hold_idx], random_state=SEED
    )
    train_rows = dataset["original_rows"][train_idx]
    probe_rows = dataset["original_rows"][probe_idx]
    score_rows = dataset["original_rows"][score_idx]
    if (
        np.intersect1d(train_rows, probe_rows).size
        or np.intersect1d(train_rows, score_rows).size
        or np.intersect1d(probe_rows, score_rows).size
    ):
        raise AssertionError(f"Original row overlap in dataset {dataset['id']}")
    parts = {
        "train": y[train_idx],
        "probe": y[probe_idx],
        "score": y[score_idx],
    }
    if any(pd.Series(labels).value_counts().min() < 10 for labels in parts.values()):
        raise ValueError("A class has fewer than 10 rows in a train/probe/score partition")
    return {
        "train_idx": train_idx,
        "probe_idx": probe_idx,
        "score_idx": score_idx,
        "train_rows": train_rows,
        "probe_rows": probe_rows,
        "score_rows": score_rows,
        "row_overlap_checked": True,
    }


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
        replacement = train_x[row_draws, column_draws]
        changed[mask] = replacement[mask]
    elif family == "spike":
        signs = rng.choice((-1.0, 1.0), size=eval_x.shape)
        replacement = eval_x + signs * (5 * train_x.std(axis=0))
        changed[mask] = replacement[mask]
    else:
        raise ValueError(f"Unknown corruption family: {family}")
    return changed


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
    raise ValueError(f"Unknown model: {model_name}")


def source_profiles(bank, model_name):
    conditions = [(row["family"], row["rate"]) for row in bank["conditions"]]
    source_ids = [row["id"] for row in bank["sources"]]
    values = [row["profiles"][model_name] for row in bank["sources"]]
    columns = pd.MultiIndex.from_tuples(conditions, names=("family", "rate"))
    return pd.DataFrame(values, index=source_ids, columns=columns)


def assemble_panel(previous_ids, audit):
    CACHE.mkdir(exist_ok=True)
    selected = []
    for dataset_id, family, target in PANEL + REPLACEMENTS:
        if len(selected) == 8:
            audit.append(
                {
                    "id": dataset_id,
                    "family": family,
                    "status": "not_attempted",
                    "name": "",
                    "url": f"https://archive.ics.uci.edu/dataset/{dataset_id}",
                    "license": "",
                    "data_url": "",
                    "sha256": "",
                    "rows_downloaded": "",
                    "features": "",
                    "classes": "",
                    "reason": "Eight eligible datasets were already obtained",
                }
            )
            continue
        row, dataset = fetch_record(dataset_id, family, target, previous_ids)
        if dataset is not None:
            try:
                split = split_dataset(dataset)
                dataset["split"] = split
                dataset["class_counts"] = {
                    str(label): int(count)
                    for label, count in zip(*np.unique(dataset["y"], return_counts=True))
                }
                row["status"] = "included"
                row["reason"] = ""
                selected.append(dataset)
            except ValueError as error:
                row["status"] = "excluded"
                row["reason"] = f"Split eligibility failed: {error}"
            except AssertionError:
                raise
        audit.append(row)
    return selected


def prepare_pair(dataset, model_name, bank):
    split = dataset["split"]
    train_x = dataset["x"][split["train_idx"]]
    train_y = dataset["y"][split["train_idx"]]
    probe_x = dataset["x"][split["probe_idx"]]
    probe_y = dataset["y"][split["probe_idx"]]
    score_x = dataset["x"][split["score_idx"]]
    score_y = dataset["y"][split["score_idx"]]
    model = make_model(model_name)
    fit_start = time.perf_counter()
    model.fit(train_x, train_y)
    fit_seconds = time.perf_counter() - fit_start

    probe_start = time.perf_counter()
    probe_clean = 100 * balanced_accuracy_score(probe_y, model.predict(probe_x))
    probe_dirty_x = corrupt(
        train_x,
        probe_x,
        PROBE[0],
        PROBE[1],
        condition_seed(PROBE_SEED, dataset["id"], model_name, 0),
    )
    probe_corrupted = 100 * balanced_accuracy_score(probe_y, model.predict(probe_dirty_x))
    probe_drop = probe_clean - probe_corrupted
    probe_seconds = time.perf_counter() - probe_start

    predictions = forecast(source_profiles(bank, model_name), probe_drop)
    conditions = [(row["family"], row["rate"]) for row in bank["conditions"]]
    probe_index = conditions.index(PROBE)
    remaining = [i for i in range(len(conditions)) if i != probe_index]
    forecast_rows = []
    for method in METHODS:
        values = np.asarray(predictions[method], dtype=float)
        if len(values) != len(remaining):
            raise AssertionError(f"{method} returned {len(values)} forecasts, expected eight")
        for condition_index, value in zip(remaining, values):
            family, rate = conditions[condition_index]
            forecast_rows.append(
                {
                    "id": dataset["id"],
                    "name": dataset["name"],
                    "dataset_family": dataset["family"],
                    "model": model_name,
                    "method": method,
                    "condition_family": family,
                    "rate": rate,
                    "forecast": float(value),
                    "probe_drop": float(probe_drop),
                    "probe_clean_balanced_accuracy": float(probe_clean),
                    "probe_corrupted_balanced_accuracy": float(probe_corrupted),
                }
            )
    return {
        "dataset": dataset,
        "model_name": model_name,
        "model": model,
        "train_x": train_x,
        "score_x": score_x,
        "score_y": score_y,
        "fit_seconds": fit_seconds,
        "probe_seconds": probe_seconds,
        "probe_drop": float(probe_drop),
        "forecast_rows": forecast_rows,
        "score_rows": split["score_rows"],
        "probe_rows": split["probe_rows"],
        "train_rows": split["train_rows"],
    }


def score_pair(prepared, bank):
    model = prepared["model"]
    train_x = prepared["train_x"]
    score_x = prepared["score_x"]
    score_y = prepared["score_y"]
    model_name = prepared["model_name"]
    dataset = prepared["dataset"]
    conditions = [(row["family"], row["rate"]) for row in bank["conditions"]]
    started = time.perf_counter()
    clean = 100 * balanced_accuracy_score(score_y, model.predict(score_x))
    outcome_rows = []
    for condition_index, (family, rate) in enumerate(conditions):
        dirty_x = corrupt(
            train_x,
            score_x,
            family,
            rate,
            condition_seed(SCORE_SEED, dataset["id"], model_name, condition_index),
        )
        corrupted = 100 * balanced_accuracy_score(score_y, model.predict(dirty_x))
        outcome_rows.append(
            {
                "id": dataset["id"],
                "name": dataset["name"],
                "dataset_family": dataset["family"],
                "model": model_name,
                "condition_family": family,
                "rate": rate,
                "clean_balanced_accuracy": clean,
                "corrupted_balanced_accuracy": corrupted,
                "drop": clean - corrupted,
                "mask_seed_root": SCORE_SEED,
            }
        )
    full_suite_seconds = time.perf_counter() - started
    timing = {
        "id": dataset["id"],
        "name": dataset["name"],
        "dataset_family": dataset["family"],
        "model": model_name,
        "fit_seconds": prepared["fit_seconds"],
        "probe_seconds": prepared["probe_seconds"],
        "full_nine_condition_suite_seconds": full_suite_seconds,
        "probe_to_suite_ratio": (
            full_suite_seconds / prepared["probe_seconds"]
            if prepared["probe_seconds"] > 0
            else np.nan
        ),
        "train_rows": len(prepared["train_rows"]),
        "probe_rows": len(prepared["probe_rows"]),
        "score_rows": len(prepared["score_rows"]),
        "row_overlap_checked": True,
    }
    return outcome_rows, timing


def summarize(forecasts, outcomes):
    forecast_frame = pd.DataFrame(forecasts)
    outcome_frame = pd.DataFrame(outcomes)
    if forecast_frame.empty or outcome_frame.empty:
        return [], [], []
    probe_condition = outcome_frame[
        (outcome_frame["condition_family"] == PROBE[0])
        & (outcome_frame["rate"] == PROBE[1])
    ]
    score_outcomes = outcome_frame[
        ~(
            (outcome_frame["condition_family"] == PROBE[0])
            & (outcome_frame["rate"] == PROBE[1])
        )
    ]
    score_frame = score_outcomes.merge(
        forecast_frame,
        on=["id", "name", "dataset_family", "model", "condition_family", "rate"],
        how="left",
        validate="one_to_many",
    )
    if score_frame["method"].isna().any():
        raise AssertionError("A scored forecast condition has no saved prediction")
    scoring_forecasts = score_frame
    task_rows = []
    priority_rows = []
    for keys, group in scoring_forecasts.groupby(
        ["id", "name", "dataset_family", "model", "method"], sort=False
    ):
        dataset_id, name, family, model_name, method = keys
        if len(group) != 8:
            raise AssertionError(f"Expected eight score rows for {keys}, got {len(group)}")
        truth = group["drop"].to_numpy(dtype=float)
        pred = group["forecast"].to_numpy(dtype=float)
        chosen = int(np.argmax(pred))
        actual_best = float(np.max(truth))
        task_rows.append(
            {
                "id": dataset_id,
                "name": name,
                "dataset_family": family,
                "model": model_name,
                "method": method,
                "mae": float(np.mean(np.abs(pred - truth))),
                "next_test_top1": int(chosen == int(np.argmax(truth))),
                "next_test_regret": actual_best - float(truth[chosen]),
            }
        )
        probe_drop = float(
            probe_condition[
                (probe_condition["id"] == dataset_id)
                & (probe_condition["model"] == model_name)
            ]["drop"].iloc[0]
        )
        all_drops = pd.concat(
            [
                group["drop"],
                pd.Series([probe_drop], name="drop"),
            ],
            ignore_index=True,
        ).to_numpy(dtype=float)
        priority_rows.append(
            {
                "id": dataset_id,
                "name": name,
                "dataset_family": family,
                "model": model_name,
                "method": method,
                "probe_is_most_damaging_of_nine": int(
                    probe_drop >= float(np.max(all_drops))
                ),
                "probe_damage_rank_of_nine": int(
                    1 + np.sum(all_drops > probe_drop)
                ),
            }
        )

    summary_rows = []
    uncertainty_rows = []
    task_frame = pd.DataFrame(task_rows)
    for model_name, model_tasks in task_frame.groupby("model"):
        means = model_tasks.groupby("method")["mae"].mean().to_dict()
        for method in METHODS:
            row = {
                "model": model_name,
                "method": method,
                "dataset_count": int(model_tasks["id"].nunique()),
                "family_count": int(model_tasks["dataset_family"].nunique()),
                "mean_absolute_forecast_error": float(means[method]),
                "relative_reduction_vs_pool_pct": (
                    100 * (1 - means[method] / means["pool"])
                    if means["pool"] != 0
                    else np.nan
                ),
                "relative_reduction_vs_offset_pct": (
                    100 * (1 - means[method] / means["offset"])
                    if means["offset"] != 0
                    else np.nan
                ),
                "mean_next_test_top1": float(
                    model_tasks[model_tasks["method"] == method]["next_test_top1"].mean()
                ),
                "mean_next_test_regret": float(
                    model_tasks[model_tasks["method"] == method]["next_test_regret"].mean()
                ),
            }
            summary_rows.append(row)
        task_subset = model_tasks.pivot(
            index=["id", "dataset_family"], columns="method", values="mae"
        ).reset_index()
        family_groups = {
            family: frame[["pool", "offset", "probe_match"]].to_numpy(dtype=float)
            for family, frame in task_subset.groupby("dataset_family")
        }
        family_names = list(family_groups)
        comparisons = (
            ("offset_vs_pool", "pool", "offset"),
            ("probe_match_vs_pool", "pool", "probe_match"),
            ("probe_match_vs_offset", "offset", "probe_match"),
        )
        rng = np.random.default_rng(20261204)
        samples = []
        for _ in range(10_000):
            selected_families = rng.choice(family_names, size=len(family_names), replace=True)
            values = np.concatenate([family_groups[name] for name in selected_families], axis=0)
            samples.append(values.mean(axis=0))
        samples = np.asarray(samples)
        all_values = task_subset[["pool", "offset", "probe_match"]].to_numpy(dtype=float)
        overall = all_values.mean(axis=0)
        for comparison, baseline, challenger in comparisons:
            base_index = METHODS.index(baseline)
            challenger_index = METHODS.index(challenger)
            point = (
                100 * (1 - overall[challenger_index] / overall[base_index])
                if overall[base_index] != 0
                else np.nan
            )
            bootstrap = (
                100 * (1 - samples[:, challenger_index] / samples[:, base_index])
                if np.all(samples[:, base_index] != 0)
                else np.full(len(samples), np.nan)
            )
            uncertainty_rows.append(
                {
                    "model": model_name,
                    "comparison": comparison,
                    "relative_mae_reduction_pct": point,
                    "ci95_lower_pct": float(np.nanpercentile(bootstrap, 2.5)),
                    "ci95_upper_pct": float(np.nanpercentile(bootstrap, 97.5)),
                    "dataset_count": int(task_subset["id"].nunique()),
                    "family_count": len(family_names),
                    "interval_scope": "exploratory; fewer than 10 families"
                    if len(family_names) < 10
                    else "family-cluster percentile bootstrap",
                    "resamples": 10_000,
                    "bootstrap_seed": 20261204,
                }
            )
    return task_rows, summary_rows, uncertainty_rows, priority_rows


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    bank = json.loads((ROOT / "replication" / "source_bank.json").read_text(encoding="utf-8"))
    conditions = [(row["family"], row["rate"]) for row in bank["conditions"]]
    if len(conditions) != 9 or conditions.count(PROBE) != 1:
        raise ValueError("Published source bank does not contain the frozen nine conditions")
    previous = prior_ids()
    audit = []
    datasets = assemble_panel(previous, audit)
    write_csv(out / "dataset_audit.csv", audit)
    included = {dataset["id"]: dataset for dataset in datasets}
    fingerprints = []
    for row in audit:
        if not row.get("sha256"):
            continue
        fingerprint = {
            key: row.get(key, "")
            for key in ("id", "name", "family", "status", "url", "license",
                        "data_url", "sha256", "rows_downloaded", "features", "target")
        }
        dataset = included.get(row["id"])
        if dataset is not None:
            fingerprint.update(
                rows_sampled=len(dataset["y"]),
                rows_after_duplicates=dataset["rows_after_duplicates"],
                classes=dataset["class_counts"],
                feature_names=dataset["features"],
                original_rows_sha256=sha256(
                    dataset["original_rows"].astype("<i8").tobytes()
                ),
            )
        fingerprints.append(fingerprint)
    atomic_json(out / "fingerprints.json", fingerprints)
    protocol_hash = sha256((ROOT / "PROSPECTIVE_PROTOCOL.md").read_bytes())
    run_metadata = {
        "started_utc": utc_now(),
        "protocol_sha256": protocol_hash,
        "protocol_commits": ["3ca4a37", "6b30fe9"],
        "python": platform.python_version(),
        "packages": {
            package: version(package)
            for package in ("numpy", "pandas", "scikit-learn", "requests", "threadpoolctl")
        },
        "eligible_dataset_count": len(datasets),
        "eligible_ids": [dataset["id"] for dataset in datasets],
        "budget_seconds_after_downloads": MAX_SECONDS,
        "status": "preparing_forecasts",
    }
    atomic_json(out / "run_metadata.json", run_metadata)

    start = time.monotonic()
    prepared = []
    forecasts = []
    incomplete = []
    for dataset in datasets:
        for model_name in MODELS:
            if time.monotonic() - start >= MAX_SECONDS:
                incomplete.append(
                    {"id": dataset["id"], "model": model_name, "reason": "30-minute budget reached"}
                )
                break
            pair = prepare_pair(dataset, model_name, bank)
            prepared.append(pair)
            forecasts.extend(pair["forecast_rows"])
        if time.monotonic() - start >= MAX_SECONDS:
            break
    if not forecasts:
        raise RuntimeError("The fixed compute budget expired before any forecasts were produced")

    forecast_path = out / "forecasts.csv"
    write_csv(forecast_path, forecasts)
    forecast_digest = sha256(forecast_path.read_bytes())
    atomic_json(
        out / "forecast_checkpoint.json",
        {
            "saved_utc": utc_now(),
            "sha256": forecast_digest,
            "rows": len(forecasts),
            "ids": sorted({int(row["id"]) for row in forecasts}),
            "models": sorted({row["model"] for row in forecasts}),
            "outcome_measurement_started": False,
        },
    )
    run_metadata["forecasts_saved_before_scoring_utc"] = utc_now()
    run_metadata["forecasts_sha256_before_scoring"] = forecast_digest
    run_metadata["status"] = "scoring"
    atomic_json(out / "run_metadata.json", run_metadata)

    outcomes = []
    timings = []
    scored_pairs = []
    for pair in prepared:
        if time.monotonic() - start >= MAX_SECONDS:
            incomplete.append(
                {
                    "id": pair["dataset"]["id"],
                    "model": pair["model_name"],
                    "reason": "30-minute budget reached before scoring pair",
                }
            )
            continue
        pair_outcomes, timing = score_pair(pair, bank)
        outcomes.extend(pair_outcomes)
        timings.append(timing)
        scored_pairs.append((pair["dataset"]["id"], pair["model_name"]))
        write_csv(out / "outcomes.csv", outcomes)
        write_csv(out / "timing.csv", timings)
    if not outcomes:
        raise RuntimeError("No scoring outcomes completed within the compute budget")

    task_rows, summary_rows, uncertainty_rows, priority_rows = summarize(
        forecasts, outcomes
    )
    write_csv(out / "by_dataset.csv", task_rows)
    write_csv(out / "summary.csv", summary_rows)
    write_csv(out / "uncertainty.csv", uncertainty_rows)
    write_csv(out / "prioritization.csv", priority_rows)
    run_metadata.update(
        completed_utc=utc_now(),
        elapsed_seconds=round(time.monotonic() - start, 3),
        status="completed" if not incomplete else "partial",
        scored_pairs=[{"id": dataset_id, "model": model} for dataset_id, model in scored_pairs],
        incomplete=incomplete,
        forecasts_sha256_after_scoring=sha256(forecast_path.read_bytes()),
        forecast_file_unchanged_during_scoring=(
            forecast_digest == sha256(forecast_path.read_bytes())
        ),
    )
    atomic_json(out / "run_metadata.json", run_metadata)
    print(pd.DataFrame(summary_rows).round(3).to_string(index=False))
    print(
        f"Included {len(datasets)} dataset(s), scored {len(scored_pairs)} pairs; "
        f"elapsed {run_metadata['elapsed_seconds']:.1f}s"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "prospective")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        main(args.out)
