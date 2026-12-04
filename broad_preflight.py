"""Metadata, license, lineage, and row-support screen for the broader panel."""
import hashlib
import json
import re
from io import BytesIO, StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.io import arff
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "broad_preflight"
CACHE = ROOT / ".broad-dataset-cache"
API = "https://www.openml.org/api/v1/json"
CAP = 2400
SAMPLE_SEED = 20261204
SPLIT_SEED = 20261203
NUMERIC_TYPES = {"numeric"}
PUBLIC_LICENSES = {
    "Public",
    "public",
    "Public Domain",
    "Public domain",
    "CC0",
    "CC0: Public Domain",
    "CC0-1.0",
    "CC BY 4.0",
    "CC BY-SA",
    "CC-BY",
}

# Candidate order and source families are frozen in BROAD_PANEL_PROTOCOL.md.
CANDIDATES = [
    (46930, "food_microwave_sensing", "Hazelnut spread contaminant detection"),
    (46951, "pumpkin_seed_morphology", "Pumpkin Seeds"),
    (46979, "jm1_software_modules", "JM1"),
    (41150, "miniboone_particle_events", "MiniBooNE"),
    (42769, "higgs_simulated_events", "Higgs"),
    (1460, "keel_banana_synthetic", "banana"),
    (215, "breiman_plane_synthetic", "2dplanes"),
    (1507, "delve_norm_synthetic", "twonorm"),
    (1496, "delve_norm_synthetic", "ringnorm"),
    (1479, "hill_valley_curves", "Hill-Valley"),
    (728, "analcatdata_supreme", "analcatdata_supreme"),
    (46908, "aps_failure", "APSFailure"),
    (46959, "steel_plate_faults", "steel-plates-fault"),
    (40994, "climate_simulation", "climate-model-simulation-crashes"),
    (1475, "theorem_proving", "first-order-theorem-proving"),
    (310, "mammography", "mammography"),
    (1497, "wall_robot_trajectory", "wall-robot-navigation"),
    (1489, "speech_recording", "phoneme"),
    (6332, "cylinder_band_faults", "cylinder-bands"),
    (46916, "insurance_policy", "COIL2000 insurance policies"),
    (46936, "firewall_traffic", "Internet firewall"),
    (46956, "mine_seismic_time_series", "seismic-bumps"),
    (47151, "arizona_trees_space_time", "aztrees3"),
    (47152, "arizona_trees_space_time", "aztrees4"),
    (40983, "remote_sensing_spatial", "wilt"),
    (1494, "qsar_biodegradation", "qsar-biodeg"),
    (46913, "blood_transfusion", "blood-transfusion-service-center"),
    (46921, "pima_diabetes", "diabetes"),
    (46941, "maternal_health_risk", "maternal_health_risk"),
    (46950, "company_bankruptcy", "polish_companies_bankruptcy"),
    (46962, "company_bankruptcy", "taiwanese_bankruptcy_prediction"),
    (47153, "spam", "spam"),
    (47154, "speech_recording", "vowel"),
    (47155, "waveform", "waveform"),
    (40665, "musk_conformations", "clean1"),
    (40666, "musk_conformations", "clean2"),
    (48183, "ivf_clinic", "us-ivf-clinic-price-check"),
    (4532, "higgs_simulated_events", "higgs"),
    (23512, "higgs_simulated_events", "higgs"),
]

# Source-level hazards are reviewed before any download or outcome measurement.
GROUP_REVIEW = {
    728: "Original source and observation unit are undocumented; exclude because court/person repetition cannot be ruled out.",
    40994: "Three simulation ensembles are described; batch identifiers are deactivated in this version, so group-disjoint partitions cannot be verified.",
    1475: "Dynamic theorem features may repeat theorem instances; no problem/group identifier is available for group-disjoint partitions.",
    310: "Source and patient/mammogram grouping are undocumented; cannot rule out repeated patients.",
    1497: "Wall-following sensor rows come from robot trajectories; no run/trajectory key is retained.",
    1489: "Phoneme rows are frames from speech recordings; speaker/recording group IDs are not retained.",
    46936: "Firewall traffic observations may repeat connections/users over time; no flow/time grouping key is retained.",
    46956: "Mine seismic measurements are temporally related; the data do not retain a safe time/group split key.",
    47151: "SOAK tree data is explicitly time/space-subset data; no group key supports the fixed row split.",
    47152: "Alternate task/version of aztrees3, with shared time/space data lineage.",
    40983: "Land-cover pixels are spatial samples; no tile/site identifier supports a spatially disjoint split.",
    46950: "Company/year bankruptcy records can repeat companies and overlap the earlier Taiwan bankruptcy task family.",
    46962: "Same Taiwan bankruptcy task already appears in the earlier external DIE manifest.",
    47154: "Vowel data contains repeated speaker/recording observations; no speaker grouping key is retained.",
    40665: "Derived from Musk conformations; multiple rows may share one molecule.",
    40666: "Alternate Musk-derived dataset with repeated molecule/conformation lineage.",
    48183: "One row per clinic, but only one numeric feature and seven categorical fields; fails numeric predictor rule.",
}

# Map OpenML IDs to UCI IDs where the linked records document the underlying task.
SOURCE_UCI_ID = {
    46913: 176,
    46921: 34,
    46941: 863,
    46950: 572,
    46962: 572,
    47153: 94,
    47155: 107,
    1494: 508,
    728: None,
    40994: None,
    1475: None,
    310: None,
    1497: None,
    1489: None,
    6332: None,
    46916: None,
    46936: None,
    46956: None,
    47151: None,
    47152: None,
    40983: None,
    40665: None,
    40666: None,
    48183: None,
    4532: 280,
    23512: 280,
    42769: 280,
    41150: 199,
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def normal_name(value):
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def prior_sources():
    ids = set()
    names = set()
    for path in (
        ROOT / "dataset_manifest.json",
        ROOT / "external" / "manifest.json",
        ROOT / "prospective" / "dataset_audit.csv",
    ):
        if not path.exists():
            continue
        if path.suffix == ".csv":
            records = pd.read_csv(path).to_dict("records")
        else:
            records = json.loads(path.read_text(encoding="utf-8"))
        for row in records:
            if row.get("id") not in (None, ""):
                try:
                    ids.add(int(row["id"]))
                except (TypeError, ValueError):
                    pass
            if row.get("name"):
                names.add(normal_name(row["name"]))
    bank = json.loads((ROOT / "replication" / "source_bank.json").read_text(encoding="utf-8"))
    ids.update(int(row["id"]) for row in bank["sources"])
    names.update(
        {
            normal_name("Iris"),
            normal_name("Wine"),
            normal_name("Breast Cancer Wisconsin"),
            normal_name("Digits"),
        }
    )
    return ids, names


def lineage_overlap(dataset_id, dataset_name, description, previous_ids, previous_names):
    source_id = SOURCE_UCI_ID.get(dataset_id)
    if source_id is not None and source_id in previous_ids:
        return f"Source UCI record {source_id} was already in an earlier DIE manifest or source bank."
    normalized = normal_name(dataset_name)
    exact_names = {
        normal_name("Blood Transfusion Service Center"): "Blood Transfusion Service Center",
        normal_name("diabetes"): "Pima Diabetes candidate in earlier DIE preflight",
        normal_name("maternal_health_risk"): "Maternal Health Risk target in PR #1",
        normal_name("taiwanese_bankruptcy_prediction"): "Taiwanese Bankruptcy Prediction target in earlier external DIE panel",
        normal_name("spam"): "Spambase source task",
        normal_name("waveform"): "Waveform target task in earlier external DIE panel",
    }
    if normalized in exact_names:
        return exact_names[normalized]
    source_ids = [
        int(match)
        for match in re.findall(r"(?:dataset|data)/(\d+)", description, flags=re.IGNORECASE)
    ]
    for source_id in source_ids:
        if source_id in previous_ids:
            return f"Description links to previously used or audited source record {source_id}."
    if normalized in previous_names:
        return f"Dataset name {dataset_name!r} matches an earlier DIE task."
    return ""


def decode_labels(values):
    result = []
    for value in values:
        if isinstance(value, bytes):
            result.append(value.decode("utf-8", errors="strict"))
        elif isinstance(value, np.generic):
            result.append(value.item())
        else:
            result.append(value)
    return np.asarray(result)


def class_counts(y):
    labels, counts = np.unique(y, return_counts=True)
    return {str(label): int(count) for label, count in zip(labels, counts)}


def split_audit(x, y, original_rows):
    if len(y) > CAP:
        kept, _ = train_test_split(
            np.arange(len(y)),
            train_size=CAP,
            stratify=y,
            random_state=SAMPLE_SEED,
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
    if (
        np.intersect1d(train_rows, probe_rows).size
        or np.intersect1d(train_rows, score_rows).size
        or np.intersect1d(probe_rows, score_rows).size
    ):
        raise AssertionError("Original row IDs overlap across the frozen partitions")
    partitions = {
        "train": y[train_idx],
        "probe": y[probe_idx],
        "score": y[score_idx],
    }
    support = {
        name: {
            "rows": int(len(labels)),
            "class_counts": class_counts(labels),
            "minimum_class_rows": int(pd.Series(labels).value_counts().min()),
        }
        for name, labels in partitions.items()
    }
    rows_digest = {
        name: sha256(original_rows[idx].astype("<i8").tobytes())
        for name, idx in (
            ("train", train_idx),
            ("probe", probe_idx),
            ("score", score_idx),
        )
    }
    return {
        "x": x,
        "y": y,
        "original_rows": original_rows,
        "support": support,
        "row_hashes": rows_digest,
        "row_overlap_checked": True,
    }


def fetch_candidate(dataset_id, family, previous_ids, previous_names):
    record = {
        "openml_id": dataset_id,
        "family": family,
        "status": "excluded",
        "name": "",
        "version": "",
        "openml_url": f"https://www.openml.org/d/{dataset_id}",
        "original_source_url": "",
        "download_url": "",
        "download_format": "",
        "license": "",
        "license_interpretation": "",
        "sha256": "",
        "original_source_rows": "",
        "rows_after_dedup": "",
        "sampled_rows": "",
        "features": "",
        "classes": "",
        "registry_class_count": "",
        "target": "",
        "prior_overlap_review": "",
        "independence_review": GROUP_REVIEW.get(dataset_id, "No repeated patient/recording/time-series key identified in the registry record; review source description before acceptance."),
        "partition_support": "",
        "reason": "",
    }
    try:
        response = requests.get(f"{API}/data/{dataset_id}", timeout=30)
        response.raise_for_status()
        metadata = response.json().get("data_set_description", {})
        response = requests.get(f"{API}/data/features/{dataset_id}", timeout=30)
        response.raise_for_status()
        feature_rows = response.json().get("data_features", {}).get("feature", [])
        response = requests.get(f"{API}/data/qualities/{dataset_id}", timeout=30)
        response.raise_for_status()
        qualities = response.json().get("data_qualities", {}).get("quality", [])
    except (requests.RequestException, ValueError) as error:
        record["reason"] = f"Metadata request failed: {type(error).__name__}: {error}"
        return record, None
    if not metadata:
        record["reason"] = "OpenML returned no dataset description"
        return record, None

    record["name"] = metadata.get("name", "")
    record["version"] = metadata.get("version", "")
    record["download_url"] = metadata.get("parquet_url") or metadata.get("url", "")
    record["download_format"] = "parquet" if metadata.get("parquet_url") else metadata.get("format", "")
    record["license"] = metadata.get("licence", "")
    record["original_source_url"] = metadata.get("original_data_url", "")
    if not record["original_source_url"]:
        description_match = re.search(
            r"\*\*Source\*\*:\s*([^\n]+)|Original Data Source:\s*([^\n]+)",
            metadata.get("description", ""),
            flags=re.IGNORECASE,
        )
        if description_match:
            record["original_source_url"] = next(
                (value.strip() for value in description_match.groups() if value), ""
            )
    record["license_interpretation"] = (
        "OpenML literal 'Public'; not a standard license; raw data will not be redistributed."
        if record["license"] in {"Public", "public"}
        else "OpenML declared license; preserve attribution and terms."
    )
    registry_classes = next(
        (
            quality.get("value")
            for quality in qualities
            if quality.get("name") == "NumberOfClasses"
        ),
        None,
    )
    record["registry_class_count"] = registry_classes
    if metadata.get("visibility") != "public":
        record["reason"] = f"Registry visibility is {metadata.get('visibility')!r}, not public"
        return record, None
    if record["license"] not in PUBLIC_LICENSES:
        record["reason"] = f"Unrecognized or missing OpenML license declaration: {record['license']!r}"
        return record, None
    overlap = lineage_overlap(
        dataset_id,
        record["name"],
        metadata.get("description", ""),
        previous_ids,
        previous_names,
    )
    record["prior_overlap_review"] = overlap or "No exact/related prior DIE source identified."
    if overlap:
        record["reason"] = overlap
        return record, None
    if dataset_id in GROUP_REVIEW:
        record["reason"] = GROUP_REVIEW[dataset_id]
        return record, None
    try:
        if registry_classes is None or float(registry_classes) < 2:
            record["reason"] = (
                "OpenML does not declare at least two classes "
                f"(NumberOfClasses={registry_classes!r})"
            )
            return record, None
    except (TypeError, ValueError):
        record["reason"] = f"Invalid OpenML NumberOfClasses value: {registry_classes!r}"
        return record, None

    task = metadata.get("task", metadata.get("task_type", ""))
    if not record["download_url"]:
        record["reason"] = "OpenML did not provide a downloadable dataset URL"
        return record, None
    feature_rows = [
        row
        for row in feature_rows
        if row.get("is_target") != "true"
        and row.get("is_ignore") != "true"
        and row.get("is_row_identifier") != "true"
    ]
    record["features"] = len(feature_rows)
    target_name = metadata.get("default_target_attribute", "")
    record["target"] = target_name
    if len(feature_rows) < 2 or len(feature_rows) > 200:
        record["reason"] = f"Requires 2-200 predictors; metadata lists {len(feature_rows)}"
        return record, None
    nonnumeric = [
        f"{row.get('name')} ({row.get('data_type')})"
        for row in feature_rows
        if row.get("data_type") not in NUMERIC_TYPES
    ]
    if nonnumeric:
        record["reason"] = f"Contains nonnumeric predictors: {nonnumeric}"
        return record, None
    if not target_name:
        record["reason"] = "No default target is declared"
        return record, None

    try:
        response = requests.get(record["download_url"], timeout=180)
        response.raise_for_status()
        content = response.content
        record["sha256"] = sha256(content)
        CACHE.mkdir(exist_ok=True)
        suffix = ".parquet" if record["download_format"] == "parquet" else ".arff"
        (CACHE / f"{dataset_id}-{record['sha256']}{suffix}").write_bytes(content)
        if record["download_format"] == "parquet":
            frame = pd.read_parquet(BytesIO(content))
        else:
            frame = pd.DataFrame(
                arff.loadarff(StringIO(content.decode("utf-8")))[0]
            )
    except (requests.RequestException, ValueError, OSError, ImportError) as error:
        record["reason"] = f"Dataset download/parse failed: {type(error).__name__}: {error}"
        return record, None
    columns = list(frame.columns)
    feature_names = [row["name"] for row in feature_rows]
    if target_name not in columns or any(name not in columns for name in feature_names):
        record["reason"] = "Downloaded ARFF does not contain all declared predictors and target"
        return record, None
    try:
        x = np.column_stack([np.asarray(frame[name], dtype=float) for name in feature_names])
        y = decode_labels(frame[target_name].to_numpy())
    except (TypeError, ValueError) as error:
        record["reason"] = f"Declared numeric feature/target conversion failed: {error}"
        return record, None
    record["original_source_rows"] = int(len(y))
    if not np.isfinite(x).all():
        record["reason"] = "Predictors contain missing or non-finite values"
        return record, None
    if pd.isna(y).any():
        record["reason"] = "Target contains missing values"
        return record, None
    counts = pd.Series(y).value_counts()
    record["classes"] = class_counts(y)
    if len(counts) < 2:
        record["reason"] = "Fewer than two observed classes"
        return record, None
    if int(counts.min()) < 10:
        record["reason"] = "At least one class has fewer than 10 original rows"
        return record, None

    original_rows = np.arange(len(y), dtype=np.int64)
    _, inverse, frequencies = np.unique(x, axis=0, return_inverse=True, return_counts=True)
    keep = frequencies[inverse] == 1
    x, y, original_rows = x[keep], y[keep], original_rows[keep]
    record["rows_after_dedup"] = int(len(y))
    if len(y) < 30:
        record["reason"] = "Fewer than 30 rows remain after removing repeated feature vectors"
        return record, None
    counts = pd.Series(y).value_counts()
    if int(counts.min()) < 4:
        record["reason"] = "A class has fewer than four rows after de-duplication"
        return record, None
    try:
        split = split_audit(x, y, original_rows)
    except ValueError as error:
        record["reason"] = f"Stratified sample/split failed: {error}"
        return record, None
    except AssertionError:
        raise
    record["sampled_rows"] = int(len(split["y"]))
    record["partition_support"] = json.dumps(split["support"], sort_keys=True)
    failing = [
        name
        for name, value in split["support"].items()
        if value["minimum_class_rows"] < 10
    ]
    if failing:
        record["reason"] = f"At least one class has fewer than 10 rows in {', '.join(failing)} split"
        return record, None
    record["status"] = "eligible_candidate"
    record["reason"] = ""
    split.update(
        {
            "id": dataset_id,
            "family": family,
            "name": record["name"],
            "version": record["version"],
            "license": record["license"],
            "openml_url": record["openml_url"],
            "download_url": record["download_url"],
            "original_source_url": record["original_source_url"],
            "sha256": record["sha256"],
            "feature_names": feature_names,
            "target_name": target_name,
            "description": metadata.get("description", ""),
        }
    )
    return record, split


def main():
    OUT.mkdir(exist_ok=True)
    previous_ids, previous_names = prior_sources()
    audit = []
    eligible = []
    seen_families = set()
    for dataset_id, family, _label in CANDIDATES:
        row, candidate = fetch_candidate(dataset_id, family, previous_ids, previous_names)
        if candidate is not None:
            if family in seen_families:
                row["status"] = "excluded"
                row["reason"] = "Related dataset in this family was already screened; no extra family credit."
                candidate = None
            elif len(eligible) >= 12:
                row["status"] = "not_attempted"
                row["reason"] = "Twelve independent eligible families were already obtained."
                candidate = None
            else:
                row["status"] = "included"
                seen_families.add(family)
                eligible.append(candidate)
        audit.append(row)
        print(f"{row['openml_id']} {row['name']}: {row['status']} {row['reason']}")
    if not audit:
        raise RuntimeError("Preflight produced no candidate records")
    pd.DataFrame(audit).to_csv(OUT / "eligibility_audit.csv", index=False)
    panel = []
    for dataset in eligible:
        panel.append(
            {
                key: value
                for key, value in dataset.items()
                if key not in {"x", "y", "original_rows", "support", "row_hashes"}
            }
            | {
                "rows_sampled": len(dataset["y"]),
                "class_counts": class_counts(dataset["y"]),
                "partition_support": dataset["support"],
                "partition_row_sha256": dataset["row_hashes"],
                "row_overlap_checked": True,
            }
        )
    (OUT / "frozen_panel.json").write_text(
        json.dumps(panel, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"Preflight selected {len(panel)} independent dataset family/families.")


if __name__ == "__main__":
    main()
