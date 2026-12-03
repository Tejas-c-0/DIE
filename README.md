# Project DIE · Data Immunity Engine

Can we forecast how much accuracy a classifier will lose on a new dataset before running corruption tests on that dataset? DIE stores the measured damage on previous datasets and tests whether similarity helps choose which past measurements to trust.

![Diagram showing source profiles and clean target signatures entering a forecast before the target is scored](assets/workflow.png)

## Research log · 3 December 2026

- **Pilot.** Four public datasets, five splits and nine corruption conditions. Choosing the nearest dataset produced 11.97 points of mean absolute forecast error. Averaging all source profiles gave 9.48. [Executed notebook](Research%20notebook.ipynb) · [Pilot report and prior work](Research%20report.md)
- **Development.** Weighting all sources by inverse distance gave 9.456 points on those same tasks, a 0.30% relative reduction from pooling. This motivated testing the rule on new targets. [Extension notebook](Extension%20notebook.ipynb) · [Development report](Development%20report.md)
- **Timed replication launched.** The local CPU run began at 14:13 IST. Seven source tasks supply historical profiles and eight held-out UCI tasks supply the evaluation panel. The 30-minute budget repeats paired logistic-regression and random-forest experiments. [Frozen protocol](PROTOCOL.md) · [UCI dataset records and fingerprints](dataset_manifest.json)

- **15-minute checkpoint.** Completed 211 paired splits, 6,330 classifier fits and 30,384 held-out corruption measurements.

- **25-minute checkpoint.** Completed 326 paired splits, 9,780 classifier fits and 46,944 held-out corruption measurements.

## How it works

1. Fit a clean classifier on each source dataset. For three fractions of masked cells (10%, 30%, 50%), replace cells by column medians, independent within-column draws, or signed spikes of five training standard deviations. Measure the change in balanced accuracy on the same test rows.
2. Describe a new training table using its row count and column count on a log scale, its mean absolute feature correlation and its fraction of zeros. Estimate its nine losses from source measurements. Equal weights provide a baseline that already knows the error family and rate.
3. Save every target forecast before scoring that target. Compare forecast and measurement in percentage points. Each target dataset has equal weight. Repeated training splits help quantify split variability.

## Run locally

Python 3.12.7 was used. Install the dependencies in a virtual environment. These commands start a new experiment from the repository root.

~~~sh
python -m pip install -r requirements.txt
python pilot.py --out pilot-rerun
python development.py
python restore_data.py
python train_timed.py --seconds 1800 --out timed-run
~~~

Dataset downloads use UCI's public API. The manifest records the dataset pages, DOI where available, raw-file hashes and exclusions. The timed run keeps raw data in a local cache. It trains only on the training rows and evaluates synthetic changes in serving inputs. The model and loss forecast both depend on the selected classifier and fault conditions.

## Try the saved memory on your own table

The [measured source bank](replication/source_bank.json) contains both classifiers' nine-condition profiles from seed 101. Supply a CSV with a header and only numeric training features. Remove labels and identifier columns. The forecast needs neither target labels nor a paid service.

~~~sh
python forecast.py training_features.csv --model logistic
~~~

Each output row describes a fault family and rate. A value of 8 means an estimated eight-percentage-point loss in balanced accuracy. All three estimates come from the same seven historical tasks. Matching the saved bank against the original first-seed files reproduced all eight targets' forecasts for both classifiers.

## External check on eleven additional datasets

The exact saved seed-101 bank was tested once on 11 further UCI tasks, with all forecasts written before scoring. Equal weighting had slightly lower error for both classifiers. For logistic regression the MAE was 7.739 points with equal weights and 7.761 with similarity weights. For random forests it was 7.314 and 7.390. An independent local replay reproduced all five result CSVs byte for byte. These eleven tasks use a single split each and have their own protocol and estimates.

[Protocol recorded before evaluation](EXTERNAL_PROTOCOL.md) · [Individual task errors](external/by_dataset.csv) · [Eligibility](external/eligibility.csv) · [UCI credits](external/credits.json)

To repeat this separate check, run `python external_check.py --out external-rerun`.

## Dataset coverage

The [dataset audit](replication/dataset_audit.csv) gives counts before and after filtering, and [source credits](replication/credits.json) link to the publishers, creators and licenses. Of 16 downloaded UCI CSVs, 15 entered training. Shuttle fell below the class-support requirement after sampling. All seven source tasks have two classes. Several targets have more. Removing all repeated feature vectors changed the Maternal Health Risk task substantially, leaving 130 rows and two of its original three classes. Its score applies only to that subset. Raw inputs remain available at the linked UCI records.

## Research scope

The pilot tested an established transfer strategy applied to vulnerability profiles. Prior work measured error sensitivity and used dataset characteristics to predict loss from missingness. The open question is when similarity improves over a condition-specific average on unfamiliar datasets. The January 1 target calls for a larger independent panel. [Literature review and next steps](Research%20report.md)
