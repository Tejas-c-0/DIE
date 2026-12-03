# Project DIE · Data Immunity Engine

Can we forecast how much accuracy a classifier will lose on a new dataset before running corruption tests on that dataset? DIE stores the measured damage on previous datasets and tests whether similarity helps choose which past measurements to trust.

![Diagram showing source profiles and clean target signatures entering a forecast before the target is scored](assets/workflow.png)

## Research log · 3 December 2026

- **Pilot.** Four public datasets, five splits and nine corruption conditions. Choosing the nearest dataset produced 11.97 points of mean absolute forecast error. Averaging all source profiles gave 9.48. [Executed notebook](Research%20notebook.ipynb) · [Pilot report and prior work](Research%20report.md)
- **Development.** Weighting all sources by inverse distance gave 9.456 points on those same tasks, a 0.30% relative reduction from pooling. This motivated testing the rule on new targets. [Extension notebook](Extension%20notebook.ipynb) · [Development report](Development%20report.md)
- **Timed replication launched.** The local CPU run began at 14:13 IST. Seven source tasks supply historical profiles and eight held-out UCI tasks supply the evaluation panel. The 30-minute budget repeats paired logistic-regression and random-forest experiments. [Frozen protocol](PROTOCOL.md) · [UCI dataset records and fingerprints](dataset_manifest.json)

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
python prepare_data.py
python train_timed.py --seconds 1800 --out timed-run
~~~

Dataset downloads use UCI's public API. The manifest records the dataset pages, DOI where available, raw-file hashes and exclusions. The timed run keeps raw data in a local cache. It trains only on the training rows and evaluates synthetic changes in serving inputs. The model and loss forecast both depend on the selected classifier and fault conditions.

## Research scope

The pilot tested an established transfer strategy applied to vulnerability profiles. Prior work measured error sensitivity and used dataset characteristics to predict loss from missingness. The open question is when similarity improves over a condition-specific average on unfamiliar datasets. The January 1 target calls for a larger independent panel. [Literature review and next steps](Research%20report.md)
