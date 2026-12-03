# Project DIE | Timed replication and external validation

**3 December 2026 · Local CPU · 14:13:40–18:37:14 IST · ₹0 incremental spend**

Similarity weighting produced 0.99% lower mean absolute forecast error than equal weighting for logistic regression on the primary eight-task panel. It improved 5 of eight tasks. The primary estimate did not meet the specified numerical decision rule. On eleven additional tasks with the published first-seed bank, equal weighting had lower mean error for both classifiers. Broad deployment gains remain unestablished.

## What ran

The budget was 1,800 seconds of active experiment time. The first session stopped after 1,695.141 recorded seconds. A later session resumed at the interrupted forest fit for seed 465. The clock excludes the intervening gap and any uncheckpointed partial fit. The run log preserves both session timestamps. The job finished the last model pair at **1802.53 seconds**. It completed 388 split seeds (101 through 488), each with two model families, seven source datasets and eight disjoint target datasets. The 11,640 classifier fits produced 55,872 target loss measurements and 167,616 target forecasts. Each fit supplied one clean evaluation and nine paired corrupted evaluations. Repeated seeds reuse the same public rows.

The end-to-end timer covers training, prediction, measuring corruption losses and saving records. The seven source identities, preprocessing rules, model settings and forecast methods remained fixed. Each seed rebuilds source profiles from its clean training split. Within a seed and model, forecasts for all targets are saved before evaluating any target. The separate external check instead uses a single, serialized historical bank.

## Results

Mean absolute error is in balanced-accuracy percentage points. Relative gain is 100 × (1 − weighted MAE / pooled MAE). A positive relative gain favors similarity weighting.

| Classifier | Equal weights | Similarity weights | Nearest only | Relative gain | 95% cluster interval |
|---|---:|---:|---:|---:|---|
| Logistic regression | 7.707 | 7.631 | 9.215 | +0.99% | [-0.39%, +3.18%] |
| Random forest | 4.824 | 4.817 | 7.459 | +0.16% | [-5.06%, +3.56%] |

The interval uses 10,000 paired resamples of six target families with all grain/bean morphology tasks clustered together. The eight tasks get equal weight in the point estimate. The interval reflects target-panel variability conditional on these sources. Its calibration is uncertain with six clusters. The rule calls for at least 2% relative reduction and a lower bound above zero. The experiment uses synthetic faults, a convenience sample and random row splits. These estimates describe the named conditions.

### Where weighting helped

For the primary classifier, a negative final-column value means weighting reduced error. Looking across tasks prevents a large average from hiding failures.

| Target | Equal weights | Similarity weights | Nearest only | Weighted minus equal |
|---|---:|---:|---:|---:|
| Landsat Satellite | 14.30 | 13.67 | 15.52 | -0.63 |
| Phishing Websites | 2.85 | 2.85 | 4.48 | -0.01 |
| Diabetic Retinopathy | 4.16 | 4.11 | 4.87 | -0.05 |
| Rice | 2.40 | 3.17 | 9.78 | +0.76 |
| Taiwanese Bankruptcy | 9.35 | 9.41 | 8.03 | +0.06 |
| Dry Bean | 19.02 | 17.85 | 10.54 | -1.17 |
| Raisin | 3.13 | 3.65 | 10.40 | +0.52 |
| Maternal Health Risk | 6.44 | 6.34 | 10.10 | -0.10 |

![Forecast error by dataset and classifier](assets/held-out-errors.png)

### Which error family should be tested first?

Predict the family with the highest average loss across the three severities. Regret measures the loss missed by picking the predicted worst family. For logistic regression the mean regret was 0.653 points with equal weights and 0.653 points with similarity weights. For random forest the corresponding figures were 1.221 and 1.221. Spikes use an intentionally large five-standard-deviation displacement. A strong result on this ranking can depend on that design choice.

![Measured loss by severity and classifier](assets/measured-damage.png)

## Separate external check

The exact seed-101 bank was evaluated prospectively on 11 further UCI tasks after its candidate list and scoring plan were committed. This check used one split and 22 further classifier fits. It produced 198 measurements and 594 forecasts. Similarity weighting increased mean error by 0.29% for logistic regression and 1.04% for random forest. The single-split external design and repeated-split primary design measure different sources of variation. Their estimates are reported separately. [Per-task results](external/by_dataset.csv) · [External protocol](EXTERNAL_PROTOCOL.md)

## Biases and limits

All source datasets are binary classification tasks, while some targets are multiclass. Several domains are sparsely represented. Complete-case numeric eligibility omits messy mixed-type tables. Removing all repeated feature vectors changed the class structure of Maternal Health Risk. The row cap changes class support, and filtering excluded Shuttle from fitting. Some public datasets have richer acquisition, grouping or temporal structure than the row-split evaluation captures. The exact input fingerprints, source credits, included row counts and exclusions support an audit of these choices. [Dataset audit](replication/dataset_audit.csv) · [Data credits](replication/credits.json)

Neither detection of real incidents nor improved downstream classification accuracy was tested. The experiment measures how accurately historical data can forecast a loss. A different training algorithm, fault mechanism or severity changes the question.

## Reproducibility

The saved records join forecasts to measured target outcomes by model, seed, dataset, family and rate. Aggregation checked the disjoint source/target assignments, forecast coverage, source means, nearest-source predictions, finite numbers and score bounds in every block. Two seed pairs were independently rerun and all 12 source-profile, forecast and observed CSV files matched byte for byte. The exported bank reproduced every seed-101 forecast for both classifiers. The external check reproduced all five result CSVs. The executed notebook recomputes the summary from the distributed records. [Notebook](Timed%20replication.ipynb) · [Run log](replication/progress.json) · [Target records](replication/target_records.csv.gz) · [Source profiles](replication/source_profiles.csv.gz)

## Decision and next experiment

Keep equal weighting as the reference method. Before the January 1 target, prioritize new independent task families and add a multiclass source bank. Predeclare milder and feature-dependent faults, then evaluate on untouched data. Compare the cost of collecting profiles against the forecast improvement. Repeating more random splits on these nineteen targets cannot resolve transfer to a new domain.
