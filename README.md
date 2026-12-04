# Project DIE · Data Immunity Engine

Can we forecast how much accuracy a classifier will lose on a new dataset before running corruption tests on that dataset? DIE stores the measured damage on previous datasets and tests whether similarity helps choose which past measurements to trust.

![Diagram showing source profiles and clean target signatures entering a forecast before the target is scored](assets/workflow.png)

## What the 30-minute run found

Across two sessions, the local CPU experiment recorded **30.04 active minutes** with **11,640 model fits** and **55,872 held-out corruption measurements**. On eight target datasets, similarity weighting produced 0.99% lower forecast error than equal weighting for logistic regression (MAE 7.631 versus 7.707 percentage points). The exploratory 95% family-cluster interval for the relative reduction was [-0.39%, 3.18%]. The primary result did not meet the specified decision rule. On eleven further datasets the saved bank’s similarity weights slightly increased average error for both classifiers. The results support retaining equal weighting as the reference.

![Measured comparison of equal and similarity weighting on eight held-out datasets](assets/held-out-errors.png)

[Full results and limitations](Timed%20research%20report.md) · [Executed replication notebook](Timed%20replication.ipynb) · [Per-dataset errors](replication/by_dataset.csv) · [Run log](replication/progress.json)

## Research log · 3 December 2026

- **Pilot.** Four public datasets, five splits and nine corruption conditions. Choosing the nearest dataset produced 11.97 points of mean absolute forecast error. Averaging all source profiles gave 9.48. [Executed notebook](Research%20notebook.ipynb) · [Pilot report and prior work](Research%20report.md)
- **Development.** Weighting all sources by inverse distance gave 9.456 points on those same tasks, a 0.30% relative reduction from pooling. This motivated testing the rule on new targets. [Extension notebook](Extension%20notebook.ipynb) · [Development report](Development%20report.md)
- **Timed replication launched.** The local CPU run began at 14:13 IST. Seven source tasks supply historical profiles and eight held-out UCI tasks supply the evaluation panel. The 30-minute budget repeats paired logistic-regression and random-forest experiments. [Frozen protocol](PROTOCOL.md) · [UCI dataset records and fingerprints](dataset_manifest.json)

- **15-minute checkpoint.** Completed 211 paired splits, 6,330 classifier fits and 30,384 held-out corruption measurements.

- **25-minute checkpoint.** Completed 326 paired splits, 9,780 classifier fits and 46,944 held-out corruption measurements.

- **Completed at 18:37 IST.** Saved the measured profiles, forecasts, results figures and audit notebook for 388 complete seed pairs. The experiment resumed from its last completed checkpoint after an interruption. The separate external run added 22 classifier fits.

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

To reproduce exactly the published seed count on a different-speed machine, use `python train_timed.py --pairs 388 --out replay`. Aggregate that run with `python summarize.py replay reproduced-summary`. The [published records](replication/target_records.csv.gz) and notebook also support offline analysis without retraining. Run `python figures.py` to redraw the README and report images.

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

## How much damage did the faults cause?

![Observed balanced-accuracy losses for median replacement, resampling and spikes](assets/measured-damage.png)

The curves average each target's measured drop across seeds and then give the eight targets equal weight. They show the damage a forecast is trying to predict.

## Dataset coverage

The [dataset audit](replication/dataset_audit.csv) gives counts before and after filtering, and [source credits](replication/credits.json) link to the publishers, creators and licenses. Of 16 downloaded UCI CSVs, 15 entered training. Shuttle fell below the class-support requirement after sampling. All seven source tasks have two classes. Several targets have more. Removing all repeated feature vectors changed the Maternal Health Risk task substantially, leaving 130 rows and two of its original three classes. Its score applies only to that subset. Raw inputs remain available at the linked UCI records.

## Research scope

The pilot tested an established transfer strategy applied to vulnerability profiles. Prior work measured error sensitivity and used dataset characteristics to predict loss from missingness. The open question is when similarity improves over a condition-specific average on unfamiliar datasets. The January 1 target calls for a larger independent panel. [Literature review and next steps](Research%20report.md)

## One-test follow-up

Revealing the measured loss under 10% median replacement improved historical forecasts of the remaining eight conditions. A simple adjustment to the source average gave the lowest error on both panels for both classifiers. Matching sources by their response to the probe did less well. Probe and scoring measurements shared evaluation rows, so prospective validation remains open. [Results, limitations and reproduction](one_probe/README.md)

## Prospective one-probe replication

![Equal-task forecast error and measured time for the prospective run](prospective/forecast_error_timing.png)

The pre-outcome protocol tested eight new UCI candidates, then four ordered replacements. Three datasets from three families passed the frozen row-support and numeric-data rules: Cardiotocography (`NSP`), EEG Eye State, and Skin Segmentation. The nine exclusions were Page Blocks Classification and Covertype (at least one class had fewer than 10 rows in a disjoint split after the fixed cap); Image Segmentation (the downloaded CSV had 210 rows, leaving too few rows per class per split); ILPD (the declared numeric feature `Gender` contained `Female`); Ozone Level Detection, Dermatology, and Horse Colic (missing values); Thyroid Disease (no UCI data URL); and Diabetes (no target metadata). No outcomes were used to select the panel, and no download or compute step failed. UCI reports no dataset-specific license for these records, so the repository stores fingerprints and metadata, not raw data.

On the primary logistic model, the probe-offset MAE was **7.615** versus **10.034** points for the source mean, a 24.1% point reduction. Its family-bootstrap 95% interval was [-41.3%, 57.9%], with only three families; the predeclared minimum of four was not met, so the decision is **inconclusive**. Random-forest MAE fell from 11.197 to 9.139 points. Probe matching did not improve on the offset (8.281 versus 7.615 logistic; 9.261 versus 9.139 forest). The run therefore does not establish that one probe earns its cost, nor that source matching adds value.

The fixed probe was the most damaging of all nine conditions in 1/6 dataset/model pairs. Selecting the most damaging next test from the forecasts identified it in 1/3 logistic and 2/3 forest pairs. Mean probe-measurement time was 0.0067 s (logistic) and 0.0203 s (forest), compared with 0.0281 s and 0.1082 s for the full nine-condition scoring suite; classifier fit time is reported separately.

The local-CPU run used seed 20261203 for one 60/20/20 split per task, fixed independent probe/scoring masks, and the published seed-101 source bank; all 144 forecasts were saved and checksummed before scoring. The six dataset/model pairs completed in 2.2 seconds after downloads (download time excluded).

Re-run with `python prospective.py --out prospective-rerun`; run the focused safeguards with `python -m unittest -v test_prospective`.

Protocol: [PROSPECTIVE_PROTOCOL.md](PROSPECTIVE_PROTOCOL.md) · [Executed notebook](Prospective%20replication.ipynb) · [Runnable experiment](prospective.py) · [Dataset audit](prospective/dataset_audit.csv) · [Fingerprints](prospective/fingerprints.json) · [Saved forecasts](prospective/forecasts.csv) · [Scoring outcomes](prospective/outcomes.csv) · [Family uncertainty](prospective/uncertainty.csv) · [Per-dataset errors](prospective/by_dataset.csv) · [Timing](prospective/timing.csv)

## Broader prospective one-probe replication

![Broader replication logistic forecast-error and result figure](broad_results/broader_results.png)

A second stacked study froze a 26-candidate search and ran preflight **before
any corruption scoring**. Seven independent families passed the unchanged
numeric, license-review, overlap, deduplication, split-support, and leakage
rules; that is below the target of 12, so this result is explicitly incomplete
as a 12-family replication.

For logistic regression, equal-family-weighted mean absolute forecast error was
**8.308 percentage points** for source pooling, **7.244** for the probe offset,
and **6.594** for probe-response matching. Offset was 12.803% lower than
pooling, but the paired seven-family bootstrap interval was
[-11.905%, 34.850%], so it did not meet the >=2% practical threshold with a
positive lower bound. Probe matching was 20.631% lower than pooling
(CI [5.429%, 35.107%]), but matching versus offset was inconclusive at 8.977%
(CI [-7.028%, 24.630%]). Thus the evidence does not establish that matching
adds value beyond the offset on this panel.

Random forests were secondary: offset MAE was 3.139 versus 4.046 for pooling
(22.422% lower; CI [-0.815%, 44.388%]); matching was 12.331% lower than pooling
(CI [-1.078%, 25.188%]), while matching versus offset was inconclusive
(-13.008%; CI [-47.739%, 9.057%]).

Matching and pooling had the same logistic top-1 result in this run (4/7
datasets selected the actual worst condition) and the same mean ranking regret
(1.740 percentage points). The offset preserves pooling's ranking exactly, as
verified in code. Consequently, the offset and matching-vs-pooling result does
not establish an improvement in choosing the test to run first.

The probe used 480 labeled rows for six datasets and 242/243 probe/score rows
for Hill-Valley. Mean model-fit time was 0.032 s logistic and 0.401 s forest;
the clean-probe plus one-probe-cost was 0.0106 s and 0.0278 s, while the clean
plus nine-condition suite took 0.0457 s and 0.1289 s, excluding data download.
The measured savings are tiny at these dataset sizes, so the probe cost does
not appear practically material on this local CPU.

Candidates that did not pass were excluded with exact reasons, including
missing values, nominal predictors, prior-family overlap, trajectory/recording/
spatial/batch dependence, and unsupported per-split class counts. The complete
audit and family assignments are published. Downloads from `OpenML` were public
and local; licenses are recorded exactly, including literal `Public`, and no
raw data is redistributed.

The forecast CSV contains 336 rows and was SHA-256
`1f5a0f2b09469cbe03d64a883fb27b0d3cac521d13c81027b67d0b5e5e8c0d53`. It was
committed before scoring, verified as Git blob
`c9c13cfb9636ef06d6796209b445f3047b80c529`, and remained byte-for-byte unchanged
after scoring.

Broader protocol: [BROAD_PANEL_PROTOCOL.md](BROAD_PANEL_PROTOCOL.md) ·
[Preflight audit](broad_preflight/eligibility_audit.csv) ·
[Frozen panel](broad_preflight/frozen_panel.json) ·
[Runnable preflight](broad_preflight.py) ·
[Runnable forecast/score](broad_prospective.py) ·
[Forecasts](broad_results/forecasts.csv) ·
[Outcomes](broad_results/outcomes.csv) ·
[Per-dataset](broad_results/by_dataset.csv) ·
[Family results](broad_results/family_results.csv) ·
[Uncertainty](broad_results/uncertainty.csv) ·
[Probe timing](broad_results/forecast_timing.csv) ·
[Scoring timing](broad_results/scoring_timing.csv)
