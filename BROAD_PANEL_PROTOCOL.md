# Broader prospective one-probe replication

## Registration and scope

This study extends the prospective replication in PR #1. PR #1 remains open,
and this branch starts from its verified head `73e3efbefd2d349699d10c3522c3118e3c08f8e0`.
That commit adds `.gitattributes` rule `prospective/forecasts.csv -text` and
normalizes that artifact so its pre-scoring bytes survive checkout. The previous
three evaluated targets, UCI IDs 193 (Cardiotocography), 264 (EEG Eye State),
and 229 (Skin Segmentation), are excluded from this panel, including alternate
OpenML records and source versions of those tasks.

PR #1's primary logistic-regression estimate was 24.1% lower MAE for offset
than source mean (10.034 versus 7.615 balanced-accuracy percentage points), but
its 95% family interval was [-41.3%, 57.9%] over only three families. This
replication prospectively seeks a wider panel. It does not use PR #1 target
outcomes to select records, tune methods, or forecast this panel.

## Candidate search, licensing, and order

Search the OpenML public dataset registry and its linked original sources.
Record each candidate's OpenML dataset ID/version, original source, OpenML
license field exactly as returned, source and download URLs, and SHA-256 of
the downloaded ARFF. `Public` is OpenML's literal declaration, not a standard
open-source license; it will be reported as such, never silently relabeled as
CC0. Do not redistribute raw data. Reject a record with an empty license field,
non-public registry visibility, or a license that does not permit the planned
local research use. Preserve legal/attribution information in the audit.

Test candidates in this fixed order, selecting the first 12 eligible independent
families. Alternate versions and related candidate records are checked but may
not create extra families:

| Order | OpenML record | Planned family | Registry licence |
|---:|---|---|---|
| 1 | Hazelnut spread contaminant detection (46930 v1) | food microwave sensing | CC BY-SA |
| 2 | Pumpkin Seeds (46951 v1) | agricultural seed morphology | Public |
| 3 | JM1 (46979 v3) | software defect modules | Public Domain |
| 4 | MiniBooNE (41150 v1) | MiniBooNE particle events | CC0 |
| 5 | Higgs (42769 v3) | simulated Higgs events | Public |
| 6 | banana (1460 v1) | KEEL banana synthetic distribution | Public |
| 7 | 2dplanes (215 v1) | Breiman plane synthetic distribution | Public |
| 8 | twonorm (1507 v1) | Delve normal synthetic distribution | Public |
| 9 | ringnorm (1496 v1) | Delve ring-normal synthetic distribution | Public |
| 10 | Hill-Valley (1479 v1) | hill/valley curve patterns | Public |
| 11 | analcatdata_supreme (728 v2) | Supreme Court analysis table | Public |
| 12 | APSFailure (46908 v2) | truck air-pressure failures | CC BY 4.0 |
| 13 | steel-plates-fault (46959 v4) | steel plate manufacturing faults | CC BY 4.0 |
| 14 | climate-model-simulation-crashes (40994 v4) | climate simulation ensembles | Public |
| 15 | first-order-theorem-proving (1475 v1) | theorem heuristic outcomes | Public |
| 16 | mammography (310 v1) | mammography observations | Public |
| 17 | wall-robot-navigation (1497 v1) | robot path sensor data | Public |
| 18 | phoneme (1489 v1) | speech phoneme frames | Public |
| 19 | cylinder-bands (6332 v2) | cylinder-band faults | Public |
| 20 | COIL2000 insurance policies (46916 v1) | insurance policies | CC BY 4.0 |
| 21 | Internet firewall (46936 v1) | firewall traffic | CC BY 4.0 |
| 22 | seismic-bumps (46956 v4) | mine seismic observations | CC BY 4.0 |
| 23 | aztrees3 (47151 v1) | Arizona tree observations | CC-BY |
| 24 | aztrees4 (47152 v1) | alternate Arizona tree task | CC-BY |
| 25 | wilt (40983 v2) | land-cover image samples | Public |
| 26 | qsar-biodeg (1494 v1) | molecular biodegradation | Public |

The preflight script also checks every existing DIE manifest, source-bank
record, earlier prospective target, and related-version/family exclusions.
Explicit known overlaps include all published source/target/external IDs,
the three PR #1 targets, prior pilot Iris/Wine/Breast Cancer/Digits and their
UCI equivalents, existing image-segmentation, waveform, SPECT, credit-default,
bankruptcy, blood-transfusion, maternal-health, diabetes/Pima, spam, shuttle,
QSAR, and Musk-related records. A repeated version or related task cannot count
as an independent family.

Before any corruption measurement, inspect dataset descriptions and source
documentation for unit of observation and repeated patients, subjects,
recordings, sites, companies, modules, batches, dates, trajectories, or
versions. Exclude a record if the source identifies such repeated units and
the downloaded records do not retain a usable group key for a group-disjoint
split. For the Delve twonorm/ringnorm records, use separate datasets but one
predeclared family cluster for uncertainty. Record the evidence and decision
for every candidate, including candidates rejected without running a model.

## Frozen eligibility

Use the first 12 distinct eligible families in the order above; if the search
exhausts the list sooner, stop and report the shortfall without weakening any
rule. All required counts are calculated before model fitting:

- Numeric predictors only; at least 2 and no more than 200.
- A declared classification task with at least 2 target classes.
- No missing or non-finite predictor/target values.
- At least 10 rows in each class before de-duplication.
- Remove all repeated feature vectors with `duplicated(keep=False)`.
- At least 30 remaining rows and at least 4 rows in every class.
- Deterministic stratified cap of 2,400 rows using seed `20261204`.
- Stratified disjoint 60/20/20 train/probe/score partitions using seed
  `20261203`; every class must have at least 10 rows in each partition.
- Pairwise disjoint row-index assertions and saved partition fingerprints.

The three prior targets cannot enter the new evaluation under any registry ID
or alternate version. Eligibility uses metadata and row/class counts only,
never corruption damage, forecast error, model accuracy, or runtime.

## Methods fixed before scoring

Use the published seed-101 seven-task source bank unchanged. Use standardized
logistic regression (`max_iter=1500`) as primary and the fixed 48-tree random
forest (`min_samples_leaf=2`, `n_jobs=1`) as secondary. Keep the nine corruption
conditions from the existing code: median replacement, independent
within-column training-row resampling, and signed five-training-standard-
deviation spikes, each at 10%, 30%, and 50%. The sole probe is 10% median
replacement using training-column medians.

Use unchanged `one_probe.forecast` rules: source mean (`pool`), source mean
shifted by target probe loss minus mean source probe loss (`offset`), and
inverse one-plus-squared-standardized probe-response distance (`probe_match`).
The offset adds a constant to all eight forecasts, so it cannot change their
ranking; verify this property in tests and report it explicitly.

Fit the model and preprocessing on training rows only. Measure clean and
corrupted probe performance on labeled probe rows. Independently generate all
scoring masks from seed root `42001` (probe root `41001`); both use training-
only medians/standard deviations. No scoring row or outcome can be read when
building forecasts.

## Forecast sealing and scoring procedure

Run in two explicit phases. `forecast` writes exactly eight forecast rows for
each method and model/dataset, plus probe measurements, row IDs, and seed
metadata. Compute SHA-256 over the exact bytes, stage and commit these files,
then verify SHA-256 and `git hash-object`/`git rev-parse HEAD:path` match the
committed Git blob. Only after that verification may `score` open scoring
labels, measure clean accuracy and all nine corruption conditions with
independent masks, and write the scoring outcomes. Recheck both the exact byte
hash and actual Git blob after scoring. Never reserialize the sealed forecast
CSV; follow the PR #1 `.gitattributes` `-text` pattern for byte-stable artifacts.

## Outcomes and decision rule

Primary comparison: logistic `offset` versus `pool`, using equal-family-
weighted mean absolute error over the eight held-out corruption conditions, in
balanced-accuracy percentage points. First average dataset MAE within each
predeclared family, then weight families equally. Report the paired relative
improvement and 95% percentile bootstrap over families (10,000 resamples,
seed `20261205`); a family is resampled as a unit with all its datasets kept
together. Decision threshold remains at least 2% improvement and a lower
interval bound above zero. Label intervals exploratory with fewer than 10
families. Report each family's MAE and paired difference.

Secondary size comparisons: random-forest offset versus pool, and
probe-match versus offset (both classifiers). Secondary ranking comparison:
compare probe-match with pool using regret, `actual worst loss - actual loss
at the forecast's selected worst condition`, and report paired family-weighted
change and bootstrap interval. Report top-1 selection accuracy as descriptive.
Because offset and pool rank conditions identically, do not claim a ranking
benefit for offset.

## Measurement cost

Record labeled probe rows required per task; model-fit time; clean probe
evaluation time; probe corruption measurement time; and full scoring-suite time
(clean scoring reference plus all nine scoring corruptions). Compare the
one-probe path (clean probe plus probe corruption) with the full suite at the
observed row counts. Separate evaluation wall time from dataset download and
model fitting. State whether measured savings are material at the tested sizes.

Run locally on CPU, one worker, at zero incremental compute cost. Maximum
30-minute scoring budget after data preparation; finish the current
dataset/model pair and save a partial run if the limit is reached. No paid data,
remote compute, classifier tuning, or protocol changes after panel freeze.

## Deliverables

Commit the candidate search protocol, preflight script, complete eligibility
audit, source URLs, licenses, fingerprints, family assignments, and final panel
before the first corruption measurement. Then deliver runnable forecast/score
code, focused validation tests, a forecast-sealing record with actual Git blob
verification, executed notebook, forecasts, outcomes, per-family results,
uncertainty, timing, one result figure, and a concise README update. Report all
excluded candidates and the exact reasons. Publish shortfalls and inconclusive
results with the same detail as positive results.
