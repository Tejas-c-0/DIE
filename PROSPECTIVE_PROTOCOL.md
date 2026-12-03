# Prospective one-probe replication protocol

**Registration point:** this file was first committed before downloading or
measuring any prospective target outcomes. A pre-outcome correction below
replaces overlapping pilot candidates and fixes the final candidate order. The
historical source bank, classifiers, probe, forecast rules, and eight-condition
suite are frozen.

## Question and decision

On previously unseen public datasets, does measuring one 10% training-median
replacement loss improve forecasts of the other eight corruption losses? Does
matching the historical source tasks by their probe response improve on simply
shifting the source mean by the target probe offset?

The primary practical threshold is a **2% relative reduction in mean absolute
forecast error (MAE)**. The probe's simple offset forecast is compared with the
source mean; probe matching is separately compared with that offset. A claim
that a probe earns its cost requires the offset to clear the threshold against
the source mean and a positive lower bound for the paired 95% family-bootstrap
interval. Results are inconclusive if fewer than four distinct dataset families
are eligible. A positive offset result does not imply matching adds value.

## Frozen datasets, sources, and licensing

All candidates are records in the UCI Machine Learning Repository. The source
is the linked UCI record and its associated data file. For these records, the
UCI API's `license` field is empty; **no dataset-specific license is declared
there**. We will not infer a license from public availability or redistribute
raw datasets. The run will save the record URL, license field, data-file URL,
download SHA-256, and eligibility decision for every attempted record.

Use the first eight eligible records, in this corrected fixed order:

| Order | UCI record | Dataset family | UCI source | License reported by UCI API |
|---:|---|---|---|---|
| 1 | Page Blocks Classification (78) | document layout | https://archive.ics.uci.edu/dataset/78/page+blocks+classification | not specified |
| 2 | Covertype (31) | forest cover | https://archive.ics.uci.edu/dataset/31/covertype | not specified |
| 3 | Cardiotocography (193), target `NSP` | fetal cardiotocography | https://archive.ics.uci.edu/dataset/193/cardiotocography | not specified |
| 4 | EEG Eye State (264) | EEG state | https://archive.ics.uci.edu/dataset/264/eeg+eye+state | not specified |
| 5 | Image Segmentation (50) | image texture | https://archive.ics.uci.edu/dataset/50/image+segmentation | not specified |
| 6 | ILPD (Indian Liver Patient Dataset) (225) | liver disease | https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset | not specified |
| 7 | Ozone Level Detection (172) | atmospheric measurements | https://archive.ics.uci.edu/dataset/172/ozone+level+detection | not specified |
| 8 | Skin Segmentation (229) | skin pixels | https://archive.ics.uci.edu/dataset/229/skin+segmentation | not specified |

If a candidate is ineligible, attempt the next record in this ordered
replacement list until eight eligible families are obtained or the list is
exhausted. Each has no dataset-specific license specified by the UCI API:

1. Dermatology (33), clinical features:
   https://archive.ics.uci.edu/dataset/33/dermatology
2. Horse Colic (47), veterinary clinical features:
   https://archive.ics.uci.edu/dataset/47/horse+colic
3. Thyroid Disease (102), thyroid features:
   https://archive.ics.uci.edu/dataset/102/thyroid+disease
4. Diabetes (34), diabetes measurements:
   https://archive.ics.uci.edu/dataset/34/diabetes

Record 193 has two possible targets in its metadata; `NSP` is fixed in advance.
No other target is substituted after seeing results.

### Duplicate and related-version screen

Before any outcomes are measured, compare all candidate/replacement IDs and
families against `dataset_manifest.json`, `external/manifest.json`, the pilot,
development, timed-replication and historical one-probe records. Reject exact
record IDs already used, and reject a dataset that is a documented alternate
version or task from an already-used family. In particular, the pilot used scikit-learn's Iris, Wine, Breast Cancer, and
Digits datasets. Exclude their UCI equivalents or related versions (Iris 53,
Wine 109, Breast Cancer 16/17, and handwritten-digit records 59/80/81). Do not
add Statlog Image Segmentation (147) alongside Image Segmentation (50), or
SPECTF Heart (96) alongside the already-seen SPECT Heart family (95). Do not
select on any corruption outcome. Save the audit and explain each rejection.

## Eligibility and exclusions

Use the target fixed in this protocol; for Cardiotocography use `NSP`. Require
one selected target, at least two numeric (continuous,
integer, real, or binary) features, no missing or non-finite feature/label
values, at least two classes, and at least 10 observations in every class before
sampling. Remove repeated feature vectors using the existing
`drop_duplicates(..., keep=False)` rule. Require at least 30 remaining rows and
at least four rows per class. For panel eligibility, additionally require at
least 10 rows of every class in each of the disjoint train, probe, and scoring
partitions; otherwise record the reason and move to the next replacement.
Cap eligible data at 2,400 rows using a deterministic stratified sample before
the split. Do not include an ineligible record in results.

Save every attempted record, its source/license, downloaded-file fingerprint
(when downloaded), counts, selected target, and explicit included/excluded
reason in the dataset audit. No outcome-dependent exclusion is allowed.

## Frozen bank, classifiers, tests, and forecasts

Use the published seed-101 bank in `replication/source_bank.json` without
retraining, rescaling, or changing source membership. It contains seven source
tasks: UCI IDs 52, 151, 17, 94, 159, 267, and 43. The primary classifier is
standardized logistic regression (`max_iter=1500`); the secondary is the
published 48-tree random forest (`min_samples_leaf=2`, `n_jobs=1`).

Use the existing nine conditions: median replacement, independent within-column
resampling, and signed five-training-standard-deviation spikes, each at rates
10%, 30%, and 50%. The fixed probe is median replacement at 10%. The eight
remaining conditions are forecast and scored.

Apply the three frozen rules from `one_probe.py` to the same source bank:
1. source mean (`pool`);
2. source mean shifted by target-probe loss minus mean source-probe loss
   (`offset`);
3. inverse one-plus-squared-standardized probe distance weights
   (`probe_match`), using the population standard deviation of source probe
   losses and equal weights if it is zero.

## Split, randomness, and leakage safeguards

For each dataset, make a deterministic stratified 60% train / 20% probe / 20%
scoring split using random seed `20261203`, with row indices retained. The model
and all preprocessing are fit only on training rows. Probe rows are used only
to measure the one probe loss. The scoring split is not read to make forecasts:
write and checksum all eight predictions for both models and all three rules
before computing any scoring outcomes.

Use separately seeded, independent corruption masks for the probe and scoring
measurements, derived from fixed seed roots `41001` and `42001` plus dataset,
model, and condition identifiers. Assert that train, probe, and scoring row
indices are pairwise disjoint; save the assertion result and counts. Use
training-column medians for median replacement and training-only column
standard deviations for spikes. Keep corruption masks independent across
probe and scoring, including the 10% median condition.

## Metrics, uncertainty, time, and compute budget

For each dataset and classifier, report MAE in balanced-accuracy percentage
points over the eight forecasts. Give datasets equal weight. Report offset
relative MAE reduction against `pool`, and probe-match relative reduction
against both `pool` and `offset`. Use a paired percentile bootstrap over the
predeclared dataset-family clusters (Image Segmentation and Skin Segmentation
are one image-data cluster; every other dataset has its own cluster; 10,000
resamples, seed `20261204`); report
the 95% interval and family count. With fewer than 10 families, label intervals
exploratory. A zero baseline MAE makes a relative reduction undefined and must
be reported as such, not assigned a value.

For the eight conditions, report whether each rule's largest forecast selects
the truly most damaging condition to run next, plus mean regret (actual maximum
loss minus loss of the selected condition). Also report the count of datasets
where the already-run fixed probe itself was the most damaging of all nine.
Time classifier fit, probe measurement, all-eight scoring suite, and total wall
time separately. Report per dataset/model and aggregate probe time versus full
suite time; do not claim a wall-clock benefit beyond the measured local run.

Run on local CPU only, one worker, one split per eligible dataset and classifier,
maximum 30 minutes wall time for the prospective experiment after downloads.
The cap is fixed in advance; finish the current dataset/model pair, save
partial results, and report any uncompleted candidates and the exact blocker.
Network use is limited to public UCI metadata and dataset downloads. No paid
data, remote compute, or parallel cloud service.

## Pre-outcome correction, committed before any target measurement

The initial protocol commit listed Iris, Wine, and Optical Digits. A final audit
of `pilot.py` and the research notebook showed that these overlap the pilot's
Iris, Wine, and handwritten-digit datasets, respectively. Before any target
outcome was accessed, the candidate panel was replaced with the corrected order
above. This correction was committed as a separate follow-up commit; the first
protocol commit remains in history. This version supersedes only the candidate
order and explicitly names pilot overlaps; all methods, eligibility, seeds,
metrics, and compute limits remain unchanged.

## Outputs and stopping

Save runnable code, the executed analysis notebook, this protocol, dataset
fingerprints and eligibility audit, forecasts saved before scoring, scoring
outcomes, per-dataset metrics, family-bootstrap results, timing, and a figure.
Update the root README with a short illustrated summary, exact run status,
exclusions and the decision. Publish negative, partial, or inconclusive results
with the same outputs and detail as positive results. Do not revise this
protocol after the protocol-only commit; document any operational deviation.
