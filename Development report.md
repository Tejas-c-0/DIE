# Project DIE | Development extension, 3 December 2026

Can using several source datasets soften the errors caused by choosing a single one? On the same four pilot tasks, averaging source profiles with inverse-distance weights gave 9.456 points of mean absolute prediction error. Equal weighting gave 9.484 points. The relative reduction was about 0.30%, below the proposed 2% target. Weighted retrieval improved Breast Cancer Wisconsin by 1.15 points and increased error on the other three tasks.

## Comparison

Each method uses the pilot's clean training-feature signatures, three source datasets per fold, five seeds and nine corruption conditions. Source profiles and feature scaling exclude the target. Each dataset receives equal weight. Lower values mean a more accurate forecast of the loss in balanced accuracy.

| Forecast rule | Mean absolute error in percentage points |
|---|---:|
| Inverse-distance weighted mean | 9.456 |
| Equal-weight mean | 9.484 |
| Uniform random donor, exact expected error | 11.896 |
| Nearest donor | 11.972 |
| Ridge regression | 141.856 |

Weights are proportional to the reciprocal of standardized Euclidean distance, with distance floored at 1e-12. The random-donor control averages the errors of the three possible donors before averaging tasks. Ridge uses a fixed penalty of one with an intercept and no output clipping. Its error reached 531.69 points on Digits. In that fold, the model extrapolated beyond the range of possible balanced-accuracy changes. This is a failure of the forecast rule. No classifier lost hundreds of points of accuracy. The extreme result is retained for audit.

## Decision

Keep equal weighting as the reference. Carry inverse-distance weighting forward as an exploratory challenger. The four tasks have already informed method development and cannot establish independent replication. No new public target datasets were scored in this extension.

The next milestone is to freeze the new dataset IDs, licenses, source-family grouping, development/target assignments and scoring rules before inspecting new corruption outcomes. Record forecasts before scoring each held-out target. Keep the original 2% practical threshold and report uncertainty across independent target families. The planned panel of at least 20 additional tasks remains outstanding.

## Reproduce

From this folder run `python development.py` with the dependencies in requirements.txt. It reads the original pilot measurements and signatures, then writes development_scores.csv. Extension notebook.ipynb reruns the comparison and verifies that both original baseline series agree with the pilot for every task and seed.
