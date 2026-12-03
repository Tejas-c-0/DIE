# Can one measured error predict the damage from eight others?

We replayed the published profiles, revealing one target outcome: the loss of balanced accuracy when 10% of test cells are replaced by their training-column median. Only this one number enters the forecaster. The other eight conditions are hidden until scoring. This probe requires labeled evaluation rows and paired clean and corrupted scores.

Three rules make forecasts for each remaining condition. Pooling takes the source mean. The offset rule shifts every pooled forecast by the difference between the target probe and the mean source probe. Matching gives a source weight proportional to 1 / (1 + squared standardized probe distance), using the population standard deviation of the seven source probes. Equal probes get equal weights. No parameters were tuned. Source profiles match the model and split seed. We average errors across conditions and seeds within each target, then weight target tasks equally.

| Panel and classifier | Pool MAE | Offset MAE | Matching MAE |
|---|---:|---:|---:|
| Eight targets, logistic regression | 8.397 | 7.820 | 8.078 |
| Eight targets, random forest | 5.217 | 4.902 | 5.058 |
| Eleven additional targets, logistic regression | 8.318 | 6.843 | 7.668 |
| Eleven additional targets, random forest | 7.812 | 5.500 | 6.709 |

MAE is the mean absolute error in predicted balanced-accuracy loss, in percentage points. The simple offset achieved the smallest error in all four comparisons. An offset adds the same amount to every forecast, so its ordering is identical to pooling in exact arithmetic. To assess prioritization we also measured the difference between the true worst loss and the loss at the condition ranked worst by the forecast. Matching increased this regret for eight-task logistic regression (1.305 versus 1.234 points); elsewhere the scores were nearly identical. Numeric forecast improvement alone gives little evidence of better test prioritization.

Both panels are historical. The probe and remaining outcomes use the same test rows, shared clean score and nested masks, which can reward an offset that captures split-specific noise. The eight-task panel uses 388 seeds and the eleven-task panel uses one. Neither the time saved nor performance on fresh targets was measured. The next experiment needs disjoint probe/scoring rows, independent masks, new dataset families and timing against measuring the full suite. Keep the offset as the same-information baseline.

Reproduce from the repository root with `python one_probe.py`. [Full summary](summary.csv) · [Task-level results](by_task.csv) · [Implementation](../one_probe.py)
