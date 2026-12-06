| Target | n train (≤2014) | n test (2017+) | RMSE | CV RMSE | Ratio | R² | Mean error (y − ŷ) |
|---|---|---|---|---|---|---|---|
| eu_position | 624 | 236 | 1.368 | 1.028 | 1.331 | 0.433 | -0.122 |
| galtan | 624 | 236 | 1.594 | 1.526 | 1.045 | 0.662 | 0.365 |
| immigrate_policy | 457 | 236 | 1.460 | 1.413 | 1.033 | 0.695 | 0.487 |
| lrecon | 624 | 236 | 1.254 | 1.159 | 1.082 | 0.675 | 0.456 |
| lrgen | 624 | 236 | 1.248 | 1.171 | 1.065 | 0.744 | 0.353 |
| All 33 evaluable targets (median) |  |  |  |  | 1.060 |  |  |

: Temporal holdout (train ≤ 2014, test ≥ 2017). Positive mean error: observed positions sit to the right of / above the frozen model's predictions. {#tbl-temporal}
