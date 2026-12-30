# Local analyses — 2026-12-30

Follow-up to REVIEW_2026-12-30.md (items B1, B3, B4, B5, B7). All on existing
files; no Argon. Scripts in Code/, outputs in Data/Processed/rm/stage3/.

## 1. Baselines (B1) — `stage3_baselines.py`

Party-grouped 5x5 folds (seed 42), identical to grouped_cv (checked).

| R² (grouped) | lrgen | lrecon | galtan | eu_position | immigrate_policy | median, 73 targets |
|---|---|---|---|---|---|---|
| training mean | −0.02 | −0.02 | −0.02 | −0.03 | −0.03 | −0.03 |
| CMP parfam lookup | **0.706** | 0.553 | 0.603 | 0.424 | 0.548 | 0.267 |
| parfam × country | 0.572 | 0.365 | 0.400 | 0.349 | 0.393 | 0.179 |
| RILE (calibrated) | 0.394 | 0.294 | 0.263 | −0.03 | 0.267 | −0.01 |
| CMP shares + RILE | 0.610 | 0.564 | 0.509 | 0.439 | 0.560 | 0.238 |
| ManifestoBERTa | 0.664 | 0.638 | 0.555 | 0.532 | 0.569 | 0.390 |
| MB + CMP shares | 0.674 | 0.660 | 0.567 | 0.554 | 0.587 | 0.396 |
| MB OOF + parfam (stacked) | **0.773** | **0.706** | **0.685** | **0.625** | **0.640** | **0.459** |

- MB beats parfam on 49/73 targets (19 significant, 1 significantly worse);
  MB + parfam beats MB on 39 targets significantly.
- lrgen in points (0–10, SD 2.25): RMSE mean 2.26, parfam 1.20, MB 1.26,
  MB + parfam 1.05; within 1 point 24% / 63% / 60% / 71%.
- Within-country and within-election r: all three methods 0.73–0.86.
- Within-party change r: 0.15–0.27 for MB, similar for CMP shares, lower for
  parfam. No method tracks change over time well.

## 2. External correlations, party-held-out (B4, B5) — `stage3_external_grouped.py`

The old construction reproduces the published table exactly. Using grouped
OOF for labeled manifestos and dropping unlabeled manifestos of parties with
labeled ones lowers CHES-country correlations by 0.00–0.03:

| Benchmark | Target | CHES countries: old → held out [95% CI] | never surveyed |
|---|---|---|---|
| GPS | lrecon | 0.83 → 0.80 [0.75, 0.85] | 0.54 [0.41, 0.65] |
| GPS | galtan | 0.80 → 0.78 [0.72, 0.82] | 0.49 [0.35, 0.60] |
| GPS | immigrate_policy | 0.79 → 0.76 [0.71, 0.81] | 0.35 [0.19, 0.49] |
| V-Party | lrecon | 0.80 → 0.79 [0.74, 0.82] | 0.56 [0.44, 0.66] |
| V-Party | immigrate_policy | 0.69 → 0.69 [0.62, 0.75] | 0.12 [−0.07, 0.31] |
| CHES-LA (n=29) | lrgen | 0.57 [0.19, 0.84] | |
| CHES-LA (n=29) | lrecon | 0.65 [0.31, 0.86] | |
| CHES-LA (n=29) | galtan | 0.66 [0.39, 0.82] | |

CIs: 2,000 party-cluster bootstrap resamples. CHES-LA intervals are wide;
"r ≈ 0.6" there should be reported with its CI.

## 3. Conformal intervals for new parties (B7) — `stage3_conformal_grouped.py`

| | lrgen | lrecon | galtan | eu_position | immigrate | median, 73 |
|---|---|---|---|---|---|---|
| exported half-width | 1.86 | 1.82 | 2.42 | 1.67 | 2.34 | 2.11 |
| its coverage on new parties | 0.869 | 0.860 | 0.865 | 0.864 | 0.872 | 0.888 |
| recalibrated (grouped) half-width | 2.11 | 2.02 | 2.68 | 1.84 | 2.51 | 2.22 |
| cross-conformal coverage | 0.900 | 0.902 | 0.897 | 0.898 | 0.898 | 0.901 |

- Exported intervals are ~10–13% too narrow for unseen parties (coverage
  0.86–0.87 instead of 0.90 on the flagship axes). Grouped calibration fixes it.
- Eastern Europe under-covers with one pooled width (median 0.89 vs 0.92
  west); Mondrian widths by east/west bring both to ~0.90–0.91.
- Coverage is stable across decades and party-size terciles.
- Half-widths of ~2 points ≈ 0.9 SD of the target: intervals are honest but
  wide. "Verified 90% coverage" in the abstract must be replaced by this.

## 4. Pooled vs per-language contradiction (B3) — `validation/pooled_vs_language_units.csv`

Not a real contradiction, but tbl-grid columns are not comparable:
per-language skill is measured against a per-language mean (RMSE 1.16 on
average), pooled skill against the pooled mean (1.83). On the flagship axes,
where every document is covered by both units, RMSE is nearly identical
(lrgen pooled 1.173 vs per-language 1.163; lrecon 1.154 vs 1.241; galtan
1.540 vs 1.585). So the text's "indistinguishable on the core axes" holds in
RMSE; tbl-grid needs a note, or should report RMSE on a common document set.

## 5. Multiple testing (B5) — `validation/grouped_contrasts_bh.csv`

Benjamini–Hochberg across targets, grouped CV:

| Contrast | wins | significant, raw → BH | significant losses, BH |
|---|---|---|---|
| ManifestoBERTa vs XLM-R | 71/73 | 48 → 44 | 0 |
| ManifestoBERTa vs XNLI | 69/73 | 43 → 36 | 0 |
| XNLI vs XLM-R | 63/73 | 15 → 0 | 1 |
| ALC vs wiki-fastText (488 cells) | 280 | 21 → 0 | 0 |

Generic (XNLI) fine-tuning gains survive no correction; ALC gains none.

## Not done locally

- Temporal seen/unseen-party split: validation/temporal_results.csv holds
  only aggregates; per-document temporal predictions need a rerun on Argon.
- Reliability ceiling: local CHES files hold party means (2014/2019 add
  expert SDs for 3–4 items; 2017 adds expert counts) but not both for the
  same wave. Needs the public expert-level files (2014, 2019, 2024).
