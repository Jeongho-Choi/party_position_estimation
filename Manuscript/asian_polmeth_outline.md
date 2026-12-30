# Measuring Political Representation Using Supervised Machine Learning

Asian PolMeth · HKU · January 8–9, 2027  
Working outline · December 17, 2026 · Submission due December 21

Based on the May 21 article by Jeongho Choi, *Substantive Political Representation and Public Support for Populism*. Retain the European application. Omit the Latin American extension in Appendix C.

## 1. Introduction (500 words)

When an expert survey omits a party, it changes the set of alternatives researchers use to measure representation. Suppose a voter is two and six points from two parties. Her average distance is four. If only the second party receives a rating, her measured gap rises to six even though neither her views nor the parties’ positions have changed. Missing a distant party would move the estimate in the opposite direction.

Ask how accurately manifesto estimates recover these gaps when expert coverage is incomplete. Establish three quantities in sequence — how much coverage expands, how accurately the model recovers withheld positions and gaps, and how the choice of measurement changes an inference about voting.

## 2. Whose preferences count? (450 words)

Keep the article’s distinction between a voter’s own preferences and those of her socioeconomic group or national electorate. Voters can compare their own preferences with party platforms more readily than they can locate the median member of a broader public. Populist appeals to neglected interests make the difference observable in a vote-choice application.

- **H1.** Voters whose own positions are farther from non-populist parties are more likely to report voting for a populist party.
- **H2.** The association with populist voting is stronger for the voter’s own gap than for either the socioeconomic group’s gap or the national gap.

Retain these as expectations from the prior article. Test H2 with two direct contrasts of average probability changes over comparable shifts in the three gaps, with joint uncertainty. Report each shift in original units. Avoid inferring differences from separate significance tests. Move democratic commitment, populist proximity and prior legislative strength out of the main argument.

## 3. Data and methods (1,400 words)

Open with missing CHES party and issue ratings. Document how party size, election year and issue predict missingness. Count eligible parties, rated parties, newly scored parties and residual omissions by issue within the ESS elections. Count affected respondents separately. The broader export covers 2,254 manifestos in countries with matched CHES labels, including 924 with at least one label (2.44 times as many). The worldwide export contains 3,289. Recalculate the application counts after linking.

Train a separate ridge regression for each target on mean-pooled fixed-window ManifestoBERTa features across languages. For each party, election and issue, retain the matched CHES value wherever available. Fill only missing cells with a matched manifesto prediction. Record the source of every cell and audit duplicate and unmatched links. Document the CHES wave matching rule and any reuse of future information.

Use the same labeled manifestos, party folds, preprocessing rules and tuning opportunities across methods. Compare the training mean, RILE calibrated within training folds for general left–right, ridge on CMP category shares plus RILE, and ridge on ManifestoBERTa. Report the size of the common sample. Treat the old random forest’s mean RMSE of 0.74 across country–issue models as historical context. A ranking requires reevaluation on common splits and scales.

Align party and ESS scores on [−1, 1]. Check endpoints after all reversals, especially immigration and cultural liberalism. For each issue, average the absolute distances from the respondent to all available non-populist parties contesting that election, giving each party equal weight. Repeat with the group and national medians. Verify the median grouping keys, the article’s income–education groups (20/60/20), and the rule for averaging available issues. Discuss how a single ESS item on gay and lesbian freedom represents a narrower construct than the CHES social lifestyle item.

## 4. Measurement results (1,200 words)

Lead with party-held-out validation for new parties in represented countries. Show country holdouts alongside it to assess transfer. Report temporal validation separately for elections from 2017 onward after training through 2014.

| Application measure | CHES item | Labeled manifestos | Party CV R² | Party CV RMSE | Country holdout R² |
|---|---|---:|---:|---:|---:|
| Left–right | lrgen | 924 | .664 | 1.29 | .602 |
| Cultural liberalism | sociallifestyle | 629 | .569 | 1.73 | .519 |
| Immigration | immigrate_policy | 757 | .569 | 1.56 | .432 |
| EU integration | eu_position | 924 | .532 | 1.14 | .452 |

RMSE uses native units, 1–7 for EU integration and 0–10 otherwise. Across 73 items, fixed mean-pooled ridge averages .364 party-held-out R². The selection procedure averages .371 with eight exceptions. All four application items use the fixed configuration. Keep extensive benchmark comparisons in the appendix. Report published LLM correlations separately after checking the source. Do not convert fold-averaged R² into Pearson correlations.

**Key validation figure to produce.** Within elections with sufficient expert coverage, mask rated parties and withhold all their documents from training. Compare each original CHES-based gap with the gap obtained by omitting masked parties and the gap obtained by restoring them using held-out predictions. Hold respondents fixed. Report signed bias and absolute error by referent and issue. Repeat with masking concentrated on smaller parties. State that the original rated set provides a partial benchmark. Obtain party-grouped predictions before running this exercise.

## 5. Application to populist voting (900 words)

Start from ESS rounds 1–10 and the original 109 elections in 27 countries. Recheck counts after linkage and exclusions. Use reported vote and PopuList classifications, retaining the article’s eligibility restrictions. Fit multilevel logits with election-within-country and country random intercepts. Describe associations given post-election measurement of preferences.

Show probability changes for the three gaps under CHES alone and alternative gap-filling methods on common respondents. Keep the party set fixed across imputation methods. Show expanded-sample results separately. Report the original Figure 1 estimates only as prior findings until refitting.

For sensitivity to estimation error, draw correlated held-out error vectors for missing party–issue positions, using the same perturbed party position for every affected respondent. Rebuild gaps and refit. Report sensitivity ranges and distinguish these from full inferential intervals. Check whether errors differ by party size and position.

## 6. Discussion and appendix (350 words plus appendix)

Explain which conclusions depend on party coverage, measurement error or extrapolation. Ask the audience which error distribution should enter the voting models, which comparator matches the research task, and when country transfer should determine the headline estimate.

Before submission verify the mainstream subset against the actual fitted models, identify the lagged seat-share variable and direction if retaining that interaction, and describe elapsed time as linear if fitted that way. Archive the item crosswalk, matching audit, fold definitions, full benchmark results and robustness checks in the appendix.
