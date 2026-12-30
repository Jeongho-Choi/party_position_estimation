# Strand 5 — Supervised learning as measurement + benchmarking/validation
(verified by search agent, 2026-12-06; all 18 entries web-verified; agent's
verification notes at bottom)

## A. Supervised learning as measurement in political science

1. Hopkins, D. J., & King, G. (2010). A method of automated nonparametric
   content analysis for social science. *AJPS, 54*(1), 229-247.
   https://doi.org/10.1111/j.1540-5907.2009.00428.x
   Founding statement of the social-science supervised text paradigm:
   hand-code a subset, generalize; measurement goals differ from
   engineering accuracy. — Canonical ancestor: CHES scores = the coded
   subset; our continuous party-level target extends "measurement, not
   classification".

2. Grimmer, J., Roberts, M. E., & Stewart, B. M. (2021). Machine learning
   for social science: An agnostic approach. *Annual Review of Political
   Science, 24*, 395-419.
   https://doi.org/10.1146/annurev-polisci-053119-015921
   ML adopted agnostically; models judged by task-specific criteria. —
   Epistemic license for the grid: systematic comparison under a fixed
   protocol IS the method.

3. Grimmer, J., Roberts, M. E., & Stewart, B. M. (2022). *Text as data: A
   new framework for machine learning and the social sciences*. Princeton
   University Press. (Book, no DOI.)
   Representation -> discovery -> measurement -> prediction framework;
   representations evaluated by downstream performance. — Frames our
   Stage-1/Stage-2 split and the 23-representation taxonomy as principled.

4. Peterson, A., & Spirling, A. (2018). Classification accuracy as a
   substantive quantity of interest: Measuring polarization in Westminster
   systems. *Political Analysis, 26*(1), 120-128.
   https://doi.org/10.1017/pan.2017.39
   Model performance itself as substantive measure. — Licenses reading
   grid results substantively (which CHES dimensions are textually
   recoverable; our hard-target finding).

5. Cranmer, S. J., & Desmarais, B. A. (2017). What can we learn from
   predictive modeling? *Political Analysis, 25*(2), 145-166.
   https://doi.org/10.1017/pan.2017.3
   Case for predictive modeling with baseline-comparison discipline. —
   Motivates dummy_mean floor, strict OOS CV, skill scores.

6. Benoit, K., Munger, K., & Spirling, A. (2019). Measuring and explaining
   political sophistication through textual complexity. *AJPS, 63*(2),
   491-508. https://doi.org/10.1111/ajps.12423
   Bespoke measure trained on human judgments beats generic proxies. —
   Parallel to ManifestoBERTa-over-generic-XLM-R.

## B. The cautionary tale

7. Di Cocco, J., & Monechi, B. (2022). How populist are parties? Measuring
   degrees of populism in party manifestos using supervised machine
   learning. *Political Analysis, 30*(3), 311-327.
   https://doi.org/10.1017/pan.2021.29
   Party-identity-labeled sentences aggregated to populism scores,
   validated by expert-survey correlation. — The cautionary tale we
   answer: no circular label propagation in our design.

8. Jankowski, M., & Huber, R. A. (2023). When correlation is not enough:
   Validating populism scores from supervised machine-learning models.
   *Political Analysis, 31*(4), 591-605. https://doi.org/10.1017/pan.2022.32
   Label-reshuffling shows the classifier learned party identity, not
   populism; correlation necessary but insufficient. (DiC&M corrigendum:
   arXiv:2201.07972.) — Defines the validation bar: direct supervision on
   expert scores, leakage controls, paired tests vs informative baselines,
   heterogeneity checks.

## C. Benchmarking inference

9. Dietterich, T. G. (1998). Approximate statistical tests for comparing
   supervised classification learning algorithms. *Neural Computation,
   10*(7), 1895-1923. https://doi.org/10.1162/089976698300017197
   Why naive CV significance tests fail (dependent folds); 5x2cv proposal.
   — The problem our protocol solves.

10. Nadeau, C., & Bengio, Y. (2003). Inference for the generalization
    error. *Machine Learning, 52*(3), 239-281.
    https://doi.org/10.1023/A:1024068626366
    No unbiased CV-variance estimator exists; corrected resampled t-test
    (variance x (1/J + n_test/n_train)). Cite journal version. — Our exact
    test.

11. Bouckaert, R. R., & Frank, E. (2004). Evaluating the replicability of
    significance tests for comparing learning algorithms. *PAKDD 2004*,
    LNCS 3056, 3-12. Springer. https://doi.org/10.1007/978-3-540-24775-3_3
    Replicability criterion; NB-corrected t on repeated k-fold CV most
    replicable, recommended over 5x2cv. — Empirical endorsement of our
    configuration (cite against a 5x2cv-proposing reviewer).

## D. Conformal prediction

12. Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic learning in
    a random world*. Springer. https://doi.org/10.1007/b106715
    (2nd ed. 2022: https://doi.org/10.1007/978-3-031-06649-8.)
    Founding monograph: distribution-free finite-sample coverage under
    exchangeability, any underlying predictor. — Root citation for our
    intervals.

13. Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L.
    (2018). Distribution-free predictive inference for regression. *JASA,
    113*(523), 1094-1111. https://doi.org/10.1080/01621459.2017.1307116
    Split/inductive conformal regression analysis. — Methods citation for
    the Stage-3 export's intervals.

14. Angelopoulos, A. N., & Bates, S. (2023). Conformal prediction: A
    gentle introduction. *Foundations and Trends in Machine Learning,
    16*(4), 494-591. https://doi.org/10.1561/2200000101
    Modern tutorial incl. coverage diagnostics. — Practitioner citation;
    report empirical coverage alongside intervals.

15. Randahl, D., Williams, J. P., & Hegre, H. (2026). Bin-conditional
    conformal prediction of fatalities from armed conflict. *Political
    Analysis, 34*(1), 96-108. https://doi.org/10.1017/pan.2025.10010
    (online 2025-07-30; R package pintervals.)
    First conformal methods paper in a polisci journal; coverage within
    outcome bins. Agent found NO other peer-reviewed polisci conformal
    application 2022-2026 (only preprints). — Our in-discipline precedent;
    its bin-conditional concern is a diagnostic to borrow for extreme
    positions.

## E. Downstream use of predicted measures

16. Fong, C., & Tyler, M. (2021). Machine learning predictions as
    regression covariates. *Political Analysis, 29*(4), 467-484.
    https://doi.org/10.1017/pan.2020.38
    Plugging predicted variables into regressions biases coefficients and
    understates uncertainty; correction via validation subsample. —
    Governs downstream use of our scores; our OOF predictions + intervals
    are the needed ingredients.

17. Egami, N., Hinck, M., Stewart, B. M., & Wei, H. (2023). Using
    imperfect surrogates for downstream inference: Design-based supervised
    learning for social science applications of large language models.
    *NeurIPS 2023*. arXiv:10.48550/arXiv.2306.04746 (VERIFIED: NeurIPS,
    not Science Advances).
    DSL doubly-robust estimator combining surrogate labels with
    gold-standard subsample. — Complements Fong & Tyler; directly relevant
    to Appendix B's LLM-scored positions.

18. Knox, D., Lucas, C., & Tam Cho, W. K. (2022). Testing causal theories
    with learned proxies. *Annual Review of Political Science, 25*,
    419-441. https://doi.org/10.1146/annurev-polisci-051120-111443
    (NOTE: verified title differs from the brief's guess.)
    Proxy error biases causal estimates sign-ambiguously; causal diagrams
    for when learned proxies are safe. — Frames our output as a learned
    proxy whose error structure we quantify (skill, fold-level
    uncertainty, conformal intervals, reliability flags).

## Strand synthesis (agent's)

Four moves: (1) supervised-measurement tradition legitimizes OOS
prediction of expert scores as measurement; (2) the DiC&M / J&H exchange
is the live cautionary tale our design answers point by point; (3)
Dietterich -> Nadeau-Bengio -> Bouckaert-Frank supplies the defensible
comparison protocol (exactly ours); (4) conformal prediction + the
downstream-use literature close the loop from benchmark to usable scores.
Positions the paper as a validity-first measurement contribution.

Verification notes: all DOIs resolved via 2+ index sources; Egami et al.
is NeurIPS 2023; Randahl et al. is 2026 print / 2025 online; Knox, Lucas
& Cho actual title as above.
