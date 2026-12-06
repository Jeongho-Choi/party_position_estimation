# Strand 1 — Classic text-scaling methods
(verified by search agent, 2026-12-06; 15 entries, chronological)

1. Laver, M., Benoit, K., & Garry, J. (2003). Extracting policy positions
   from political texts using words as data. *APSR, 97*(2), 311-331.
   https://doi.org/10.1017/S0003055403000698
   Wordscores: reference-text supervised scaling via word frequencies;
   validated vs expert surveys (UK/IE, cross-lingual DE). — Founding
   supervised text-to-position paper; our BoW-relfreq x penalized
   regression tier is its explicit generalization.

2. Martin, L. W., & Vanberg, G. (2008). A robust transformation procedure
   for interpreting political text. *Political Analysis, 16*(1), 93-100.
   https://doi.org/10.1093/pan/mpm010
   Wordscores rescaling distorts the metric; proposes alternative (and
   sparked Benoit & Laver reply, same issue 101-111). — Supervised
   regression trained in the CHES metric removes the rescaling problem by
   construction.

3. Slapin, J. B., & Proksch, S.-O. (2008). A scaling model for estimating
   time-series party positions from texts. *AJPS, 52*(3), 705-722.
   https://doi.org/10.1111/j.1540-5907.2008.00338.x
   Wordfish: unsupervised Poisson-IRT scaling, German manifestos
   1990-2005. — Canonical unsupervised alternative; its recovered
   dimension is whatever drives lexical variation.

4. Lowe, W. (2008). Understanding Wordscores. *Political Analysis, 16*(4),
   356-371. https://doi.org/10.1093/pan/mpn004
   Wordscores as approximate ideal-point/CA model; center bias; no
   coherent inference. — The first supervised scaler was an implicit,
   uncalibrated model; ours is the explicit modern version.

5. Benoit, K., Laver, M., & Mikhaylov, S. (2009). Treating words as data
   with error: Uncertainty in text statements of policy positions. *AJPS,
   53*(2), 495-513. https://doi.org/10.1111/j.1540-5907.2009.00383.x
   Text-based estimates are error-contaminated; simulation SEs. — Grounds
   treating text-derived quantities as noisy measurements with quantified
   uncertainty; motivates external (CHES) criterion.

6. Proksch, S.-O., & Slapin, J. B. (2009). How to avoid pitfalls in
   statistical analysis of political texts: The case of Germany. *German
   Politics, 18*(3), 323-344. https://doi.org/10.1080/09644000903055799
   Corpus-construction choices move Wordfish estimates. — Pipeline
   degrees of freedom are what our design holds fixed and benchmarks.

7. Proksch, S.-O., & Slapin, J. B. (2010). Position taking in European
   Parliament speeches. *BJPS, 40*(3), 587-611.
   https://doi.org/10.1017/S0007123409990299
   Wordfish on EP speeches recovers EU/national dimension, not
   left-right. — Clearest published illustration of why we anchor on
   expert-defined targets.

8. Lowe, W., Benoit, K., Mikhaylov, S., & Laver, M. (2011). Scaling policy
   preferences from coded political texts. *LSQ, 36*(1), 123-155.
   https://doi.org/10.1111/j.1939-9162.2010.00006.x
   Logit scaling of CMP category counts vs RILE. — Standard comparison
   point for manifesto-based L-R measures.

9. Grimmer, J., & Stewart, B. M. (2013). Text as data: The promise and
   pitfalls of automatic content analysis methods for political texts.
   *Political Analysis, 21*(3), 267-297. https://doi.org/10.1093/pan/mps028
   Field-defining review; scaling "relies heavily on the assumption that
   ideology dominates" word usage; validate, validate, validate. — Our
   taxonomy ancestry + core critique + validation imperative.

10. Hjorth, F., Klemmensen, R., Hobolt, S., Hansen, M. E., &
    Kurrild-Klitgaard, P. (2015). Computers, coders, and voters: Comparing
    automated methods for estimating party positions. *Research &
    Politics, 2*(2). https://doi.org/10.1177/2053168015580476
    Wordscores vs Wordfish on 254 DE/DK manifestos vs CMP/expert/voter
    benchmarks; supervised anchoring travels better. — Closest precursor
    in spirit: 2 methods, 2 countries, 1 dimension; we are the systematic
    version.

11. Lauderdale, B. E., & Herzog, A. (2016). Measuring political positions
    from legislative speech. *Political Analysis, 24*(3), 374-394.
    https://doi.org/10.1093/pan/mpw017
    Wordshoal: debate-specific Wordfish + factor aggregation; topic
    variation swamps position variation in pooled scaling. — Tacit
    concession that frequencies confound topic with position; our
    training-unit axis is the supervised analogue of scale-within,
    aggregate-across.

12. Bruinsma, B., & Gemenis, K. (2019). Validating Wordscores: The
    promises and pitfalls of computational text scaling. *Communication
    Methods and Measures, 13*(3), 212-227.
    https://doi.org/10.1080/19312458.2019.1594741
    Euromanifestos, 117 parties, 23 countries: Wordscores correlates
    poorly with expert measures incl. Chapel Hill. — Large-scale negative
    result against exactly our ground truth and setting; the bar our
    representations must clear.

13. Goet, N. D. (2019). Measuring polarization with text analysis:
    Evidence from the UK House of Commons, 1811-2015. *Political Analysis,
    27*(4), 518-539. https://doi.org/10.1017/pan.2019.2
    Unsupervised scaling performs poorly over long horizons; argues for
    supervised methods exploiting known labels. — PA precedent for our
    central design claim.

14. Däubler, T., & Benoit, K. (2022). Scaling hand-coded political texts
    to learn more about left-right policy content. *Party Politics,
    28*(5), 834-844. https://doi.org/10.1177/13540688211026076
    Bayesian scaling learns which CMP categories constitute left-right. —
    State of the art of the coded-text line; still routes through
    hand-coding; we bypass that stage.

15. Le Mens, G., & Gallego, A. (2025). Positioning political texts with
    large language models by asking and averaging. *Political Analysis*.
    Advance online (2025-01-27). https://doi.org/10.1017/pan.2024.29
    [vol/pages UNVERIFIED — cite as advance online]
    LLM ask-and-average scoring correlates >.90 with expert/crowd/
    roll-call benchmarks. — Current frontier; validates per-text LLM
    scoring, not a trained multilingual pipeline; Appendix B comparator.

Note: no peer-reviewed 2023-2026 audit of the conflict-driven-lexicon
assumption found beyond the supervised/LLM turn (Goet 2019 + Le Mens &
Gallego 2025 is the cleanest published arc). Wordkrill (Riesch 2025,
arXiv:2506.20275) is an unpublished Wordfish extension [UNVERIFIED].

## Strand synthesis (agent's)
Supervised branch (Wordscores) anchored to known scores but with an ad
hoc estimator needing repeated repair (Lowe 2008; Martin & Vanberg 2008)
and failing multilingual expert validation (Bruinsma & Gemenis 2019).
Unsupervised branch (Wordfish/Wordshoal) removed anchors at the price of
the identification problem Grimmer & Stewart named: the recovered
dimension is whatever dominates lexical conflict (Proksch & Slapin 2010),
and corpus choices move estimates. Coded-text line (Lowe et al. 2011;
Däubler & Benoit 2022) inherits CMP coding costs/error (Benoit et al.
2009). Comparative evidence is narrow but favors external anchoring
(Hjorth et al. 2015; Goet 2019); newest work jumps to LLM prompting
(Le Mens & Gallego 2025). GAP: no systematic benchmark of the modern
supervised pipeline (representation x unit x model) against expert-survey
ground truth under one fair CV protocol at scale.
