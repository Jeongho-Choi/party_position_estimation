# Strand 4 — Expert surveys and party position measurement/validity
(verified by search agent, 2026-12-06; 16 entries; verification notes at
bottom)

## A. The expert-survey tradition and CHES

1. Castles, F. G., & Mair, P. (1984). Left-right political scales: Some
   'expert' judgments. *EJPR, 12*(1), 73-88.
   https://doi.org/10.1111/j.1475-6765.1984.tb00080.x
   Founding expert survey: specialists place parties on a 0-10 L-R scale.
   — Anchors the lineage of our supervision target; CHES as the mature
   endpoint of a 40-year tradition.

2. Steenbergen, M. R., & Marks, G. (2007). Evaluating expert judgments.
   *EJPR, 46*(3), 347-366.
   https://doi.org/10.1111/j.1475-6765.2006.00694.x
   Psychometric tools (generalizability theory, inter-expert agreement)
   on the Chapel Hill surveys; valid, highly reliable positions. — Core
   methodological defense of CHES as ground truth; quantifies the
   measurement-error floor beneath our prediction ceiling. (Crossref
   spelling "judgments".)

3. Marks, G., Hooghe, L., Steenbergen, M. R., & Bakker, R. (2007).
   Crossvalidating data on party positioning on European integration.
   *Electoral Studies, 26*(1), 23-38.
   https://doi.org/10.1016/j.electstud.2006.03.007
   Expert vs CMP vs elite/mass measures on EU integration: experts most
   accurate. — Licenses CHES (not CMP scores) as target while using CMP
   texts as inputs.

4. Hooghe, L., Bakker, R., Brigevich, A., de Vries, C., Edwards, E.,
   Marks, G., Rovny, J., Steenbergen, M., & Vachudova, M. (2010).
   Reliability and validity of the 2002 and 2006 Chapel Hill expert
   surveys on party positioning. *EJPR, 49*(5), 687-703.
   https://doi.org/10.1111/j.1475-6765.2009.01912.x
   High reliability on ideology/EU dimensions; convergent validity vs
   CMP, Benoit-Laver, Rohrschneider-Whitefield. — The CHES validity
   dossier; expert-count/agreement stats behind our "~15 experts/party ->
   ceiling R² ≈ .97-.98" argument.

5. Bakker, R., de Vries, C., Edwards, E., Hooghe, L., Jolly, S., Marks,
   G., Polk, J., Rovny, J., Steenbergen, M., & Vachudova, M. A. (2015).
   Measuring party positions in Europe: The Chapel Hill expert survey
   trend file, 1999-2010. *Party Politics, 21*(1), 143-152.
   https://doi.org/10.1177/1354068812462931
   First CHES trend file. — Citation for the pre-2014 portion of our CHES
   stack; its harmonization defines which targets exist across waves.

6. Jolly, S., Bakker, R., Hooghe, L., Marks, G., Polk, J., Rovny, J.,
   Steenbergen, M., & Vachudova, M. A. (2022). Chapel Hill Expert Survey
   trend file, 1999-2019. *Electoral Studies, 75*, 102420.
   https://doi.org/10.1016/j.electstud.2021.102420
   Current canonical trend-file paper: 1,196 party-year observations. —
   Primary dataset citation for the label source (our 1999-2024 stack
   extends it; cite chesdata.eu release notes for the 2024 wave); the
   1,196 count is the baseline for our coverage-extension claim.

7. Lindstädt, R., Proksch, S.-O., & Slapin, J. B. (2020). When experts
   disagree: Response aggregation and its consequences in expert surveys.
   *PSRM, 8*(3), 580-588. https://doi.org/10.1017/psrm.2018.52
   With heterogeneously informed experts, median/modal aggregation beats
   the mean; applied to CHES. [Bootstrap error-propagation framing is in
   the working-paper version; attribution to the published note
   UNVERIFIED.] — Defines the irreducible noise in our training labels;
   our "share of attainable R²" framing leans on this literature.

## B. Expert surveys vs manifesto measures

8. Benoit, K., & Laver, M. (2006). *Party policy in modern democracies*.
   Routledge. https://doi.org/10.4324/9780203028179
   47-democracy expert-survey program. — Expert surveys scale beyond the
   EU (relevant to our non-CHES extension); the standard comparison
   survey for CHES validity.

9. Benoit, K., & Laver, M. (2007). Estimating party policy positions:
   Comparing expert surveys and hand-coded content analysis. *Electoral
   Studies, 26*(1), 90-107.
   https://doi.org/10.1016/j.electstud.2006.04.008
   Expert L-R vs CMP scores: random error + systematic differences
   (saliency-based scaling). — Core justification for predicting expert
   scores FROM text rather than using CMP's own scales.

10. Ecker, A., Jenny, M., Müller, W. C., & Praprotnik, K. (2022). How and
    why party position estimates from manifestos, expert, and party elite
    surveys diverge. *Party Politics, 28*(3), 528-540.
    https://doi.org/10.1177/1354068821990298
    Expert-elite congruence > either with manifesto estimates; manifesto
    scores show centrist bias and are the outlier. — Most recent
    divergence evidence; predicts the residual structure (manifesto
    centrism) our models must overcome.

## C. The manifesto corpus side

11. Budge, I., Klingemann, H.-D., Volkens, A., Bara, J., & Tanenbaum, E.
    (2001). *Mapping policy preferences: Estimates for parties, electors,
    and governments 1945-1998*. Oxford University Press. (No DOI.)
    Canonical CMP/MRG volume; saliency-theory coding scheme. — Foundation
    citation for the corpus; the quasi-sentence unit is literally our
    "quasi" chunking unit.

12. Lehmann, P., Franzmann, S., Al-Gaddooa, D., Burst, T., Ivanusch, C.,
    Regel, S., Riethmüller, F., Volkens, A., Weßels, B., & Zehnter, L.
    (2024). The Manifesto Data Collection. Version 2024a [Data set].
    WZB/IfDem. https://doi.org/10.25522/manifesto.mpds.2024a
    IMPORTANT: our pipeline uses MPDataset_MPDS2025a — the 2025a DOI
    (10.25522/manifesto.mpds.2025a) resolves, but its author list is
    [UNVERIFIED]; confirm via manifestoR::mp_cite() or the dataset page
    and CITE 2025a, not 2024a.

13. Mikhaylov, S., Laver, M., & Benoit, K. (2012). Coder reliability and
    misclassification in the human coding of party manifestos. *Political
    Analysis, 20*(1), 78-91. https://doi.org/10.1093/pan/mpr047
    Low inter-coder agreement at the quasi-sentence level across the
    56-category scheme. — Cuts both ways, usefully: undermines CMP-scale
    positions as criterion (supporting CHES as target) AND implies
    learning from raw text rather than error-prone category codes — our
    design.

## D. Global expert benchmarks + linking infrastructure

14. Lührmann, A., Düpont, N., Higashijima, M., Kavasoglu, Y. B.,
    Marquardt, K. L., Bernhard, M., Döring, H., Hicken, A., Laebens, M.,
    Medzihorsky, J., Neundorf, A., Reuter, O. J., Ruth-Lovell, S.,
    Weghorst, K. R., Wiesehomeier, N., Wright, J., et al. (2020).
    Varieties of Party Identity and Organization (V-Party) Dataset V1
    [Data set]. V-Dem Project. https://doi.org/10.23696/vpartydsv1
    [full 20+ author ordering UNVERIFIED — check official codebook; if V2
    used, cite Lindberg et al. 2022, https://doi.org/10.23696/vpartydsv2]
    Global expert-coded party dataset via V-Dem Bayesian IRT (Pemstein et
    al. 2020). — Designated external benchmark for non-CHES-country
    validation (stage3_validate external module).

15. Norris, P. (2020). Measuring populism worldwide. *Party Politics,
    26*(6), 697-717. https://doi.org/10.1177/1354068820927686
    Global Party Survey: 1,861 experts, 1,043 parties, 163 countries;
    CHES-compatible items. — Second external benchmark; item
    compatibility makes correlations directly interpretable.

16. Döring, H., & Regel, S. (2019). Party Facts: A database of political
    parties worldwide. *Party Politics, 25*(2), 97-109.
    https://doi.org/10.1177/1354068818820671
    Stable party identifiers crosswalked across CMP/CHES/ParlGov/V-Party.
    — Citation for our CHES↔CMP crosswalk (master_party_link); our
    hand-verified fix workflow extends exactly this infrastructure.

## Strand synthesis (agent's)

From Castles & Mair (1984) through Benoit & Laver (2006) to CHES, whose
psychometric credentials are the best documented of any party-position
measure (Steenbergen & Marks 2007; Hooghe et al. 2010; trend files Bakker
2015 / Jolly 2022). Three organizing results: (1) cross-validation makes
experts the preferred criterion while manifesto-derived scores diverge
with centrist bias (Marks 2007; Benoit & Laver 2007; Ecker 2022), and CMP
human coding carries substantial quasi-sentence misclassification
(Mikhaylov 2012) — jointly justifying learning CHES targets from raw
text, with CMP scales as neither target nor feature. (2) Expert measures
are themselves noisy (Lindstädt 2020): a reliability-bounded prediction
ceiling makes our "share of attainable R²" framing honest. (3)
Infrastructure closes the loop: Party Facts supplies the crosswalk,
versioned Manifesto releases supply the text, and V-Party + GPS supply
independent expert benchmarks exactly where CHES is silent — where our
coverage extension must be validated rather than assumed.

## Verification notes
Fully verified: entries 1-13 (except noted), 15, 16. Partially verified:
entry 12 (cite MPDS2025a, author list unconfirmed); entry 14 (V-Party V1
DOI + lead authors verified, middle ordering unconfirmed); entry 7
(bootstrap attribution). Steenbergen & Marks title spelling per Crossref
("judgments").
