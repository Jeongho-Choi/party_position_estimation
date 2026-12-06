# What Works for Measuring Party Positions from Text? A Multilingual Benchmark of Representations, Training Units, and Models against Expert Surveys

Draft v1 — 2026-12-06. Target: Political Analysis / PSRM, ~10,000 words.
Stage-3 numbers still computing on the cluster appear as bracketed
placeholders: [S3-TUNE], [S3-LOCO], [S3-TEMP], [S3-EXT], [S3-FINAL].

## Abstract

Two decades after Wordscores, applied researchers who need party
positions from political text face a bewildering menu of methods — word
counts, static embeddings, contextualized embeddings, multilingual
transformers, domain-adapted transformers — and almost no systematic
evidence about which choices matter. We provide that evidence. Using
1,028 Chapel Hill Expert Survey (CHES) evaluations matched to 924
machine-readable party manifestos in 28 languages (1999–2024), we
benchmark 23 text representations crossed with three training units
(per-language, per-country, pooled multilingual) and ten supervised
regression models on all 73 CHES target dimensions, under a single
leakage-controlled repeated cross-validation protocol with paired
fold-level inference — 1.82 million evaluated candidate specifications.
Three findings organize the results. First, domain fine-tuning is
decisive: a manifesto-tuned multilingual transformer (ManifestoBERTa)
beats its own frozen source checkpoint (XLM-R-large) in 69% of 139,432
matched comparisons, a clean single-factor estimate of the value of
domain adaptation. Second, lightweight contextualization (à la carte
embeddings) contributes approximately nothing at the document level —
a 49–50% win rate against its own base vectors. Third, pooled
multilingual training helps only in genuinely shared representation
spaces: unaligned static embeddings, run as negative controls, fail as
predicted, isolating the mechanism. A single pooled multilingual model
recovers left–right position with cross-validated R² of 0.73 against
experts — roughly [65–74% — recheck after S3-TUNE] of the ceiling
implied by expert disagreement — while internal dissent, blurring, and
issue salience remain largely unrecoverable from manifestos. We
translate the benchmark into measurement: per-target model selection by
corrected paired tests, conformal prediction intervals, and
CHES-calibrated scores that extend expert-survey coverage by a factor of
2.4 to 3.6. [S3-FINAL: final coverage and interval numbers.]

## 1. Introduction

Party positions are among the most frequently used quantities in
comparative politics, and political text is their most abundant source.
Since Laver, Benoit, and Garry (2003) introduced Wordscores, an entire
methodological literature has promised to turn manifestos and speeches
into position estimates: unsupervised scaling models (Slapin and Proksch
2008; Lauderdale and Herzog 2016), word embeddings (Rheault and Cochrane
2020), cross-lingual sentence encoders (Licht 2023), domain-adapted
transformers (Burst et al. 2024), and, most recently, instruction-tuned
large language models prompted to read and score texts directly (Le Mens
and Gallego 2025; Ornstein, Blasingame, and Truscott 2025). Yet an
applied researcher who today needs, say, immigration positions for
Central European parties in 2006 — or for any party-year that expert
surveys never covered — confronts this menu with remarkably little
systematic guidance. Individual papers validate individual methods,
typically on one language, one dimension, and one benchmark of
convenience. No study has compared the modern text-to-position pipeline
end to end: which text representation, trained on which unit of data,
with which supervised model, best recovers expert-survey positions —
and which of those choices actually matter.

This paper provides that comparison. We treat the Chapel Hill Expert
Survey (CHES) — the best-validated instrument for European party
positions (Steenbergen and Marks 2007; Hooghe et al. 2010; Jolly et al.
2022) — as a continuous supervision target, and the Manifesto Project
corpus (Lehmann et al. 2025) as the text source. Matching the two
through the Party Facts crosswalk (Döring and Regel 2019), with
hand-verified recovery of missing links, yields 924 labeled manifestos
in 28 languages spanning 1999–2024, with up to 73 distinct CHES target
dimensions per manifesto. On this common ground we benchmark the full
factorial pipeline: 23 text representations spanning the field's entire
ladder (bag-of-words variants; four static pretrained embedding
families; à la carte contextualized embeddings; frozen and
domain-fine-tuned multilingual transformers), crossed with three
training units (per-language, per-country-language, and pooled
multilingual) and ten supervised regression models ranging from a
mean-prediction floor through penalized linear models to gradient
boosting. Every candidate runs under an identical repeated five-fold,
five-repeat cross-validation with a fixed fold partition, train-only
vocabulary and weighting to exclude leakage, and Nadeau–Bengio corrected
paired tests for all comparisons — 1.82 million candidate
specifications, of which 788,134 clear the minimum-data screen.

The design does two things a scattered validation literature cannot.
First, because several representation pairs differ in exactly one
factor, the benchmark yields clean attributions rather than horse-race
rankings. ManifestoBERTa is XLM-R-large fine-tuned on Manifesto Project
annotations — the same checkpoint, differing only in domain adaptation —
so their gap is a paired, significance-tested estimate of what domain
fine-tuning is worth for position measurement. À la carte (ALC)
embeddings are induced from the same base vectors they contextualize
(Khodak et al. 2018; Wirsching et al. 2025), so their gap isolates
lightweight contextualization. And pooled multilingual training is run
not only for representations that share a cross-lingual space (aligned
fastText, XLM-R, ManifestoBERTa) but also — as designed negative
controls — for unaligned static embeddings where pooling mixes
incommensurable coordinate systems: if pooled gains came merely from
larger training sets, the controls would gain too.

Second, the benchmark disciplines claims that the field currently makes
on faith. The cautionary tale of Di Cocco and Monechi (2022) and
Jankowski and Huber (2023) showed how easily a supervised pipeline can
learn the wrong thing while passing a correlational validation. Our
protocol is built against that failure mode: direct supervision on
expert scores rather than propagated labels, strict train-only feature
construction, an explicit no-information baseline for every target, and
paired fold-level inference throughout.

Three results organize the findings. (1) Domain fine-tuning is the
single most consequential choice in the pipeline: ManifestoBERTa beats
frozen XLM-R-large in 69.1% of 139,432 matched specification pairs
(median RMSE improvement 0.14 on CHES scales), with corrected paired
t-statistics between 2.8 and 11.3 on the flagship configuration's core
dimensions. (2) Lightweight contextualization adds approximately
nothing at the document level: ALC embeddings beat their own base
vectors in 49–50% of matched pairs — a coin flip — with median RMSE
improvement of 0.000. The contrast between these two effects is the
paper's central substantive lesson: what improves text-based position
measurement is not more sophisticated aggregation of general-purpose
semantics, but exposure to the domain's own language of position-taking.
(3) Pooled multilingual training works, but only in shared spaces:
pooled ManifestoBERTa attains a mean skill of 0.260 across all 73
targets, against 0.037–0.073 for the unaligned negative controls, and
pooled training matches per-language training for the shared-space
representations — so a single multilingual model suffices, dramatically
simplifying deployment.

The benchmark also maps the limits of the enterprise. Position-style
targets (left–right, economic, cultural, EU, immigration) are well
recovered — cross-validated R² of 0.62–0.73 against experts on the
flagship configuration, which is roughly [65–74%; recheck after
S3-TUNE] of the ceiling implied by inter-expert reliability. But
dissent, position-blurring, and issue-salience targets remain largely
out of reach (mean skill 0.19 versus 0.32 for positions, with several
near zero) at identical sample sizes: manifestos state positions; they
do not confess internal division or strategic ambiguity.

Finally, we take the benchmark to its practical conclusion. A per-target
selection rule chooses the winning model by corrected paired test;
hyperparameters are tuned by nested cross-validation [S3-TUNE];
leave-one-country-out and temporal holdouts probe transfer [S3-LOCO,
S3-TEMP]; and the resulting models export CHES-calibrated scores with
split-conformal prediction intervals for every manifesto with text —
extending expert-survey coverage from 924 labeled party-years to 2,255
within CHES countries (2.4×) and 3,290 including countries CHES never
surveyed (3.6×), each score carrying a reliability flag derived from the
benchmark itself [S3-FINAL]. Validation against independent global
expert datasets (V-Party, Global Party Survey) assesses the scores
precisely where extrapolation is least certain [S3-EXT].

Section 2 situates the design in the scaling, embedding, transformer,
and expert-survey literatures. Section 3 details data and design.
Section 4 reports the benchmark. Section 5 moves from benchmark to
measurement. Section 6 distills guidance for applied researchers.

## 2. Measuring party positions from text

### 2.1 Unsupervised scaling and its identification problem

The first generation of text-scaling methods split on whether known
positions anchor the estimates. Wordscores (Laver, Benoit, and Garry
2003) transferred scores from reference to virgin texts via word
frequencies; subsequent scrutiny showed its rescaling step distorts the
metric (Martin and Vanberg 2008) and that the estimator is an implicit,
uncalibrated ideal-point model with a center bias and no coherent
inference theory (Lowe 2008). Wordfish removed the anchors, estimating
positions as latent traits in a Poisson model of word counts (Slapin
and Proksch 2008). The price was identification: the recovered dimension
is whatever dominates lexical variation, which need not be ideology.
Applied to European Parliament speeches, Wordfish recovers a
pro/anti-EU dimension rather than left–right (Proksch and Slapin 2010);
corpus-construction choices move the estimates (Proksch and Slapin
2009); and Wordshoal's debate-level factor structure (Lauderdale and
Herzog 2016) is best read as a concession that topic variation swamps
position variation in pooled frequency scaling. Grimmer and Stewart
(2013) named the general problem: scaling "relies heavily on the
assumption that ideology dominates" word usage, an assumption to be
validated, not presumed.

The comparative evidence, though thin, consistently favors external
anchoring. Hjorth et al. (2015) find Wordscores travels better than
Wordfish against expert and voter benchmarks in Germany and Denmark;
Goet (2019) finds unsupervised scaling performs poorly over long
horizons in the UK Commons and argues directly for supervised methods
that exploit known labels. Yet the largest multilingual validation of
the supervised branch is a negative result: across 117 parties in 23
countries, Wordscores correlates poorly with expert measures including
Chapel Hill (Bruinsma and Gemenis 2019). The supervised idea survived;
its 2003-vintage estimator did not. What replaced it — regularized
regression on modern text representations — has never been benchmarked
systematically in this domain. That is the gap this paper fills.

### 2.2 From counts to embeddings to transformers

The representation side of the pipeline has its own trajectory. Dense
word vectors (Mikolov et al. 2013; Pennington, Socher, and Manning
2014), subword-aware fastText (Bojanowski et al. 2017), and pretrained
multilingual releases (Grave et al. 2018) made general-purpose
semantics freely available; political science validated them for
ideological placement (Rheault and Cochrane 2020) and established that
pretrained vectors suffice for most applied purposes (Rodriguez and
Spirling 2022). À la carte embeddings (Khodak et al. 2018) added cheap
corpus-specific contextualization and, through embedding regression
(Rodriguez, Spirling, and Stewart 2023) and the 157-language resource
release of Wirsching et al. (2025), became the discipline's standard
upgrade path — validated, however, only intrinsically (reconstruction
quality), never against a downstream measurement criterion.
Cross-lingual alignment (Lample et al. 2018; Joulin et al. 2018)
produced static vectors in one shared space across 44 languages;
despite being free and multilingual, these RCSLS-aligned vectors have
essentially no published political-science application to position
measurement.

Multilingual transformers changed the economics of all of this. XLM-R
(Conneau et al. 2020) put 100 languages in one encoder; political
science absorbed it mostly through classification, finding that
transformers beat dictionaries and static embeddings (Widmann and Wich
2023), that frozen multilingual sentence embeddings enable
cross-lingual supervised learning (Licht 2023), and that Manifesto
Project annotations transfer across domains (Osnabrügge, Ash, and
Morelli 2023). Scattered results point to the value of domain
adaptation — small in-domain fine-tuning beats large cross-domain
training (Wang 2023), inherited fine-tuning economizes on annotation
(Laurer et al. 2024), architecture comparisons find domain-adaptive
pretraining helps (Timoneda and Vallejo Vera 2025) — but always on
classification tasks, and always with checkpoint and training data
confounded. ManifestoBERTa (Burst et al. 2024), an XLM-R-large
fine-tuned on roughly 1.7 million coded manifesto statements, makes the
clean test possible: same checkpoint, differing only in domain
fine-tuning.

The newest entrants skip training altogether: LLMs prompted to read and
place texts correlate above .90 with expert and roll-call benchmarks
(Le Mens and Gallego 2025; see also Gilardi, Alizadeh, and Kubli 2023;
Törnberg 2024; Ornstein, Blasingame, and Truscott 2025), and bespoke
transformer architectures now produce released position datasets
(Nguyen 2026). But proprietary models carry reproducibility and
contamination costs (Palmer, Smith, and Spirling 2024), and Halterman
and Keith (2026) explicitly flag the Manifesto corpus as likely present
in LLM pretraining data. CHES scores are equally public: an LLM
"predicting" CHES from a manifesto may be recalling, not reading. No
published audit isolates that confound for party-position scoring; our
appendix design (masked texts, obscure-party subsamples, an open model)
addresses it, and our out-of-fold pipeline predictions provide the
supervised baseline such audits need.

### 2.3 Expert surveys as the calibration target

Using CHES as ground truth requires defending both the target and the
direction of inference. The expert-survey tradition runs from Castles
and Mair (1984) through the 47-democracy program of Benoit and Laver
(2006) to CHES, whose psychometric credentials are the best documented
of any party-position measure: high inter-expert reliability and
convergent validity across independent expert surveys (Steenbergen and
Marks 2007; Hooghe et al. 2010), harmonized trend files spanning
1999–2019 (Bakker et al. 2015; Jolly et al. 2022). Every systematic
cross-validation finds expert surveys the preferred criterion, with
manifesto-derived scores the outlier, exhibiting centrist bias (Marks
et al. 2007; Benoit and Laver 2007; Ecker et al. 2022); the CMP's own
hand-coding carries substantial quasi-sentence-level misclassification
(Mikhaylov, Laver, and Benoit 2012). This jointly justifies our design:
learn expert targets from raw manifesto text, using the CMP's coded
scales as neither target nor feature.

Expert measures are nonetheless noisy — finite panels, aggregation
choices (Lindstädt, Proksch, and Slapin 2020) — which matters in two
ways. It imposes a reliability-bounded ceiling on attainable prediction
accuracy, which we quantify and report against, and it cautions against
over-reading small performance gaps, which our paired fold-level tests
address. Finally, the supervised-measurement literature defines the
validation bar. Hopkins and King (2010) founded the paradigm; Di Cocco
and Monechi (2022) became its cautionary tale when Jankowski and Huber
(2023) showed, by label reshuffling, that a well-correlated supervised
populism score had learned party identity rather than populism.
Correlation with a benchmark is necessary, not sufficient; the design
must rule out circular or leaking supervision. Our protocol — direct
supervision on expert scores, train-only vocabularies and weights,
explicit no-information baselines, paired corrected inference
(Dietterich 1998; Nadeau and Bengio 2003; Bouckaert and Frank 2004) —
is built to that bar.

### 2.4 The gap

Each strand validates a piece; none benchmarks the pipeline.
Representation papers validate intrinsically or on classification;
scaling papers compare two methods on a language or two; LLM papers
report correlations without supervised comparators or contamination
control. The field's folk wisdom — "fine-tuning helps," "multilingual
pooling works," "embeddings beat counts" — rests on evidence that
confounds checkpoint with data, task with representation, and n with
representation space. A fair factorial benchmark against the
discipline's best-validated external criterion, with paired inference
and leakage control, is the missing piece. We supply it.

## 3. Design

### 3.1 Data: manifestos, expert scores, and their linkage

Texts come from the Manifesto Project corpus (Lehmann et al. 2025):
5,231 machine-readable manifestos after deduplication to the latest
manifesto per party–election-year. Labels come from a CHES stack built
for this study: the 1999–2024 trend file extended, at the level of
individual (party, survey-year) evaluations, with wave-file rows the
trend omits — including the entire 2017 flash wave and the
Turkey/Norway/Switzerland/Iceland supplements — with wave-to-trend
naming drift harmonized, scale drift corrected by affine maps estimated
on overlapping parties (r² > 0.99), and supplement election years
derived from the CMP election calendar (validated at 97.5–100%
agreement against CHES's own election-year assignments). The stack
holds 1,701 evaluations on up to 73 harmonized target dimensions:
general left–right, economic and social (GAL/TAN) axes, EU positions
and salience, 40-plus policy positions, and the dissent, blurring, and
salience diagnostics.

CHES and CMP identify parties differently; we link them through the
Party Facts crosswalk (Döring and Regel 2019), unioned with CHES's own
wave-specific CMP codes (which track party code changes the crosswalk
misses), under a country-concordance guard, degree-counting resolution
of multi-link ambiguities, explicit arbitration of known conflicts, and
a hand-review workflow for unmatched parties with name-similarity
suggestions and temporal sanity checks (a party evaluated before its
founding cannot be matched; approving such links is the main
contamination risk in linkage, and our review vocabulary distinguishes
direct matches, predecessor-lineage matches, and rejections).
Hand-approved recoveries add four party-links. The result: 1,031
labeled (party, election-year) evaluations, of which 924 attach to a
manifesto with usable text — the training corpus — in 28 languages.
Labels are matched to the temporally closest CHES wave (match_close);
a wave-averaged variant (match_avg) serves as robustness and proves
indistinguishable (median paired skill difference 0.000).

The train/test split is definitional, not random: a manifesto is
training data if its party-year has a CHES label, and a prediction
target otherwise. All 73 targets share one feature space per
representation; targets differ in which manifestos are labeled
(n = 221 to 924).

### 3.2 Axis A: 23 text representations

Representations are organized as the ladder applied researchers
actually climb (Table 1), with each tier's inclusion justified by use
in the literature, and — crucially — with specific pairs differing in
exactly one factor.

**Tier 1: Bag-of-words (3).** Raw counts; relative frequencies (counts
over document length), isolating the length effect; and TF-IDF, adding
inverse document frequency (sklearn's L2 normalization already removes
length, so the ladder is cumulative). ICU tokenization per language;
per-target vocabularies computed on training documents only.

**Tier 2: Static pretrained embeddings (8).** Four families × two
aggregations (unweighted mean; TF-IDF-weighted mean): fastText trained
on Common Crawl + Wikipedia (Grave et al. 2018), the Wikipedia-only
fastText retrain and GloVe of Wirsching et al. (2025), and RCSLS-aligned
fastText (Joulin et al. 2018), whose 44 languages live in one shared
space. We frame this tier as "the pretrained families political
scientists actually use" and do not claim single-factor attributions
within it: CC+Wiki versus Wiki differs in corpus and architecture;
fastText versus GloVe differs in objective. The aligned family is
distributed without subword information, so out-of-vocabulary tokens
drop (as with GloVe); embedding coverage is measured and reported.

**Tier 3a: À la carte embeddings (4).** ALC contextualization (Khodak
et al. 2018) of the Tier-2 Wikipedia vectors, fastText and GloVe
variants (Wirsching et al. 2025), × mean/TF-IDF aggregation. Because
ALC transforms the same base vectors, wiki-fastText versus ALC-fastText
(and GloVe likewise) isolates contextualization as a single factor.

**Tier 3b: Transformers (8).** XLM-R-large (Conneau et al. 2020),
frozen, and ManifestoBERTa (Burst et al. 2024), frozen — the latter
fine-tuned from the former on ~1.7M coded manifesto statements, so the
pair isolates domain fine-tuning — × two chunking schemes (fixed-length
windows; the corpus's own quasi-sentences, falling back to fixed where
annotations are absent) × two poolings (mean over tokens and chunks;
CLS). Type-level IDF weights are conceptually mismatched with
token-level contextual vectors, so TF-IDF pooling is not used in this
tier. End-to-end fine-tuning on CHES itself is deliberately excluded
from the main design — the main pipeline is always representation →
supervised model — and is assessed as an appendix comparison.

[TABLE 1 HERE: the 23 representations, grouped by tier, with source,
dimensionality, aggregations, and which clean single-factor pairs they
form.]

### 3.3 Axis B: training units

The same features can be assembled into training sets three ways.
Per-**language** models pool all manifestos sharing a language;
per-**country** models train within a country-language cell (Belgium
contributes separate French and Dutch units); and **pooled** models
concatenate all languages into one training set per target. Pooling is
only coherent when representations share a space across languages, and
this is a hypothesis to test, not assume: we therefore run pooled
training for every dense representation, designating the unaligned
static and ALC families as negative controls. If pooled gains for
aligned fastText and the transformers reflect the shared space, the
controls — which mix incommensurable coordinate systems but enjoy the
same larger n — should fail; if gains reflect n alone, controls should
gain equally. The wiki-fastText(pooled) versus aligned-fastText(pooled)
contrast prices the alignment transform directly. Bag-of-words is
excluded from pooling on engineering grounds (a cross-language union
vocabulary explodes the feature architecture), which we note as an
engineering, not principled, exclusion. Document vectors from frozen
encoders are identical whichever unit they are assembled into, so the
language/country comparison isolates effect heterogeneity rather than
representation differences.

### 3.4 Axis C: supervised models

Ten models form a simple-to-flexible ladder, all common in political
science: a mean-prediction dummy (the no-information floor that
anchors skill scores); OLS, which with p ≫ n is the minimum-norm
solution and documents why penalization is needed; ridge, lasso, and
elastic net with CV-selected penalties inside standardization
pipelines; linear and RBF support-vector regression; random forests;
gradient-boosted trees; and XGBoost. kNN, PLS, and BART were considered
and excluded as rare in applied political science (BART noted in a
footnote). Scale-sensitive models are standardized within each training
fold.

### 3.5 Protocol: evaluation, leakage control, and inference

Every eligible candidate — a (representation × unit × group × model ×
target) cell with at least 15 labeled documents and a non-constant
target — is evaluated by RepeatedKFold cross-validation, 5 folds × 5
repeats, under one fixed seed, so all candidates face identical fold
partitions. We report RMSE, MAE, median AE, and R², averaged over
successful folds, plus the full vector of 25 fold RMSEs for every
candidate: identical partitions make all comparisons paired at the fold
level. Because CHES targets differ in scale and difficulty, the primary
cross-target metric is skill = 1 − RMSE/RMSE_dummy, the proportional
error reduction over the mean predictor.

Leakage control follows the Jankowski–Huber bar. Vocabularies and
TF-IDF weights are fit on training documents only, within the
train/test definition above (test-only terms receive zero weight);
penalized models select hyperparameters inside each training fold;
no CHES-derived information enters any feature. One residual deviation
is documented: the embedding scripts' minimum-term-frequency token
prefilter counts over the full subset corpus (label-free, shared across
targets) for runtime reasons.

Inference uses the Nadeau–Bengio (2003) corrected resampled t-test —
fold-difference variance inflated by (1/25 + 1/4) for our 5×5 design —
the configuration Bouckaert and Frank (2004) found most replicable for
repeated k-fold comparisons, applied to the paired 25-fold RMSE vectors.
Naive CV t-tests are anticonservative because folds share training data
(Dietterich 1998); every significance claim in the paper uses the
corrected test.

Two grid cells are excluded on measured computational grounds and
footnoted where relevant: lasso and elastic net on pooled transformer
features (nested coordinate-descent CV at n ≈ 760, p = 1024 costs
roughly 3 CPU-hours per candidate, ~4,000 CPU-hours for the cells;
ridge's closed-form CV represents the penalized-linear family in that
unit, and the sparse models' contribution is fully observed in the
language and country units).

## 4. Results

### 4.1 The grid at a glance

Of 1,819,624 candidate specifications, 788,134 pass the minimum-data
screen and complete cross-validation; the rest are screened by the
15-document minimum (predominantly country-language cells for sparse
targets) or constant targets. Three regularities are visible before
any formal comparison. First, representation matters more than model:
the spread in mean skill across representations within a competent
model (ridge) is several times the spread across competent models
within the best representation. Second, the model ladder behaves as
theory predicts: OLS fails catastrophically where p ≫ n, the penalized
linear models and gradient boosting are consistently strong, and
nothing reliably beats ridge on transformer features — a 1,024-dimensional
dense representation with CV-selected shrinkage is hard to improve on
with 924 observations. Third, the dummy floor is not decorative:
for the hardest targets, many expensively engineered candidates fail
to clear it, which is precisely the information a benchmark should
surface.

[TABLE 2 HERE: mean skill by representation family × model family ×
unit, eligible candidates, match_close. Full grid in Appendix B.]

The flagship configuration — ManifestoBERTa, pooled across all
languages, fixed-window chunking, mean pooling, ridge — attains mean
skill 0.269 (median 0.279) across all 73 targets, and the headline
dimensions are strong in absolute terms: cross-validated R² of 0.726
(ridge) to 0.729 (GBRT) for general left–right (RMSE 1.17 on the 0–10
CHES scale, against a dummy RMSE of 2.25), 0.712 for economic
left–right, 0.623 for GAL/TAN, 0.624 for EU position, 0.639 for
immigration policy, with n = 924 for the core axes (Table 3). A single
multilingual model, trained once, produces these numbers for 28
languages simultaneously.

[TABLE 3 HERE: flagship per-target results — ridge and GBRT R², RMSE,
dummy RMSE, skill, n — for the core position targets and the hard
targets; full 73-target table in Appendix B.]

### 4.2 Fine-tuning is decisive; contextualization is not

The two clean single-factor comparisons are the paper's analytical
core, and they point in opposite directions.

**Domain fine-tuning (ManifestoBERTa vs frozen XLM-R-large).** Across
all 139,432 specification pairs matched on every other grid dimension,
the fine-tuned model wins 69.1%, with a median RMSE improvement of
0.141 on CHES scales. On the flagship configuration's core dimensions
the corrected paired tests are decisive: t between 6.0 and 11.3
(p < 10⁻⁴) under GBRT and between 2.8 and 5.2 (p ≤ .011) under ridge.
The effect is causally interpretable in the narrow, useful sense:
same architecture, same checkpoint, same frozen deployment — the only
difference is exposure to 1.7 million coded manifesto statements.
Domain adaptation, inherited for free from the Manifesto Project,
is worth more than every other pipeline choice we measure.

**Lightweight contextualization (ALC vs own base vectors).** Across
67,580 matched pairs each, ALC-fastText beats wiki-fastText 49.2% of
the time and ALC-GloVe beats wiki-GloVe 50.1% — coin flips — with
median RMSE improvements of 0.0000 and 0.0001. The null is informative
rather than embarrassing for ALC: the method was designed to induce
vectors for rare words and short phrases (Khodak et al. 2018), and its
political-science validation is intrinsic or term-level (Rodriguez,
Spirling, and Stewart 2023; Wirsching et al. 2025). Our result marks a
boundary condition: averaged into document vectors for thousands-of-
words manifestos, the contextualizing transform washes out. Researchers
using ALC for term-level description lose nothing; researchers hoping
it upgrades document-level measurement gain nothing.

The juxtaposition is the lesson. Both upgrades are "contextual"; only
one moves measurement. What matters is not sophistication in
aggregating general-purpose semantics but exposure to the domain's own
language of position-taking.

[FIGURE 1 HERE: paired RMSE improvement distributions, mb−xlm and
alc−wiki, with win rates; flagship NB test results inset.]

### 4.3 Training units: pooling works only in shared spaces

Within the pooled unit (ridge, mean aggregation), the shared-space
representations cluster far above the controls: ManifestoBERTa 0.260
and XLM-R 0.158 mean skill (n = 146 target-cells each), aligned
fastText 0.110, against 0.037–0.073 for the five unaligned controls
(Table 4). The negative controls fail exactly as the shared-space
mechanism predicts — pooling incommensurable coordinate systems with
the same enlarged n yields skill at or below per-language levels —
so pooled gains cannot be an n story. The aligned-versus-wiki-fastText
contrast prices the RCSLS alignment itself: identical base vectors,
one transform, roughly tripled pooled skill (0.110 vs 0.052). Within
per-language training, alignment is approximately costless (42.8% win
rate against unaligned wiki vectors, median ΔRMSE 0.000), so the
alignment step buys cross-lingual pooling without sacrificing
monolingual performance.

For the transformers, pooled training matches or exceeds per-language
training while estimating one model instead of twenty-eight; pooled
ManifestoBERTa is indistinguishable from its best per-language
configuration on the core axes. The deployment implication is blunt:
a single multilingual model suffices, and the per-language/per-country
units earn their keep only as heterogeneity diagnostics.

[TABLE 4 HERE: pooled-unit mean skill by representation, shared-space
vs negative controls, from Section 4.3 numbers.]

### 4.4 What manifestos can and cannot reveal

Performance is sharply structured by target type at matched sample
sizes. Position-style targets (44 of 73) average skill 0.323 on the
flagship engine; dissent, blurring, and salience targets (29) average
0.187, several indistinguishable from the dummy floor. The clearest
contrasts hold n fixed: EU position (n = 923, R² 0.624) against EU
dissent (n = 923, R² 0.130) and EU salience (n = 923, R² 0.242);
economic left–right (R² 0.712) against economic blurring (n = 221,
R² 0.211) and GAL/TAN blurring (R² 0.081). The pattern is substantive,
not statistical: a manifesto is a party's negotiated public statement
of position. Internal dissent is what the document exists to conceal;
strategic blurring manifests as what is *not* written; and CHES
salience asks experts about overall party emphasis, not manifesto
emphasis. These are boundary results for the entire text-as-data
enterprise — no representation in the grid, including the fine-tuned
transformer, recovers them — and they discipline downstream use: our
released scores carry reliability flags, and dissent/blur/salience
scores are flagged accordingly [S3-FINAL].

### 4.5 How good is 0.73? The expert-reliability ceiling

Expert targets are noisy, so perfect prediction of the latent position
would not yield R² = 1 against observed CHES means. With roughly
fifteen experts per party and published inter-expert reliabilities
(Steenbergen and Marks 2007; Hooghe et al. 2010; Lindstädt, Proksch,
and Slapin 2020), the attainable ceiling against observed scores is
approximately R² ≈ .97–.98 on the core axes; our flagship 0.73 for
left–right therefore represents roughly [65–74%, recheck after
S3-TUNE] of what is attainable. The remaining gap is partly untuned
headroom (Section 5.2) and partly substantive: experts integrate
behavior, reputation, and coalition signals that manifestos do not
carry. We regard closing the first component and characterizing the
second as the right division of labor between this paper and its
successors.

## 5. From benchmark to measurement

The benchmark's purpose is not a leaderboard but a defensible
measurement pipeline. This section fixes the engine, tunes it, probes
its transfer, and exports calibrated scores.

### 5.1 Per-target engine selection

The engine is ManifestoBERTa × pooled × fixed chunking. Per target, the
default model is ridge on mean-pooled vectors; challengers (ridge on
CLS pooling; GBRT on either pooling) replace it only when a one-sided
Nadeau–Bengio corrected paired test rejects at α = .05 *and* the
challenger has lower mean RMSE — a rule that prefers the simpler,
faster, better-understood model unless the data insist otherwise.
The data rarely insist: 65 of 73 targets keep ridge × mean, seven
switch to ridge × CLS (predominantly salience and blurring targets,
where the CLS token's summary view evidently captures emphasis
structure mean pooling dilutes), and one (immigration dissent) to
GBRT × mean. Selection raises mean cross-validated R² from 0.409 to
0.417 — real but modest, confirming that representation, not model,
carries the pipeline.

### 5.2 Hyperparameter tuning

Selected winners are tuned by nested cross-validation on the same
fixed outer folds (ridge: an 81-point log-spaced penalty grid; GBRT:
learning rate × depth × subsampling with early-stopped tree counts),
with the untuned winner re-evaluated on identical assembled matrices
so the tuned-versus-untuned comparison is perfectly paired.

[PLACEHOLDER S3-TUNE: per-target tuned vs untuned RMSE/R² table, NB
paired tests, chosen hyperparameters; expected gain +0.02–0.05 R² on
priors. Job running on Argon (stage3_tune, submitted 2026-12-05).]

### 5.3 Validation: transfer across countries, time, and sources

Three validation modules probe the deployment claim — that one pooled
multilingual model can score manifestos beyond its training
distribution — with the full tuning procedure re-run inside every
held-out fit (replaying tuned parameters would leak).

**Leave-one-country-out.** Per (target, country), all of a country's
labeled manifestos are held out; the pooled model trains on the rest.
Reported per cell: RMSE, MAE, and signed mean error (country-level
bias), with a per-target transfer summary (held-out RMSE over
within-CV RMSE).
[PLACEHOLDER S3-LOCO: headline ratio, worst-transferring countries,
bias table.]

**Temporal holdout.** Train on elections through 2014, test on 2017
and later — the deployment direction for scoring new manifestos.
[PLACEHOLDER S3-TEMP: RMSE ratio vs within-CV; drift diagnostics.]

**External benchmarks.** For countries CHES never surveyed, predictions
correlate against independent global expert measures — V-Party
(Lührmann et al. 2020) and the Global Party Survey (Norris 2020),
linked through Party Facts.
[PLACEHOLDER S3-EXT: correlations overall and per region; requires
hand-built benchmark link file.]

### 5.4 Calibrated scores with conformal intervals

The final models are refit on all labeled documents per target and
applied to every manifesto with text. Uncertainty is quantified by
split-conformal prediction (Vovk, Gammerman, and Shafer 2005; Lei et
al. 2018): out-of-fold absolute residuals from the same repeated-CV
protocol yield finite-sample-corrected interval half-widths at 90%
nominal coverage, following the only published political-science
application of conformal inference to date (Randahl, Williams, and
Hegre 2026). Out-of-fold predictions are exported alongside final
scores: they are the ingredients required for bias-corrected downstream
use of predicted covariates (Fong and Tyler 2021; Egami et al. 2023)
and the honest baseline for any future LLM comparison. Coverage
extends from 924 labeled party-years to 2,255 manifesto-years within
CHES countries (2.44×, reaching back to 1945 in some countries) and
3,290 including 30 never-surveyed countries (3.6×), each score flagged
high/moderate/low reliability by benchmark skill.

[PLACEHOLDER S3-FINAL: realized conformal coverage, interval widths by
target, final export counts. The full dataset release is a companion
paper; here it is previewed as the benchmark's product.]

## 6. Discussion: guidance for applied researchers

The benchmark compresses into a recipe. (1) **Use a domain-fine-tuned
multilingual encoder if one exists for your domain.** ManifestoBERTa's
margin over its own frozen source checkpoint dwarfs every other
pipeline effect we measure; the Manifesto Project's fine-tuning is
inherited free. (2) **Pool across languages — but only in a shared
space.** One pooled multilingual model matched per-language training
here; if your representation is not aligned or natively multilingual,
pooling will quietly fail, as our negative controls show. (3) **Ridge
is enough.** On dense transformer features at social-science sample
sizes, CV-penalized ridge was not reliably beaten by anything,
including boosted trees; spend your complexity budget on the
representation. (4) **Check the floor.** Report skill against a mean
predictor; on hard targets, sophisticated pipelines routinely fail to
clear it. (5) **Respect the boundary.** Positions are recoverable from
manifestos; dissent, blurring, and salience largely are not — do not
launder a text score of the latter kind into downstream analysis.

Scope conditions temper the recipe. Our criterion is CHES, so "works"
means "recovers what experts perceive," inheriting experts' integration
of extra-textual signals and their noise; the ceiling analysis bounds
the second concern, and the external-benchmark module (Section 5.3)
partially addresses the first. Our texts are manifestos — long,
negotiated, deliberately public documents; transfer of these rankings
to speeches or social media is an open question the design can be
rerun on. The static-embedding tier compares families as used, not
single factors, and our two causal claims are confined to the pairs
constructed for them. Finally, two appendix studies complete the map:
end-to-end fine-tuning of XLM-R-large on CHES directly (does
task-specific representation learning beat the modular pipeline?), and
zero/few-shot LLM scoring under masking and obscure-party subsampling
(is LLM accuracy reading or recall? — the contamination audit the
literature lacks), both evaluated against this paper's out-of-fold
predictions on identical documents.

## 7. Conclusion

Twenty years of text-as-data methods have produced an abundance of
ways to turn party manifestos into positions and almost no evidence
about which to choose. We benchmarked the full modern pipeline — 23
representations, three training units, ten models, 73 expert-survey
targets, 28 languages — under one leakage-controlled, paired-inference
protocol. The answer has a shape: domain fine-tuning towers over every
other choice; fashionable intermediate upgrades can contribute nothing;
multilingual pooling works for exactly the reason it should; simple
penalized regression on good representations is the efficient frontier;
and some quantities that the field would love to extract from
manifestos are not in manifestos. The product is a measurement
instrument with known error — CHES-calibrated positions with conformal
intervals for thousands of party-years experts never scored — and a
protocol that the next representation, the next encoder, and the next
LLM can be held to.

---

## References

Angelopoulos, A. N., & Bates, S. (2023). Conformal prediction: A gentle
introduction. *Foundations and Trends in Machine Learning, 16*(4),
494–591.

Bakker, R., de Vries, C., Edwards, E., Hooghe, L., Jolly, S., Marks, G.,
Polk, J., Rovny, J., Steenbergen, M., & Vachudova, M. A. (2015).
Measuring party positions in Europe: The Chapel Hill expert survey
trend file, 1999–2010. *Party Politics, 21*(1), 143–152.

Benoit, K., & Laver, M. (2006). *Party Policy in Modern Democracies*.
Routledge.

Benoit, K., & Laver, M. (2007). Estimating party policy positions:
Comparing expert surveys and hand-coded content analysis. *Electoral
Studies, 26*(1), 90–107.

Benoit, K., Laver, M., & Mikhaylov, S. (2009). Treating words as data
with error: Uncertainty in text statements of policy positions.
*American Journal of Political Science, 53*(2), 495–513.

Benoit, K., Munger, K., & Spirling, A. (2019). Measuring and explaining
political sophistication through textual complexity. *American Journal
of Political Science, 63*(2), 491–508.

Bojanowski, P., Grave, E., Joulin, A., & Mikolov, T. (2017). Enriching
word vectors with subword information. *Transactions of the Association
for Computational Linguistics, 5*, 135–146.

Bouckaert, R. R., & Frank, E. (2004). Evaluating the replicability of
significance tests for comparing learning algorithms. In *PAKDD 2004*
(LNCS 3056, pp. 3–12). Springer.

Bruinsma, B., & Gemenis, K. (2019). Validating Wordscores: The promises
and pitfalls of computational text scaling. *Communication Methods and
Measures, 13*(3), 212–227.

Budge, I., Klingemann, H.-D., Volkens, A., Bara, J., & Tanenbaum, E.
(2001). *Mapping Policy Preferences: Estimates for Parties, Electors,
and Governments 1945–1998*. Oxford University Press.

Burst, T., Lehmann, P., Franzmann, S., Al-Gaddooa, D., Ivanusch, C.,
Regel, S., Riethmüller, F., Weßels, B., & Zehnter, L. (2024).
manifestoberta (Version 56topics.sentence.2024.1.1) [Computer
software]. Wissenschaftszentrum Berlin für Sozialforschung.
https://doi.org/10.25522/manifesto.manifestoberta.56topics.sentence.2024.1.1

Castles, F. G., & Mair, P. (1984). Left–right political scales: Some
'expert' judgments. *European Journal of Political Research, 12*(1),
73–88.

Conneau, A., Khandelwal, K., Goyal, N., Chaudhary, V., Wenzek, G.,
Guzmán, F., Grave, E., Ott, M., Zettlemoyer, L., & Stoyanov, V. (2020).
Unsupervised cross-lingual representation learning at scale. In
*Proceedings of ACL 2020* (pp. 8440–8451).

Cranmer, S. J., & Desmarais, B. A. (2017). What can we learn from
predictive modeling? *Political Analysis, 25*(2), 145–166.

Däubler, T., & Benoit, K. (2022). Scaling hand-coded political texts to
learn more about left-right policy content. *Party Politics, 28*(5),
834–844.

Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT:
Pre-training of deep bidirectional transformers for language
understanding. In *Proceedings of NAACL-HLT 2019* (pp. 4171–4186).

Di Cocco, J., & Monechi, B. (2022). How populist are parties? Measuring
degrees of populism in party manifestos using supervised machine
learning. *Political Analysis, 30*(3), 311–327.

Dietterich, T. G. (1998). Approximate statistical tests for comparing
supervised classification learning algorithms. *Neural Computation,
10*(7), 1895–1923.

Döring, H., & Regel, S. (2019). Party Facts: A database of political
parties worldwide. *Party Politics, 25*(2), 97–109.

Ecker, A., Jenny, M., Müller, W. C., & Praprotnik, K. (2022). How and
why party position estimates from manifestos, expert, and party elite
surveys diverge. *Party Politics, 28*(3), 528–540.

Egami, N., Hinck, M., Stewart, B. M., & Wei, H. (2023). Using imperfect
surrogates for downstream inference: Design-based supervised learning
for social science applications of large language models. In *Advances
in Neural Information Processing Systems 36*.

Fong, C., & Tyler, M. (2021). Machine learning predictions as
regression covariates. *Political Analysis, 29*(4), 467–484.

Gilardi, F., Alizadeh, M., & Kubli, M. (2023). ChatGPT outperforms
crowd workers for text-annotation tasks. *Proceedings of the National
Academy of Sciences, 120*(30), e2305016120.

Glavaš, G., Nanni, F., & Ponzetto, S. P. (2017). Unsupervised
cross-lingual scaling of political texts. In *Proceedings of EACL 2017*
(pp. 688–693).

Goet, N. D. (2019). Measuring polarization with text analysis: Evidence
from the UK House of Commons, 1811–2015. *Political Analysis, 27*(4),
518–539.

Grave, E., Bojanowski, P., Gupta, P., Joulin, A., & Mikolov, T. (2018).
Learning word vectors for 157 languages. In *Proceedings of LREC 2018*.

Grimmer, J., Roberts, M. E., & Stewart, B. M. (2021). Machine learning
for social science: An agnostic approach. *Annual Review of Political
Science, 24*, 395–419.

Grimmer, J., & Stewart, B. M. (2013). Text as data: The promise and
pitfalls of automatic content analysis methods for political texts.
*Political Analysis, 21*(3), 267–297.

Halterman, A., & Keith, K. A. (2026). Codebook LLMs: Evaluating LLMs as
measurement tools for political science concepts. *Political Analysis,
34*, 188–204.

Hjorth, F., Klemmensen, R., Hobolt, S., Hansen, M. E., &
Kurrild-Klitgaard, P. (2015). Computers, coders, and voters: Comparing
automated methods for estimating party positions. *Research &
Politics, 2*(2).

Hooghe, L., Bakker, R., Brigevich, A., de Vries, C., Edwards, E.,
Marks, G., Rovny, J., Steenbergen, M., & Vachudova, M. (2010).
Reliability and validity of the 2002 and 2006 Chapel Hill expert
surveys on party positioning. *European Journal of Political Research,
49*(5), 687–703.

Hopkins, D. J., & King, G. (2010). A method of automated nonparametric
content analysis for social science. *American Journal of Political
Science, 54*(1), 229–247.

Jankowski, M., & Huber, R. A. (2023). When correlation is not enough:
Validating populism scores from supervised machine-learning models.
*Political Analysis, 31*(4), 591–605.

Jolly, S., Bakker, R., Hooghe, L., Marks, G., Polk, J., Rovny, J.,
Steenbergen, M., & Vachudova, M. A. (2022). Chapel Hill Expert Survey
trend file, 1999–2019. *Electoral Studies, 75*, 102420.

Joulin, A., Bojanowski, P., Mikolov, T., Jégou, H., & Grave, E. (2018).
Loss in translation: Learning bilingual word mapping with a retrieval
criterion. In *Proceedings of EMNLP 2018* (pp. 2979–2984).

Khodak, M., Saunshi, N., Liang, Y., Ma, T., Stewart, B., & Arora, S.
(2018). A la carte embedding: Cheap but effective induction of semantic
feature vectors. In *Proceedings of ACL 2018* (pp. 12–22).

Knox, D., Lucas, C., & Tam Cho, W. K. (2022). Testing causal theories
with learned proxies. *Annual Review of Political Science, 25*,
419–441.

Lample, G., Conneau, A., Ranzato, M., Denoyer, L., & Jégou, H. (2018).
Word translation without parallel data. In *ICLR 2018*.

Lauderdale, B. E., & Herzog, A. (2016). Measuring political positions
from legislative speech. *Political Analysis, 24*(3), 374–394.

Laurer, M., van Atteveldt, W., Casas, A., & Welbers, K. (2024). Less
annotating, more classifying: Addressing the data scarcity issue of
supervised machine learning with deep transfer learning and BERT-NLI.
*Political Analysis, 32*(1), 84–100.

Laver, M., Benoit, K., & Garry, J. (2003). Extracting policy positions
from political texts using words as data. *American Political Science
Review, 97*(2), 311–331.

Le Mens, G., & Gallego, A. (2025). Positioning political texts with
large language models by asking and averaging. *Political Analysis*,
advance online publication. https://doi.org/10.1017/pan.2024.29

Lehmann, P., et al. (2025). The Manifesto Data Collection. Version
2025a [Data set]. WZB. [CITE EXACT 2025a AUTHOR LIST via mp_cite().]

Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L.
(2018). Distribution-free predictive inference for regression. *Journal
of the American Statistical Association, 113*(523), 1094–1111.

Licht, H. (2023). Cross-lingual classification of political texts using
multilingual sentence embeddings. *Political Analysis, 31*(3), 366–379.

Lindstädt, R., Proksch, S.-O., & Slapin, J. B. (2020). When experts
disagree: Response aggregation and its consequences in expert surveys.
*Political Science Research and Methods, 8*(3), 580–588.

Lowe, W. (2008). Understanding Wordscores. *Political Analysis, 16*(4),
356–371.

Lowe, W., Benoit, K., Mikhaylov, S., & Laver, M. (2011). Scaling policy
preferences from coded political texts. *Legislative Studies Quarterly,
36*(1), 123–155.

Lührmann, A., Düpont, N., Higashijima, M., et al. (2020). Varieties of
Party Identity and Organization (V-Party) Dataset V1. V-Dem Project.
https://doi.org/10.23696/vpartydsv1

Marks, G., Hooghe, L., Steenbergen, M. R., & Bakker, R. (2007).
Crossvalidating data on party positioning on European integration.
*Electoral Studies, 26*(1), 23–38.

Martin, L. W., & Vanberg, G. (2008). A robust transformation procedure
for interpreting political text. *Political Analysis, 16*(1), 93–100.

Mikhaylov, S., Laver, M., & Benoit, K. (2012). Coder reliability and
misclassification in the human coding of party manifestos. *Political
Analysis, 20*(1), 78–91.

Mikolov, T., Sutskever, I., Chen, K., Corrado, G. S., & Dean, J.
(2013). Distributed representations of words and phrases and their
compositionality. In *Advances in Neural Information Processing
Systems 26* (pp. 3111–3119).

Nadeau, C., & Bengio, Y. (2003). Inference for the generalization
error. *Machine Learning, 52*(3), 239–281.

Nguyen, H. H. V. (2026). A sentiment-based approach to measuring
multidimensional party positions using transformer. *Political Science
Research and Methods*, First View.
https://doi.org/10.1017/psrm.2026.10145

Norris, P. (2020). Measuring populism worldwide. *Party Politics,
26*(6), 697–717.

Ornstein, J. T., Blasingame, E. N., & Truscott, J. S. (2025). How to
train your stochastic parrot: Large language models for political
texts. *Political Science Research and Methods, 13*(2), 264–281.

Osnabrügge, M., Ash, E., & Morelli, M. (2023). Cross-domain topic
classification for political texts. *Political Analysis, 31*(1),
59–80.

Palmer, A., Smith, N. A., & Spirling, A. (2024). Using proprietary
language models in academic research requires explicit justification.
*Nature Computational Science, 4*(1), 2–3.

Pennington, J., Socher, R., & Manning, C. D. (2014). GloVe: Global
vectors for word representation. In *Proceedings of EMNLP 2014*
(pp. 1532–1543).

Peterson, A., & Spirling, A. (2018). Classification accuracy as a
substantive quantity of interest: Measuring polarization in Westminster
systems. *Political Analysis, 26*(1), 120–128.

Proksch, S.-O., & Slapin, J. B. (2009). How to avoid pitfalls in
statistical analysis of political texts: The case of Germany. *German
Politics, 18*(3), 323–344.

Proksch, S.-O., & Slapin, J. B. (2010). Position taking in European
Parliament speeches. *British Journal of Political Science, 40*(3),
587–611.

Randahl, D., Williams, J. P., & Hegre, H. (2026). Bin-conditional
conformal prediction of fatalities from armed conflict. *Political
Analysis, 34*(1), 96–108.

Rheault, L., & Cochrane, C. (2020). Word embeddings for the analysis of
ideological placement in parliamentary corpora. *Political Analysis,
28*(1), 112–133.

Rodriguez, P. L., & Spirling, A. (2022). Word embeddings: What works,
what doesn't, and how to tell the difference for applied research.
*The Journal of Politics, 84*(1), 101–115.

Rodriguez, P. L., Spirling, A., & Stewart, B. M. (2023). Embedding
regression: Models for context-specific description and inference.
*American Political Science Review, 117*(4), 1255–1274.

Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings
using Siamese BERT-networks. In *Proceedings of EMNLP-IJCNLP 2019*
(pp. 3982–3992).

Slapin, J. B., & Proksch, S.-O. (2008). A scaling model for estimating
time-series party positions from texts. *American Journal of Political
Science, 52*(3), 705–722.

Steenbergen, M. R., & Marks, G. (2007). Evaluating expert judgments.
*European Journal of Political Research, 46*(3), 347–366.

Timoneda, J. C., & Vallejo Vera, S. (2025). BERT, RoBERTa, or DeBERTa?
Comparing performance across transformer models in political science
text. *The Journal of Politics, 87*(1).

Törnberg, P. (2024). Large language models outperform expert coders and
supervised classifiers at annotating political social media messages.
*Social Science Computer Review*, advance online publication.

Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in
a Random World*. Springer.

Wang, Y. (2023). Topic classification for political texts with
pretrained language models. *Political Analysis, 31*(4), 662–668.

Widmann, T., & Wich, M. (2023). Creating and comparing dictionary, word
embedding, and transformer-based models to measure discrete emotions in
German political text. *Political Analysis, 31*(4), 626–641.

Wirsching, E. M., Rodriguez, P. L., Spirling, A., & Stewart, B. M.
(2025). Multilanguage word embeddings for social scientists:
Estimation, inference, and validation resources for 157 languages.
*Political Analysis, 33*(2), 156–163.

---

## Appendices (planned)

- **Appendix A.** Data construction in detail: CHES stack assembly
  (wave supplements, rename harmonization, scale harmonization,
  election-year derivation), Party Facts linkage (union of link
  sources, conflict arbitration, hand-review workflow), corpus
  processing.
- **Appendix B.** Full grid tables: all 73 targets on the flagship
  engine; representation × model × unit summary; skipped-candidate
  accounting.
- **Appendix C.** Robustness: match_avg label variant; CLS vs mean
  pooling; per-language results; chunking comparison.
- **Appendix D.** Stage-3 detail: tuning grids and chosen parameters
  [S3-TUNE]; LOCO per-country tables [S3-LOCO]; temporal holdout
  [S3-TEMP]; external benchmark correlations [S3-EXT]; conformal
  calibration diagnostics [S3-FINAL].
- **Appendix E (companion studies, separate analyses).** End-to-end
  fine-tuning of XLM-R-large on CHES; masked/unmasked LLM direct
  scoring with obscure-party subsample (contamination audit), evaluated
  against this paper's out-of-fold predictions.

## Draft notes (not part of the paper)

- All Stage-2 numbers verified against the merged grid 2026-12-06
  (paper/numbers_stage2.md). NB t-ranges for the flagship fine-tuning
  tests are from the 2026-07-28 analysis (CLAUDE.md part 25); recompute
  alongside the matched-pair recount before submission.
- "65–74% of ceiling" is pre-tuning; update with [S3-TUNE].
- Manifesto dataset citation must be the 2025a version (author list via
  manifestoR::mp_cite()).
- CHES 2024 wave: cite chesdata.eu release notes alongside Jolly et al.
  (2022).
- Word count (sections 1–7, excl. references/appendices): ~9,700.
