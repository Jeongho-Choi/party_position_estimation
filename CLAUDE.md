# CLAUDE.md

## 1) Project Summary

This dissertation project estimates party positions by combining:
- CHES (Chapel Hill Expert Survey) labels
- CMP manifesto texts

Core objective:
- Stage 0: data preparation (CHES stack, CHES<->CMP party id matching via the
  PartyFacts crosswalk + fix workflow, root data, quasi-sentences);
  Stage 1: build text representations; Stage 2: compare **representation x
  training-unit x model** combinations under a fair, fixed setup;
  Stage 3: tune selected best candidates and export final predictions.
  (Terminology since 2026-07-11: the comparison formerly called "Stage-1"
  is now Stage 2; older changelog entries below keep the old wording.)


## 2) Current Ground Truth (What Is Active Now)

### Stage-2 modeling script (the comparison)
- Active script: `Code/20_predict_models.py`
- Purpose: comparison/evaluation only (no final prediction export)

### Stage-2 default settings
- CV: `RepeatedKFold` = `5 folds x 5 repeats` (25 evaluations per eligible candidate)
- Minimum training samples: `15`
- Candidate skip rules:
  - `too_few_samples` if `n_train < 15`
  - `constant_target` if target has one unique value

### Stage-2 output files (final contract)
- `model_results_all.csv` (all candidates: evaluated + skipped)
- `model_feature_method_summary.csv` (aggregated summary)

### Coverage metric used in Stage 2
- `train_coverage = n_train / (n_train + n_test)`
- If test label file is missing, `n_test = 0`
- If denominator is 0, coverage is `NaN`


## 3) End-to-End Workflow

1. Stage 0 — data prep (R)
   - `Code/00_ches_stack.R` (build CHES source: 1999-2024 trend + row-level wave supplement)
   - `Code/01_root_data.R`
   - `Code/02_quasi_sentences.R`
2. Stage 1 — feature generation (Python; each script writes to `Data/Processed/rm/`)
   - `Code/10_bow.py`
   - `Code/11_fasttext_cc.py`
   - `Code/12_fasttext_wiki.py`
   - `Code/13_glove_wiki.py`
   - `Code/14_aligned_fasttext.py`
   - `Code/15_alc_fasttext_wiki.py`
   - `Code/16_alc_glove_wiki.py`
   - `Code/17_xlm_roberta.py`
   - `Code/19_manifestoberta.py`
3. Stage-2 model comparison
   - `Code/20_predict_models.py`
4. Stage 3 (separate)
   - Tune and export final predictions only for selected top combinations
   - Appendix candidate: end-to-end transformer fine-tuning


## 4) Feature Inputs (With Reasoning)

### Representation taxonomy (design review 2026-07-11; 23 representations)

```
Axis A (representation, 23):
  1. BoW (3)                  count / relfreq / tfidf
  2. Static embedding (8)     fastText-CC+Wiki / fastText-Wiki / GloVe-Wiki /
                              aligned-fastText  x  mean / tfidf
  3. Contextual embedding (12)
     3a. ALC (4)              alc_fasttext / alc_glove x mean / tfidf
     3b. Transformer (8)      XLM-R-large / ManifestoBERTa x fixed/quasi x mean/cls
Axis B (training unit):      language / country(-language cell) for all families
                              + pooled (multilingual) for aligned-fastText, XLM-R,
                              ManifestoBERTa — all three units run in the Stage-2 grid
Axis C (models):             see section 6
```

Framing: family selection follows what applied (political science) researchers
actually use; attribution strength varies by tier and is only claimed where the
data allow it. Static-tier pairs are confounded comparisons (corpus AND
architecture differ between distributions) and are reported as family
comparisons. Clean single-factor comparisons: wiki_{fasttext,glove} vs
alc_{fasttext,glove} (same base vectors; contextualization only) and
XLM-R-large vs ManifestoBERTa (same checkpoint; CMP fine-tuning only).

Paper naming vs code identifiers:
| code key | paper name | source |
|---|---|---|
| fasttext | fastText-CC+Wiki | fasttext.cc official (Grave et al. 2018; CBOW-pos) |
| wiki_fasttext | fastText-Wiki | Wirsching et al. 2025 retrain (alcembeddings.org) |
| wiki_glove | GloVe-Wiki | Wirsching et al. 2025 (alcembeddings.org) |
| aligned_fasttext | aligned-fastText | fasttext.cc RCSLS release (Joulin et al. 2018) |
| alc_* | ALC (fastText/GloVe) | Wirsching et al. 2025; method Khodak et al. 2018 |
| xlm_roberta | XLM-R-large | FacebookAI/xlm-roberta-large (frozen) |
| manifestoberta | ManifestoBERTa | manifesto-project 56policy-topics-sentence-2024-1-1 (frozen) |

End-to-end transformer fine-tuning (text -> CHES directly) is an APPENDIX
CANDIDATE only, not part of the main pipeline (decision 2026-07-11): the main
design is always representation -> task-2 model.

### BoW (count / relfreq / tfidf)
- Script: `Code/10_bow.py`
- Input: tokenized manifesto text
- Methods (a cumulative ladder):
  - `count`: raw frequencies
  - `relfreq`: + length normalization (count / doc token total) —
    isolates the length effect from the IDF effect
  - `tfidf`: + IDF weighting (sklearn default includes L2 normalization,
    which already removes length — hence relfreq x idf would be identical)
- Grouping (axis B): `country` and `language` vocabularies; country grouping
  uses CMP `countryname` (present for every manifesto; the CHES-side
  country_std is NaN on unlabeled docs)
- Why keep:
  - Strong lexical baseline
  - High interpretability
  - Useful reference against dense embeddings
- Tradeoff:
  - Sparse/high-dimensional
  - Sensitive to lexical mismatch

### FastText (pre-trained)
- Script: `Code/11_fasttext_cc.py`
- Methods: `mean`, `tfidf`
- Dim: 300
- Why keep:
  - Subword reduces OOV risk
  - Efficient dense baseline
- Tradeoff:
  - Less interpretable than BoW

### Wiki FastText
- Script: `Code/12_fasttext_wiki.py`
- Methods: `mean`, `tfidf`
- Dim: 300
- Why keep:
  - Tests corpus-source effect (wiki-trained vectors)
- Tradeoff:
  - Domain mismatch can still exist

### Wiki GloVe
- Script: `Code/13_glove_wiki.py`
- Methods: `mean`, `tfidf`
- Dim: 300
- Why keep:
  - Non-subword baseline to compare with FastText
- Tradeoff:
  - More OOV sensitivity than FastText

### Aligned fastText (RCSLS)
- Script: `Code/14_aligned_fasttext.py`
- Methods: `mean`, `tfidf`
- Dim: 300; 44 languages (32 usable here; is/mt/ga/lb/gl/hy/ka/sr not covered)
- Why keep:
  - Wiki fastText vectors mapped into ONE shared cross-lingual space
  - Per-language: control arm for pooled training (aligned vs wiki_fasttext =
    cost of the alignment transform; pooled vs per-language aligned = benefit
    of pooling)
  - The only static family where multilingual pooled training is possible
    (group_mode=pooled in the Stage-2 grid)
- Tradeoff:
  - Distributed as .vec text only (no subword info) -> OOV dropped like GloVe;
    embedding_coverage must be consulted (decision 2026-07: accept + measure)

### ALC FastText / ALC GloVe
- Scripts:
  - `Code/15_alc_fasttext_wiki.py`
  - `Code/16_alc_glove_wiki.py`
- Methods: `mean`, `tfidf`
- Dim: 300
- Why keep:
  - Lightweight contextualization via ALC transform matrices
  - Bridge between static embeddings and transformers
- Tradeoff:
  - Extra complexity
  - Language availability constraints

### XLM-RoBERTa
- Script: `Code/17_xlm_roberta.py`
- Model: `FacebookAI/xlm-roberta-large` (switched from base 2026-07-11:
  ManifestoBERTa was fine-tuned FROM this checkpoint, so freezing the same
  model isolates the pure CMP fine-tuning effect)
- Chunking: `fixed`, `quasi`
- Active pooling: `mean`, `cls` (tfidf pooling retired — type-level IDF
  weights are conceptually mismatched with token-level contextual vectors)
- Dim: 1024
- Why keep:
  - Standard multilingual encoder; shared space (group_mode=pooled possible)
- Tradeoff:
  - High runtime/memory
  - Lower interpretability

### ManifestoBERTa
- Script: `Code/19_manifestoberta.py`
- Chunking: `fixed`, `quasi`
- Active pooling: `mean`, `cls`
- Dim: 1024
- Why keep:
  - Manifesto-domain adapted transformer
  - Direct test vs general multilingual LM
- Tradeoff:
  - Highest compute/storage burden


## 5) Data and Split Policy (Important)

### Train/test definition
- Train: CHES label exists
- Test: CHES label missing

### Save policy (all feature scripts)
- Save train files when `n_train > 0`
- Save test files when `n_test > 0`
- Skip only when `n_train == 0`

### TF-IDF policy
- Fit TF-IDF on train only
- Transform test with train-fitted transformer only
- Test-only unseen terms are ignored (zero-weight under fixed train vocabulary)
- Vocabulary is train-only:
  - BoW: per-target vocabulary = terms reaching `MIN_TF` on train docs alone
  - Embedding scripts: TF-IDF columns restricted to terms present in >=1 train
    doc before IDF fitting (previously test-only terms received the maximum
    smooth-IDF weight)
- Known deviation: the embedding scripts' `MIN_TF` token pre-filter still
  counts over the full subset corpus (label-free; shared across targets for
  runtime reasons)

### Why this policy
- Prevents data leakage
- Preserves fair comparison
- Avoids losing train-only candidates from coverage analysis


## 6) Stage-1 Models and Discovery Rules

### Models (10; simple -> flexible ladder, all common in political science)
- `dummy_mean` — mean-prediction baseline; the "no information" floor
  (skill = 1 - RMSE_model / RMSE_dummy makes candidates comparable across targets)
- `ols` (StandardScaler + LinearRegression) — with p >> n this is the
  minimum-norm solution; its expected failure documents why penalization is needed
- `ridge` (StandardScaler + RidgeCV pipeline)
- `lasso` (StandardScaler + LassoCV pipeline)
- `elasticnet` (StandardScaler + ElasticNetCV pipeline)
- `linear_svr` (StandardScaler + LinearSVR pipeline)
- `svr_rbf` (StandardScaler + SVR pipeline)
- `rf`
- `gbrt`
- `xgboost` (requires `xgboost` package; skipped with a warning under `--models all` when missing, error only if explicitly requested)

Removed 2026-07-11: `hist_gbrt` (an implementation variant of gbrt, not a
method that appears as such in the literature; conflicted with the
"models political scientists actually use" selection frame). Not added after
review: kNN, PLS (rare in political science), BART (in-literature but outside
the sklearn pipeline ecosystem — acknowledge in a footnote).

Scale-sensitive models are wrapped in `StandardScaler` pipelines (fit within
each CV training fold). Penalized linear models select alpha via their CV
variants: a fixed `alpha=1.0` on unscaled features collapsed lasso/elasticnet
to intercept-only models in the first Stage-1 run.

### Training units (axis B)
- `--group-modes language,country,pooled` (default: all three).
- NB: `group_mode=country` is strictly a COUNTRY-LANGUAGE cell (BoW splits by
  language within each country; embedding/BERT country candidates subset a
  per-language file by country). A true whole-country multilingual unit
  (e.g., Belgium fr+nl pooled) only makes sense for shared-space
  representations and is covered by group_mode=pooled.
- `group_mode=pooled`: one candidate per target, all languages concatenated;
  only for SHARED_SPACE_FEATURES (aligned_fasttext, xlm_roberta,
  manifestoberta); requires >=2 languages, else it duplicates language mode.
- BoW: country/language come from its own feature files (vocabulary is
  group-dependent).
- Embedding/BERT: features are language-level files; country candidates are
  built at predict time by subsetting rows via the `countryname` map from the
  root data (document vectors are identical across groupings for frozen
  encoders, so the country/language comparison isolates effect heterogeneity).
- The min-15 screen naturally keeps country candidates only where estimable.

### Feature path schemas used by `20_predict_models.py`
- Standard embeddings:
  - `{dataset}/{lang}/{method}/...`
  - `fasttext`, `wiki_fasttext`, `wiki_glove`, `alc_fasttext`, `alc_glove`
- BERT embeddings:
  - `{dataset}/{chunking_mode}/{lang}/{pooling}/...`
  - `xlm_roberta`, `manifestoberta`
- BoW:
  - `{dataset}/{group}/...`
  - `bow_country_count`, `bow_country_relfreq`, `bow_country_tfidf`, `bow_language_count`, `bow_language_relfreq`, `bow_language_tfidf`


## 7) Output Interpretation

### `model_results_all.csv`
One row per candidate; includes:
- identifiers (model/feature/dataset/method/chunking/group_mode/group/lang/target)
- data size (`n_train_samples`, `n_test_samples`, `n_total_docs`)
- coverage (`train_coverage`)
- CV metrics (`rmse`, `mae`, `medianae`, `r2`; means/stds computed over
  successful folds only)
- `fold_rmse` (JSON list of the 25 per-fold RMSEs; fold order is identical
  across candidates via the fixed CV seed -> enables PAIRED significance
  tests between candidates)
- `n_failed_folds` (folds that errored during CV; 0 for clean evaluations)
- diagnostics: `n_features`, `y_train_std` (for scale-normalized comparison),
  `fit_seconds` (practical-cost axis), `chosen_alpha` (full-train CV-selected
  alpha for ridge/lasso/elasticnet; NaN for other models)
- screening flags (`eligible_for_cv`, `skip_reason`)

### `model_feature_method_summary.csv`
Grouped by `(model, feature_type, method, chunking_mode, group_mode)`:
- `n_candidates`
- `n_eligible_cv`
- `cv_pass_rate`
- `mean_train_coverage`
- performance means on eligible rows
- `n_skipped`


## 8) Execution (Local and Argon)

### Local setup
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Local run example
```bash
Rscript Code/00_ches_stack.R
Rscript Code/01_root_data.R
Rscript Code/02_quasi_sentences.R
python Code/10_bow.py
python Code/11_fasttext_cc.py
python Code/20_predict_models.py
```

### Argon (SGE) jobs
- BEFORE any qsub (once per SSH session, or put in Argon's ~/.bashrc):
  `export LC_ALL=en_US.UTF-8; export LANG=en_US.UTF-8`
  (macOS sends LC_CTYPE="UTF-8" over SSH — invalid on Linux, and the perl
  JSV then rejects every submission with "Setting locale failed".)
- Jobs cd to `${PPE_ROOT:-$HOME/party_position_estimation}`; override with
  `qsub -v PPE_ROOT=/path ...` if the cluster clone lives elsewhere.
- CPU:
  - `qsub Code/argon_job/10_bow.job`
  - `qsub Code/argon_job/11_fasttext_cc.job`
  - `qsub Code/argon_job/12_fasttext_wiki.job`
  - `qsub Code/argon_job/13_glove_wiki.job`
  - `qsub Code/argon_job/14_aligned_fasttext.job`
  - `qsub Code/argon_job/15_alc_fasttext_wiki.job`
  - `qsub Code/argon_job/16_alc_glove_wiki.job`
  - `qsub Code/argon_job/20_predict_models.job`
- GPU:
  - `qsub Code/argon_job/17_xlm_roberta.job`
  - `qsub Code/argon_job/19_manifestoberta.job`


## 9) Environment and Dependencies

### Languages/tools
- R: data prep/merge
- Python 3.11.9: feature engineering + modeling
- HPC: Argon (SGE)

### Python deps (key)
- `pandas`, `numpy`, `scipy`, `scikit-learn`
- `PyICU` (BoW tokenization; stopwordsiso/snowballstemmer retired with the stop/stem BoW version)
- `fasttext`, `gdown`, `pyreadr`
- `torch`, `transformers`
- `xgboost`

### HPC notes
- Argon uses SGE (`qsub`)
- Conda env: `party_pos`
- Typical resource guidance:
  - BoW/standard embedding jobs: `smp 4`
  - ALC jobs: `smp 16`
  - BERT jobs: GPU queue + `gpu=1`


## 10) Coverage and Language Notes

### Language mapping
- 42 unique language labels in data (+ NA)
- 40 mapped to ISO codes
- Unmapped: `bosnian-cyrillic`, `montenegrin`

### Resolved edge case (2026-07-06)
- Norwegian (`no`) previously had zero labeled train rows: the old CHES source
  (`Combined_CHES_EU.rds`) carried Norway only with electionyear 2021 while CMP
  Norwegian texts stop at 2017. The new CHES stack (`00_ches_stack.R`) derives
  supplement electionyears from the CMP election calendar, yielding 23 labeled
  Norwegian manifestos (2009/2013/2017).

### Missing-link recovery workflow
- `01_root_data.R` exports `Data/Processed/cmp_unmatched_ches_parties.csv`
  (CHES parties with no CMP link, or whose link never matches a manifesto year).
- Hand-verified recoveries go into `Data/Raw/cmp_unmatched_fix_direct.xlsx`
  (columns: `ches_party_id`, `connected_cmp_id`); applied automatically when present.
- Mirrors the ESS-side workflow in `Research_Project/Common_data`
  (`ches_umatched_fix_*.xlsx` + BUILD_LOG pattern).
- Crosswalk source of truth: `Common_data/code/party_link.R` →
  `Common_data/output/master_party_link.rds`; copy into `Data/` to refresh.

### ALC availability
- ALC vectors available for 29 languages in this project.
- Not available for 13 languages (including unmapped/NA cases).


## 11) Directory Layout (Quick Reference)

```text
Solo_party_position_estimation/      (Argon copy: ~/party_position_estimation, same layout)
├── Code/              # scripts numbered in run order (NN_name); paths.py defines every data folder
│   ├── argon_job/     # SGE job files (run from project root: qsub Code/argon_job/...)
│   └── llm_prompts/
├── Data/              # gitignored
│   ├── Raw/           # original inputs, never modified (see below)
│   ├── Processed/     # files the pipeline builds
│   │   └── rm/        # features, predictions, Stage-3 outputs, API caches
│   └── Archive/       # retired snapshots (e.g. Data_set_rm_2025-08, unused by code)
├── Manuscript/        # draft_v1.qmd, companion, assets/, lit/, references.bib
├── Presentation/  Submission/  Legacy/   # standard project folders
├── README.md          # project guide (folder rules + pipeline quick start)
├── requirements.txt
└── CLAUDE.md           # CLAUDE.md and AGENTS.md are mirrors; edit both
```

Paths: never hard-code `Data/...` in a script; import `RAW`, `PROCESSED`,
`RM` from `Code/paths.py` (R scripts use `here("Data", "Raw"|"Processed", ...)`).
Folder names are case-sensitive on Argon (Linux). After any rename, rsync
and delete the old folder on Argon so jobs don't run stale copies.

### Data/ contents (layout as of 2026-12-30)

`Data/Raw/` (original inputs; `external/` = benchmark downloads for `43_benchmark_links.py`):
- `MPDataset_MPDS2025a.csv` — CMP manifesto dataset
- `ches/` — raw CHES files (1999-2024 trend + wave CSVs), input to `00_ches_stack.R`
- `manifesto_apikey.txt` — Manifesto API key (never commit)
- `master_party_link.rds` — PartyFacts crosswalk (built in `Research_Project/Common_data` by `party_link.R`; copy here to refresh)

`Data/Processed/` (regenerable pipeline outputs; also `benchmark_links.csv`):
- `ches_stack.rds` + `ches_combine.csv` — CHES source, from `00_ches_stack.R`
- `match_close.csv`, `match_avg.csv`, `root_datasets.rds` — root data, from `01_root_data.R`
- `quasi_sentences.csv`, `quasi_sentences_summary.csv` — from `02_quasi_sentences.R`

Link-review workflow (`cmp_unmatched_fix_direct.csv` is in `Data/Raw/` because it is hand-edited; the other two are in `Data/Processed/`):
- `cmp_unmatched_ches_parties.csv` — unmatched CHES parties (auto-exported by `01_root_data.R`; read-only)
- `cmp_match_suggestions.csv` — ranked CMP-code candidates (from `03_suggest_cmp_matches.py`; read-only)
- `cmp_unmatched_fix_direct.csv` — THE hand-edited file: approved links, optional `year_from`/`year_to` for code changes

(2026-07-11 cleanup: legacy `old/` folders, the retired `Combined_CHES_EU.rds`,
the cloned `fastText/` source repo, and all stale local `Data/Processed/rm/` features + local
pretrained model binaries were deleted. Only the two `Data/Processed/rm/cached_manifesto*`
API caches were kept; features regenerate on Argon.)


## 12) Security and Hygiene

- Do not commit/expose `Data/Raw/manifesto_apikey.txt`
- Large data artifacts (`.csv`, `.rds`, `.bin`, `.npz`) are gitignored


## 13) Change Log

Important implementation updates for agent coordination.

### 2026-02-09 11:56:56 CET (Codex)
- Merged `PREDICTION_LOGIC.md` into this file and deleted `PREDICTION_LOGIC.md`.
- Added detailed documentation/comments in legacy RF script (`code/predict_rf.py`) during transition period.

### 2026-02-09 12:02:14 CET (Codex)
- Added staged prediction policy options in legacy `code/predict_rf.py` during intermediate design.

### 2026-02-09 12:07:15 CET (Codex)
- Fixed legacy RF tree count at `n_estimators=500` and removed RF tree-count CLI override.

### 2026-02-09 12:13:31 CET (Codex)
- Legacy RF defaults updated to `5-fold x 5-repeat`, minimum train `15`.

### 2026-02-09 12:15:38 CET (Codex)
- Updated legacy RF BoW handling to sparse.

### 2026-02-09 12:20:23 CET (Codex)
- Simplified legacy RF script to comparison-only during migration.

### 2026-02-09 12:25:09 CET (Codex)
- Added MedianAE and coverage summary outputs in legacy RF phase.

### 2026-02-09 12:30:04 CET (Codex)
- Standardized Stage-1 to single script: `code/20_predict_models.py`.
- Deleted RF-only script to avoid workflow drift.

### 2026-02-09 13:11:13 CET (Codex)
- Finalized `model_results_all.csv` to include evaluated + skipped candidates.
- Added `eligible_for_cv` and `skip_reason`.

### 2026-02-09 13:20:52 CET (Codex)
- Removed BERT `tfidf` from active Stage-1 methods (`mean`, `cls` only).

### 2026-02-09 13:23:02 CET (Codex)
- Expanded model-spec docs and added boosting baselines (`gbrt`, `hist_gbrt`).

### 2026-02-09 13:26:04 CET (Codex)
- Added `xgboost` model baseline.
- Added `xgboost` to `requirements.txt`.

### 2026-02-09 13:28:03 CET (Codex)
- Added Argon Stage-1 job script: `argon_job/20_predict_models.job`.

### 2026-02-09 13:36:01 CET (Codex)
- Improved Stage-1 runtime logging granularity for Argon monitoring.

### 2026-02-09 14:45:00 CET (Claude)
- Documented sparse-input compatibility review for model families.

### 2026-02-09 16:00:48 CET (Codex)
- Reduced Stage-1 artifacts to final two files only:
  - `model_results_all.csv`
  - `model_feature_method_summary.csv`

### 2026-02-09 16:29:53 CET (Codex)
- Fixed BERT discovery path mismatch by adding dedicated BERT discovery logic.
- Added `chunking_mode` tracking in outputs.

### 2026-02-09 16:38:02 CET (Codex)
- Updated docs to reflect active BERT pooling policy (`mean`, `cls`).
- Performed broad Python compile and code review pass.

### 2026-02-09 16:43:45 CET (Codex)
- Updated feature save policy across scripts:
  - save train when `n_train > 0`
  - save test when `n_test > 0`
- Added BoW empty-vocabulary safety handling.
- Optimized BERT scripts to skip TF-IDF cache when TF-IDF pooling is inactive.

### 2026-02-09 16:52:42 CET (Codex)
- Confirmed coverage definition and next Argon workflow (regenerate features, rerun Stage-1).

### 2026-02-09 17:05:00 CET (Codex)
- Fixed BoW job crash on empty test split:
  - avoid `TfidfTransformer.transform(X_test)` when `X_test` has 0 rows.

### 2026-02-09 17:13:20 CET (Codex)
- Clarified TF-IDF train/test policy in documentation.

### 2026-02-09 17:13:53 CET (Codex)
- Added detailed feature-family reasoning section.

### 2026-02-09 17:15:00 CET (Claude)
- Documented BoW storage migration to wide DTM format and downstream loader alignment.

### 2026-02-09 17:16:06 CET (Codex)
- Reorganized `CLAUDE.md` end-to-end to improve readability and operational clarity:
  - moved current active defaults and output contract to the top,
  - separated feature reasoning from execution rules,
  - consolidated split/coverage/TF-IDF policy into one authoritative section,
  - reduced duplicated statements and restructured logs into a cleaner historical timeline.

### 2026-02-09 18:30:00 CET (Claude)
- Completed comprehensive code review of all 9 Python scripts.
- Findings summary:
  - **No critical bugs or dangerous patterns found.**
  - Minor issues identified:
    - Unused imports (`Counter`) in `16_alc_glove_wiki.py`, `17_xlm_roberta.py`, `19_manifestoberta.py`
    - Bare `except:` clauses in BERT TF-IDF code (lines 429, 454) — should be `except Exception:`
    - Unused variable `n_docs` in `10_bow.py` (line 174)
  - All scripts follow consistent patterns for:
    - Memory management (`gc.collect()`, `torch.cuda.empty_cache()`)
    - Data leakage prevention (TF-IDF fit on train only)
    - Error handling (empty vocabulary, download failures)
    - Output file structure and `train_test_summary.csv` generation
  - Sparse matrix compatibility: `SVR(kernel="rbf")` and `GradientBoostingRegressor` require dense input; already handled with `supports_sparse=False` flag in `20_predict_models.py`.

### 2026-07-06 (Claude)
- Multi-agent code review of all Python + R scripts; fixes applied based on
  approved findings. **All prior `bow_*` rows in `model_results_all.csv` and
  the lasso/elasticnet columns are invalid; Stage-1 must be re-run** (BoW
  features regenerated first).
- `20_predict_models.py`:
  - Fixed BoW discovery: count-mode glob matched every `*_tfidf.x.csv` in the
    shared directory (parsed as `language="tfidf"`, doubling `bow_*_count`
    candidates and mixing tfidf features into count results). Discovery now
    matches the method suffix exactly and skips legacy `stop_/stem_` filenames.
  - Wrapped ridge/lasso/elasticnet/svr_rbf/linear_svr in StandardScaler
    pipelines with CV-selected alpha (RidgeCV/LassoCV/ElasticNetCV); fixed
    alpha=1.0 on unscaled features had collapsed lasso/elasticnet to
    intercept-only models (their identical metrics = mean-predictor baseline).
  - CV metrics now average successful folds only and report `n_failed_folds`
    (previously one failed fold silently NaN-ed all metrics while staying
    "eligible"). Missing xgboost now skips that model under `--models all`
    instead of aborting the run.
  - NOTE: the `supports_sparse` claim in the 2026-02-09 18:30 entry above was
    stale — no such flag exists; BoW DTMs are densified for all models.
- Purged 54,048 stale `*_stop_*_stem_*` feature files (old script version,
  Jan 25) plus `train_test_coverage.csv` from `rm/bow/` (freed ~27 GB); they
  were being discovered as garbage candidates.
- Train-only vocabulary (leakage fix):
  - `10_bow.py`: vocabulary + MIN_TF now computed per target on
    train documents only (full-corpus fit kept for efficiency; per-target
    column masks use train counts alone).
  - All 5 embedding scripts: TF-IDF columns restricted to the train vocabulary
    before IDF fitting (test-only terms previously got max smooth-IDF weight).
- BERT scripts: quasi→fixed chunking fallbacks are now counted, warned about,
  and written to `train_test_summary.csv` (`n_docs`, `n_quasi_fallback_docs`).
- ALC scripts: resume now uses a `.complete` marker per language (any-file
  globbing could freeze a language crashed mid-run); `train_test_summary.csv`
  is merged across resume runs instead of overwritten. Existing outputs lack
  markers, so the next run regenerates everything — intended, since features
  must be rebuilt after the vocabulary fix anyway.
- `01_root_data.R` (partyfacts/CHES linking hardening):
  - Refreshed `source_data/master_party_link.rds` to the 2026-07-03 build from
    `Common_data/output/` (old file kept as `master_party_link_2026-01-29_backup.rds`).
    Labeled rows unchanged (889) — the binding constraint is the CHES source
    file, not the crosswalk.
  - Restored join-cardinality guards (`relationship = "many-to-one"`) on the
    final CHES↔manifesto joins, with a duplicate-key diagnostic before them.
  - Mixed/manual branch now gets the same multi-wave resolution as the
    one-to-one branch (closest wave for match_close, averaged for match_avg);
    previously it was bound into both variants unresolved.
  - "Closest wave" now actually picks the wave nearest the election year
    (was: earliest wave; equivalent on current data).
  - NA-token cleanup in the link table handles mixed strings like "123|NA".
  - Added labeled-but-textless diagnostic (currently 889 labeled / 99 no text).
  - New missing-link workflow: exports `cmp_unmatched_ches_parties.csv`
    (163 no_cmp_link + 272 year_mismatch parties) and auto-applies
    `cmp_unmatched_fix_direct.xlsx` when present (see section 10).
- Re-ran `01_root_data.R` end-to-end: outputs validated (5,231 rows, zero
  duplicate manifesto_ids, join guards pass).

### 2026-07-06 (Claude, part 2) — CHES source switched to 1999-2024 stack
- New script `code/00_ches_stack.R` replaces `Combined_CHES_EU.rds` (1999-2019)
  as the CHES source. It stacks the 1999-2024 CHES trend file with wave-file
  rows for Turkey/Norway/Switzerland/Iceland (countries the trend drops),
  keeping ALL target variables — unlike the populism-project supplement in
  `Common_data/code/party_link.R`, which only kept `lrgen`.
- Supplement `electionyear` is derived as the most recent CMP election <= the
  wave year (a wave-year proxy would never match the exact-year join).
- Wave/trend naming drift harmonized (`anti_islam`→`anti_islam_rhetoric`,
  `people_v_elite`→`people_vs_elite`, `anti_elite_salience`→`antielite_salience`,
  `environment_salience`→`enviro_salience`). The old source kept both spellings
  as separate columns, producing duplicate Stage-1 targets.
- Outputs: `source_data/ches_stack.rds` (read by `01_root_data.R`) and
  `source_data/ches_combine.csv` (Python target list; positional
  eu_position..eu_russia contract preserved, 73 targets; old CSV backed up as
  `ches_combine_old_backup.csv`). Raw CHES files copied to `source_data/ches/`.
- Result after re-running `01_root_data.R`: labeled rows 889 → 956
  (855 with text, was 790). New labeled rows: Norway 23, Switzerland 20,
  Iceland 16, Turkey 11, plus 47 rows from the 2024 wave. Norway edge case
  resolved. Zero duplicate manifesto_ids; join guards pass.
- Updated unmatched-parties export: 164 no_cmp_link + 279 year_mismatch
  candidates in `source_data/cmp_unmatched_ches_parties.csv` for hand review.
- Feature regeneration + Stage-1 re-run on Argon still required (root data,
  targets, and vocabulary policy all changed).
- Added `code/03_suggest_cmp_matches.py`: automated first pass over the unmatched
  CHES parties. For each missing (party, election year) it proposes CMP codes
  from the same country/year ranked by name similarity (CHES abbreviation +
  crosswalk name variants), noting text availability and conflicts with
  already-linked CHES parties. Output:
  `source_data/cmp_match_suggestions.csv` (candidates for hand review, NOT
  decisions; feeds `cmp_unmatched_fix_direct.xlsx` or the section-4c
  `case_when` block).

### 2026-07-11 (Claude) — project moved + full cleanup
- Project relocated to `Research_Project/Working Paper/Solo_party_position_estimation`
  (path contains a space — quote it in shell commands / rsync). Repaired the
  moved `.venv` in place (console-script shebangs pointed at the old path).
- Deleted (recoverable from Dropbox history for ~30 days):
  - root `old/` (legacy pre-Python R scripts + invalidated Stage-1 result CSVs),
  - `source_data/old/` (`Combined_CHES_EU.rds`, pre-migration backups,
    `manifesto_local_training.csv`),
  - `rm/bow` + `rm/embedding` (~247 GB of stale features generated before the
    vocabulary/root-data fixes, incl. local pretrained fastText binaries —
    scripts re-download on demand; generation happens on Argon),
  - cloned `fastText/` source repo, R session files, `__pycache__`, `.DS_Store`.
- Kept: `rm/cached_manifesto*` (Manifesto API caches), all pipeline scripts,
  `source_data/` inputs + current root data, `Party Position Estimation Flow.docx`.
- Rewrote `README.md` for the current two-stage pipeline (old one described the
  retired R/RF-only workflow). Deduplicated `.gitignore`.

### 2026-07-11 (Claude, part 2) — Stage-1 design review locked in + implemented
Full logic review of both pipeline tasks with the author; all decisions below
are implemented in code.

Representation (axis A, now 23):
- BoW: added `relfreq` (count / doc length) between count and tfidf so the
  length effect and the IDF effect are separable (tfidf's sklearn-default L2
  norm bundles them). `binary` considered and rejected.
- Static tier framing: "the pretrained families political scientists actually
  use" — single-factor attribution is NOT claimed (CC+Wiki vs Wiki also
  differs in architecture: CBOW-pos vs skip-gram; fastText vs GloVe also
  differs in objective). Renamed in paper terms: fastText-CC+Wiki.
- NEW representation: aligned-fastText (RCSLS, 44 langs, .vec only) — per-
  language control arm for Stage-2 pooling; new script
  `14_aligned_fasttext.py` + `14_aligned_fasttext.job`.
- ALC tier confirmed as per-language (Wirsching et al. 2025 paper reviewed:
  "multilanguage" = many languages, NOT one shared space). ALC recon quality
  from that paper: fastText ~0.77, GloVe ~0.67 mean cosine.
- Transformer: XLM-R switched base -> LARGE (ManifestoBERTa's exact source
  checkpoint) so their gap = pure CMP fine-tuning effect. BERT tfidf pooling
  officially retired. End-to-end fine-tuning demoted to appendix candidate.

Models (axis C, now 10): removed hist_gbrt; added `dummy_mean` (explicit
no-information baseline; enables skill scores) and `ols` (the polisci default;
minimum-norm under p>>n, documents why penalization is needed). kNN/PLS/BART
considered and not added (selection frame: models common in political science).

Training units (axis B): country/language now apply to ALL feature families —
embedding/BERT country candidates are built at predict time by row subsetting
(new `--group-modes`, `group_mode` output column, `load_country_maps`).
Root-data fix required for this: `countryname` (CMP side, present for every
manifesto) added to manifesto_base in `01_root_data.R`; BoW country mode and
the predict-time country map now use it instead of the CHES-side `country_std`
(which is NaN on all unlabeled docs and had been silently excluding most test
documents from country groups).

Pending: 01_root_data.R re-run with countryname (in progress), then full
feature regeneration + Stage-1 on Argon.

### 2026-07-11 (Claude, part 3) — stage renumbering + pooled moved into the grid
- Terminology fixed to eliminate the stage/task collision:
  Stage 1 = text representation, Stage 2 = prediction comparison
  (formerly "Stage-1"), Stage 3 = finalization/tuning (formerly "Stage-2").
  Older changelog entries keep the old wording.
- Training units clarified as a task-2 (Stage-2) concern: language /
  country-language / pooled are three ways to compose the training data.
  `group_mode=country` is explicitly a country-language cell.
- POOLED IS NOW PART OF THE STAGE-2 GRID (was deferred): `20_predict_models.py`
  gained `group_mode=pooled` — one candidate per target with all languages'
  rows concatenated, only for SHARED_SPACE_FEATURES (aligned_fasttext,
  xlm_roberta, manifestoberta), >=2 languages required. Default
  `--group-modes language,country,pooled`.
- README Part 1 gained a per-representation source table (paper + download
  link); Part 2 gained the training-units table. CLAUDE.md live sections
  renamed accordingly.

### 2026-07-11 (Claude, part 4) — pooled extended to all dense representations
- `group_mode=pooled` now runs for every embedding-family representation, not
  only the shared-space three. Unaligned static/ALC pooled candidates are
  NEGATIVE CONTROLS (new `shared_space` column, False): their expected failure
  demonstrates that pooled gains for aligned/transformer features come from
  the shared space rather than the larger n. Key pair:
  wiki_fasttext(pooled) vs aligned_fasttext(pooled) = value of alignment.
- BoW stays excluded from pooled: a cross-language union vocabulary explodes
  the dense-CSV feature architecture (multi-GB per target). Documented as an
  engineering exclusion, not a principled one.

### 2026-07-11 (Claude, part 5) — Stage 0 added to the staging scheme
- Final staging: Stage 0 = data preparation (CHES stack, party id matching,
  root data, quasi-sentences), Stage 1 = text representation, Stage 2 = model
  prediction comparison, Stage 3 = finalization/tuning. The missing-link
  recovery workflow (cmp_unmatched_* files) belongs to Stage 0.

### 2026-07-11 (Claude, part 6) — 00_ches_stack review fixes (with author)
- WAVE_FILES now lists ALL eight waves, comprehensive-first (author decision):
  no file is excluded on format grounds. String country codes (2002/2006/2017)
  are normalized via the CHES party_id = country*100+nn convention (verified:
  100% consistent in numeric waves, 1:1 with string codes, 0 conflicts;
  2002's `part_id` renamed to `party_id`). Every wave then passes the same
  missing-country scan; non-contributors exit with a logged substantive
  reason. Output unchanged (1,553 rows).
- Three additional wave->trend name drifts found by diffing dropped columns
  and VERIFIED against shared parties (r = 1.0000 on ~200 common parties):
  2010 `position`->`eu_position`, 2010/2014
  `religious_principle`->`religious_principles`, 2010
  `immigra_salience`->`immigrate_salience`. 2010's `immasylum_salience`
  checked and left unmapped (r=0.94 vs immigrate_salience — different item).
  Supplement rows gain: eu_position 87->112/112 filled,
  religious_principles 0->112/112, immigrate_salience 66->89/112.

### 2026-07-11 (Claude, part 7) — supplement generalized to row level (+148 evals)
- Author decision: keep EVERY evaluation that appears in any wave file —
  training data is the binding constraint. The supplement rule changed from
  "countries missing from the trend" to "(party_id, survey year) rows missing
  from the trend" (anti_join), which subsumes the old rule and additionally
  recovers: the ENTIRE 2017 flash wave (132 rows, 14 countries — absent from
  the trend altogether), 14 dropped parties in 2010 (FR/IT/NL/HR), and 2 in
  1999. ches_stack: 1,553 -> 1,701 rows.
- Rename harmonization is applied only when the trend-style name is absent
  from the file: transition files (2017) carry BOTH spellings (position AND
  eu_position, immigra_salience AND immigrate_salience); renaming there would
  have created duplicate columns.
- Result after 01_root_data.R re-run: labeled rows 958 -> 1,005 (+47), of
  which 900 with text (was 857). The 2017-flash rows are temporally closest
  to the many 2017 elections, improving match_close label quality there; the
  multi-wave resolution handles the new overlaps with the 2019 wave.
- Unmatched export grew to 176 no_cmp_link + 292 year_mismatch (more parties
  now have evaluations that can fail matching) — more hand-review upside.

### 2026-07-11 (Claude, part 8) — variable audit of the supplement (with author)
- Question audited: does the pipeline drop any CHES evaluation variable it
  could keep? Method: per contributing wave, diff the columns dropped by
  `select(any_of(names(trend)))` after renaming; value-verify suspicious
  pairs on parties shared with the trend.
- REAL losses found and fixed:
  (a) 2017 transition-file trap: the file carries all-NA SHELL columns under
      trend names (`eu_position`, `immigrate_salience`) while the data sit
      under old names (`position`, `immigra_salience`). The rename guard now
      drops an empty trend-named shell and renames the old column onto it
      (its multiculturalism/eu_budgets shells are the reverse — full under
      trend names — and stay trusted). 2017 supplement rows: 19 -> 21 targets.
  (b) 1999 wave names nine EU policy items without the eu_ prefix
      (salience1/dissent1/ep/fiscal/employ/cohesion/environ/asylum/foreign);
      all nine verified r = 1.0000 on 140 shared parties and added to the
      rename map. 1999 supplement rows: 4 -> 13 targets.
- Confirmed-harmless drops (documented, no counterpart in the trend schema):
  *_sd uncertainty columns, EU accession-requirement items (eu_*_req(uire)),
  2010 immasylum_salience (r=0.94 vs immigrate_salience — different item),
  2017 galtan_new*/lrecon_clear/galtan_clear, party-family/country dummies.
- All 73 trend-harmonized targets are therefore preserved wherever any wave
  measured them; what remains NA in supplement rows is what the wave never
  asked, which is a survey fact, not a pipeline loss.

### 2026-07-11 (Claude, part 9) — electionyear derivation validated
- The nearest-prior-election rule (supplement electionyear = most recent CMP
  election <= wave year) was validated against the 1,196 trend rows that carry
  CHES's official electionyear: 97.5-100% agreement per wave (1999-2019).
  Both mismatch patterns (fieldwork in the following year: Latvia 2010;
  CMP calendar gaps: Luxembourg 2018) involve countries outside the rows the
  rule is applied to. 2017/2024 files carry their own electionyear column and
  bypass the rule entirely; 2017's values confirm post-election fieldwork
  (DE/FR/NL/UK/CZ = 2017), removing the early-fieldwork ambiguity concern.
- The CMP election calendar deliberately reads the same local MPDataset CSV
  that 01_root_data.R joins against (manifestoR considered and rejected:
  unpinned API versions could silently skew the calendar vs the join target).

### 2026-07-11 (Claude, part 10) — external static review applied to 00_ches_stack.R
All eight review items dispositioned; the review also led to discovery of a
REAL scale-mixing bug the static analysis could not see:
1. lubridate: already added to p_load by the author; calendar code now also
   uses lubridate:: namespace explicitly.
2. anti_join vs "nothing thrown away": measured — patching trend NAs from
   overlapping wave rows would recover only 5 cells total, so trend stays
   authoritative on overlaps and the header now says so. The measurement
   exposed the real issue: 1999/2010 waves carry eu_salience (and 1999
   eu_dissent) on RAW 1-5/1-4 scales that the trend rescaled to 0-10 —
   41 supplement rows were mixing scales within one column. NEW scale-
   harmonization step: per wave x target, fit trend ~ wave on overlapping
   parties; apply the affine map to supplement rows when r^2 > 0.99 and
   |slope-1| > 0.2 or |intercept| > 0.5 (verified transforms: 1999 x2.5,
   2010 x3.333). Waves without overlap (2017) are range-checked instead
   (all 2017 columns confirmed on trend scales).
3. Rename: now row-wise coalesce with a stop() on conflicting non-NA values
   (was: all-or-nothing shell detection).
4. supp_summary diagnostic bug fixed (was counting whole-country trend rows).
5. TARGET_COLS is now an explicit 73-name whitelist with unclassified-column,
   missing-target, and non-numeric-target stops (positional contract locked).
6. check_party_year_key(): completeness + uniqueness of (party_id, year)
   enforced for the trend and every wave; explicit numeric coercions on ids.
7. Country codes recovered row-wise (coalesce numeric country with
   party_id %/% 100), stop() if any row remains unrecoverable.
8. Supplement join-key diagnostics printed (party_id/cmp_id/electionyear
   missingness) with row details on warning.
Minor: header rewritten for row-level logic, unused trend_countries removed,
n_distinct(na.rm=TRUE), iconv now reports how many cells contain
unconvertible bytes before stripping. Output unchanged in shape (1,701 rows);
41 supplement cells rescaled.

### 2026-07-11 (Claude, part 11) — double-election manifestos kept as documents
- Author decision (dedup review, option b): the 54 manifestos from
  double-election years (Spain 2019 Apr, Greece 2012 May / 2015 Jan,
  Turkey 2015 Jun, ...) are no longer dropped. 01_root_data.R keeps ALL
  same-year manifestos; a new `is_latest_in_year` flag marks the one per
  (party, electionyear) eligible for the CHES label join (labels are
  year-granular and refer to the year's later election). Earlier same-year
  manifestos remain in match_close/avg as unlabeled PREDICTION targets —
  corpus 5,231 -> ~5,285 docs, train set unchanged by construction.
- attach_ches() implements the split join (latest rows join CHES with the
  many-to-one guard; earlier rows bind with NA labels).
- 02_quasi_sentences.R dedup removed to match (quasi coverage for the new
  docs; re-run required).

### 2026-07-11 (Claude, part 12) — link sources unioned + concordance guard
- 01_root_data.R review [1]: the crosswalk reconstruction was audited —
  782 CHES ids, 499 with CMP links, 0 country mismatches across all 389
  verifiable pairs. A country-concordance guard is now EMBEDDED after the
  4a explosion: every (id_ches, id_manifesto) pair from any source
  (crosswalk / cmp_id / fix file) must agree on country or the run stops.
- 01_root_data.R review [2]: the cmp_id fallback became a UNION (author
  decision). CHES's cmp_id is wave-specific and tracks party code changes
  (15 parties); the 19 crosswalk-vs-cmp_id disagreements are complementary
  era codes, not conflicts. Union recovers +24 (party, electionyear)
  evaluations (VB, PDS/Linke, IT, LV, LT, RO, ...). Era separation is
  automatic in the exact-year join; the one genuine collision imported by
  the union (CHES 528 Más País carries Vox's 33710 as a cmp_id typo) is
  arbitrated in drop_rows (33710 -> CHES 527).
- Double-election manifestos ((b), part 11) verified in output: labeled rows
  unchanged, earlier same-year manifestos present as prediction targets.

### 2026-07-11 (Claude, part 13) — arbitration semantics fixed, final Stage-0 state
- drop_rows semantics documented and corrected: the case_when maps conflicted
  manifesto codes to the INCORRECT claimant (a removal list for the
  anti_join), not to the owner — the original "Manual resolution: 31421 ->
  CHES 622" comment read like an assignment but 622/850 are the DROPPED
  sides (owners are 603/838, verified). The new Vox rule therefore drops 528.
- Final Stage-0 state after union + (b) + arbitration:
  5,285 docs (54 prediction-only from double-election years), 1,028 labeled,
  921 training documents with text, 33710 owned solely by CHES 527,
  zero duplicate manifesto_ids, all guards pass. Unmatched export:
  176 no_cmp_link + 294 year_mismatch.

### 2026-07-11 (Claude, part 14) — mixed-branch audit ([4]) + multi-wave scale ([5])
- [4] Post-union multi-code parties: 29 (11 covered by 4c). Full double-label
  scan (one CHES evaluation matching 2+ same-year manifestos) found 3 cases:
  two already arbitrated (528/2019, 33710) and ONE real longstanding mislabel:
  the crosswalk wrongly links 31421 (Parti Radical valoisien = CHES 622 PRV)
  to CHES 603 (PRG, whose own cmp_id correctly says 31230 in every wave).
  Fixed in 4c (603+31421 -> NA); the old drop_rows rule for 31421 became
  moot and was removed — it had been dropping the CORRECT owner (622) since
  the original pipeline.
- [5] Multi-wave (party, electionyear) groups: 110, dominated by 2017+2019
  (48) and 2014+2017 (25) — the flash-wave overlaps. match_close verified to
  pick the temporally closest wave: 2017-election labels come from the 2017
  flash where available (43) and from the 2019 wave otherwise (24).

### 2026-07-11 (Claude, part 15) — double-election decision REVERSED to latest-only
- Author decision (superseding part 11): same-year earlier manifestos can
  never add TRAINING data (CHES labels are year-granular, referencing the
  later election), so keeping them as unlabeled prediction targets adds no
  value. 01_root_data.R and 02_quasi_sentences.R restored to the
  latest-per-(party, electionyear) dedup; the is_latest_in_year flag and the
  attach_ches split join were removed. Corpus returns to 5,231 docs.
- force_refresh: briefly set TRUE, then CANCELLED by the author the same day
  ("지금은 리뷰가 포인트야") — back to FALSE; the cache-based corpus stays
  authoritative for now. A full API re-download remains an option right
  before the Argon feature regeneration.

### 2026-07-11 (Claude, part 16) — external static review of 01_root_data.R applied
All 12 items dispositioned; the new guards immediately caught a real,
previously silent data-integrity issue (see HSP-AS below).
- [1] One-to-one detection replaced by DEGREE COUNTING on distinct
  (id_ches, id_manifesto) edges (clean iff both endpoints have degree 1).
  The old double-collapse misrouted 2 chained edges (528-33230, 603-31230)
  into the clean branch, bypassing 4c year-range resolution — final labels
  had been correct only because 4c/drop_rows happened to fix the mixed-side
  remnants.
- [2] drop_rows rebuilt: explicit `known_conflicts` tribble (32230→drop 850,
  33710→drop 528) + STOP on any conflict outside it. The old `TRUE ~ id_ches`
  kept every claimant of an unknown conflict in the drop list, so the
  anti_join deleted the label entirely — silent loss invisible to the
  duplicate guard. First run of the new stop() found exactly such a case:
  CMP 81713 (HSP) claimed by CHES 3109 (HSP, correct: crosswalk + own cmp_id)
  AND 3113 (HSP-AS, 2009 splinter whose self-reported cmp_id is the parent's
  code; HSP-AS has no CMP code at all). Fixed in 4c (3113+81713 → NA), same
  pattern as Más País/33710. Net effect: no manifesto-label change (81713 has
  no 2011 manifesto) but 3109's 2011 evaluation is now correctly reported as
  year_mismatch instead of vanishing.
- [4] Post-drop_rows guard: stop if any (id_manifesto, electionyear) still
  has >1 CHES claimant (defends against partial resolution of 3-way conflicts).
- [3] safe_mean() (NA_real_ instead of NaN for all-NA groups; 6,992 cells
  affected) in both match_avg averaging blocks.
- [5] Duplicate-key guard warning() → stop(). [6] na_matches="never" on both
  final joins (currently 0 NA keys; insurance). [8] country-name concordance
  is now a stop() (was a printed count). [9] text_meta_all duplicate-id stop +
  many-to-one on the text join. [10] NA-safe annotations/availability checks
  (both R scripts). [12-partial] final stopifnot: row-count preservation +
  manifesto_id uniqueness in both outputs (attach_ches items were stale —
  that function no longer exists).
- [7] Fix-file validation: per-row hit logging, 0-hit warning, and a stop()
  on overlapping year ranges for the same CHES party.
- NEW export reason `link_removed_manual`: parties whose ONLY link is removed
  by the 4c/drop rules (ches_unlinked is computed before 4c, so these
  vanished from cmp_unmatched_ches_parties.csv entirely). Surfaces 5 parties:
  842 SD + 849 A (4c "can't identify which is which"), 850 EV/SI (all
  evaluations lost to the 32230 drop rule), 3113 HSP-AS. No label change —
  these were always dropped, just invisibly.
- [11] deferred as an author decision: bosnian-cyrillic (1 doc) and
  montenegrin (43 docs) stay unmapped — all 44 docs are unlabeled prediction
  targets, so training is unaffected; remapping (e.g. →sr) is a substantive
  grouping choice to make only if their prediction coverage becomes needed.
- Housekeeping: unused modeling packages removed from p_load (caret/glmnet/
  randomForest/gbm/tm/mlbench/rpart.plot/timeplyr), lubridate:: namespaced,
  stale header/comments fixed (62.89 → 0.63 share, CHES-source comment now
  row-level).
- Ops note: chained background runs collided this session (two concurrent
  01_root_data.R writers on match_close.csv) — always check `pgrep -fl
  01_root_data` before relaunching Stage-0 runs.

### 2026-07-11 (Claude, part 17) — second external review round (items 2-9)
Applied (all validated by a clean re-run; every output number unchanged —
5,231 docs / 1,028 labeled / 921 train / quasi 2,126 / export 176+5+295):
- [2] annotations = NA docs no longer silently vanish from the corpus build:
  NA is treated as unannotated (text kept, fixed chunking downstream) with a
  per-country warning. (Cache-path runs never hit this branch; matters on the
  next force_refresh.)
- [3] parse_numeric_id(): as.numeric() garbage tokens in pipe-separated ID
  strings now stop() with the offending tokens instead of silently becoming
  NA links (both separate_rows sites).
- [4] Corpus caches are now keyed to the CMP dataset version:
  rm/cached_manifesto{,_quasi}/MPDS2025a/ (CMP_VERSION constant must match
  the MPDataset CSV). Existing 62-country caches MOVED into the versioned
  dirs — nothing re-downloads. A future MPDS upgrade gets a fresh cache dir.
- [5] Election-date parse guard: any dmy() failure stops (silent NA
  electionyear would collapse a party's bad-date manifestos into one NA-year
  dedup group); join-key completeness (party/date/electionyear) enforced.
- [8-diagnostic] Unmapped language labels printed at run time (currently
  bosnian-cyrillic + montenegrin, decision still deferred — see part 16).
- [9] iconv_utf8(): strict-convert first, count would-be NA losses, warn and
  strip only the offending bytes (sub = "") instead of NA-ing entire texts.
  Currently 0 failures. (Old behavior was extra sneaky: text_bi is computed
  BEFORE iconv, so a failed text kept text_bi = 1 with text = NA.)
- (follow-up) Fix-file parsing hardened: parse_numeric_id on both id columns,
  new parse_optional_numeric on year_from/year_to (a typo like "201O" was
  silently becoming NA = "no year constraint", widening the fix to EVERY
  year — real corruption vector), plus a year_from > year_to stop. Parsers
  unit-tested: typos stop, intentional empty/NA passes through.

### 2026-07-11 (Claude, part 18) — link-approval policy for new parties
External review of cmp_match_suggestions.csv flagged pre-founding
electionyears: CHES dates each evaluation to the country's most recent
national election, so a party founded BETWEEN elections gets an electionyear
before it existed (Swiss BDP founded 2008 -> 2007 [our nearest-prior rule on
the CH supplement]; Italian MDP/SI founded 2017 -> 2013 [CHES's OWN
electionyear column — 2017 flash wave bypasses our rule]). Such evaluations
are fundamentally unmatchable; all three cases were verified to be sitting
correctly in the unmatched export (no training-data contamination — the risk
is only a bad hand-approval of a name-similar suggestion like BDP->CVP,
MDP->"3L", SI->SEL).
- 03_suggest_cmp_matches.py: added temporal-sanity columns
  candidate_manifesto_years (all years the candidate code has manifestos) and
  ches_party_waves (when CHES surveyed the party) — a missing_year before the
  party's first wave is a founding-date red flag; docstring now carries the
  review policy. Regenerated (849 rows / 350 party-years / 135 high-conf).
- Decision vocabulary formalized (fix-file comment + README): accept_direct /
  accept_lineage (predecessor-successor, substantive author call — NEOS<-LIF
  precedent) / reject (not yet founded, did not contest, name coincidence).
  Name similarity alone is never sufficient.
- NB: fix file deleted for a from-scratch review (author) — labeled rows
  1,028 -> 1,026 until NEOS (1306 -> 42430, year_from 2013) is re-approved.

### 2026-07-11 (Claude, part 19) — fix-file round 1 + two pipeline bugs found
Author reviewed cmp_match_suggestions.csv and approved 12 links; dry-run
against the baseline revealed:
- 8 of 12 were ALREADY MATCHED via the link-source union (CHES cmp_id tracks
  code changes per wave: PDS 41221->41222->41223, RPR 31625->31626,
  UDF/MoDem 31624, CCD/UDC 32521->32530, FI/PdL 32610->32061, SC/SDPS,
  LLS/LiCS). Their fix rows are harmless no-ops with the author's year
  ranges (without ranges, 3 of them would have destroyed 10 existing labels).
- EXPORT BUG (fixed): year_mismatch listed the FAILING code-edges of
  evaluations that had already matched via another code — 8 of the 12
  reviewed rows were such false positives. ches_year_mismatch now anti-joins
  matched (id_ches, electionyear) evaluations. Export shrank 295 -> 282.
- 4 effective fixes: NEOS 1306->42430 (2013-2019, +2), Reform UK 1110->51701
  (2024, +1), UPN 553->33910 (2023, +1), PSL 2606->92050 (2019 only — range
  guards the 92811-era labels, +1). Labeled rows 1,026 -> 1,031 (921 -> 924
  training docs with text).
- LOCALE BUG (fixed): Rscript under a C locale (nohup shells) writes
  non-ASCII as literal "<U+XXXX>" — today's quasi_sentences.csv had 73% of
  units corrupted this way (caches were fine; the corruption happened at CSV
  write). Both R scripts now force/verify a UTF-8 locale at startup.
  quasi_sentences.csv regenerated clean (0 corrupted units).
- Corpus refresh side effect: the author's force_refresh run re-downloaded
  all corpora; match_close/avg shrank 576 MB -> 391 MB NOT from text loss but
  because the old January-cache-era CSVs carried <U+XXXX>-inflated text.
  Current outputs verified: real native UTF-8, 3,290 docs with text,
  labeled+text 924, 0 suspicious short labeled docs.
- Current Stage-0 state: 5,231 docs / 1,031 labeled / 924 training docs with
  text / quasi 2,126 docs, 2,237,818 units, 0 encoding artifacts.
  Unmatched export: 174 no_cmp_link + 5 link_removed_manual + 282
  year_mismatch.
Rejected with reasons:
- [6] year-ranged known_conflicts + expected-claimant check: the
  post-resolution unresolved_mixed stop() already catches every dangerous
  variant (new claimants on a known code, stale drop rules, 3-way conflicts);
  the extra table adds bookkeeping without adding safety.
- [7] edge-level removal log in the unmatched export: the export is a
  hand-review WORKLIST of parties needing a link; adding removed edges of
  still-linked parties (603, 528) would pollute it with parties that need no
  review. Individual removals are documented at the 4c rules themselves.

### 2026-07-12 (Claude, part 20) — full Stage-0 review before Argon handoff
Three parallel review agents (00_ches_stack.R / root+quasi / Stage-1 contract
+ Argon jobs); all findings dispositioned and applied. Outputs re-validated
by a full Stage-0 rerun (numbers unchanged: 1,701 CHES rows, 5,231 docs,
1,031 labeled, 924 train).
- 00_ches_stack.R: (1) UTF-8 locale guard added — its iconv(from="") under a
  C locale silently STRIPS non-ASCII from party names (data-destroying);
  (2) missing party_id column now stops instead of skipping the wave;
  (3) NEW per-wave column-loss reconciliation: everything dropped by the
  trend-schema select must be on the audited KNOWN_WAVE_ONLY_COLS whitelist
  (~125 names incl. 2002/2006 short-named policy items — unverified but both
  waves contribute ZERO supplement rows; re-audit if that changes), else
  stop; (4) scale-harmonization gap closed: targets without a usable overlap
  fit (too few pairs / zero variance / r2<=0.99) now fall back to the range
  check instead of passing unchecked; (5) unmapped supplement country now
  stops (NA country_std cascades to permanently unmatchable rows); (6) NEW
  directory reconciliation: a CHES csv on disk but absent from
  WAVE_FILES/TREND_FILE aborts; (7) stale Stage-1 wording fixed.
- 01_root_data.R: crosswalk now read from the PROJECT copy
  source_data/master_party_link.rds (was a hardcoded absolute path into
  Common_data/ — verified byte-identical before switching; refresh = copy from
  Common_data/output/); xlsx-shadows-csv stop for the fix file; DELETED the
  disabled section-3 block (re-enabling it would have wiped functions
  section 4 needs, and it used the old unversioned cache path); dead
  `check` diagnostic removed; tidyselect fix (all_of on external vector);
  eu_position/eu_russia sentinel stopifnot; stale language-snapshot comment
  replaced; `year`/`party` NA-on-averaged-rows behavior documented (unused
  by Python).
- 02_quasi_sentences.R: iconv_utf8 with loss report (plain iconv NA-ed any
  quasi-sentence with one unconvertible byte — the exact bug class root was
  hardened against); date-parse + join-key stops (parity with root, prevents
  silent corpus divergence); force_refresh flag (was: delete-the-cache-dir);
  annotations-NA count warning; deterministic (manifesto_id, pos) row order.
- BERT scripts (both): quasi lookup rebuilt as a prebuilt manifesto_id->texts
  dict (the per-doc scan of the 2.2M-row DataFrame cost tens of minutes per
  GPU job); languages with ZERO labeled docs are skipped BEFORE the GPU pass
  (bosnian-cyrillic/montenegrin/NA-language: the save policy discarded their
  embeddings anyway); unused Counter imports and bare except: fixed.
- Argon jobs: all 10 now `cd "${PPE_ROOT:-$HOME/party_position_estimation}"`
  (project was renamed locally; set PPE_ROOT via qsub -v if the cluster path
  differs); 10_bow.job gained PYTHONIOENCODING=UTF-8; 20_predict_models.job
  gained a GROUP_MODES override (default language,country,pooled).
- Housekeeping: requirements.txt dropped stopwordsiso/snowballstemmer
  (retired with the stop/stem BoW version); 20_predict_models docstring
  country_std->countryname; CLAUDE.md §6 BoW keys now include relfreq.
- Contract review verdict (agent 3): positional 73-target contract, path
  schemas, NaN handling, countryname grouping, quasi fallback, and the
  retired-feature sweep are all CLEAN; language-domain note — BoW filenames
  carry full language names while embedding/BERT carry ISO codes (join via a
  name<->ISO map in any cross-family analysis).

### 2026-07-12 (Claude, part 21) — appendix design finalized (author decisions)
The appendix asks ONE question: can end-to-end approaches beat the main
modular design (frozen representation -> task-2 model)?
- Appendix A — end-to-end fine-tuning (the original appendix candidate):
  XLM-R-large + regression head, text -> CHES directly, same CV protocol as
  Stage 2; pairs with the frozen XLM-R rows (isolates task-specific
  representation learning).
- Appendix B — generative LLM direct scoring, two rungs only:
  B1 zero-shot; B2 few-shot with country-year CHES anchors (other parties'
  scores as in-context calibration — full-manifesto examples don't fit
  context). B3 (LLM fine-tuning) EXCLUDED (author decision 2026-07-12;
  Appendix A already covers the fine-tuning paradigm).
- Models: GPT + Claude (both, versioned API ids, temperature 0, prompts and
  raw outputs released) + Llama-3.1 on Argon as the open reproducible model.
- Contamination control is B's core contribution: run masked (party names /
  proper nouns stripped) vs unmasked, plus an obscure-party subsample —
  separates reading from memorization.
- Scope discipline: labeled docs only (924); a FEW core targets mixing
  axes Stage 2 shows to be well- and poorly-predicted (pick after Stage-2
  results); evaluation against the pipeline's out-of-fold predictions on
  the same documents.

### 2026-07-12 (Claude, part 22) — Stage-2 output enriched for the analysis stage
Added to model_results_all.csv BEFORE the first Stage-2 run (author request:
"is what we record sufficient?"): fold_rmse (25 per-fold values as JSON —
paired tests between candidates were impossible from mean/std alone),
y_train_std, fit_seconds, chosen_alpha (full-train refit for the penalized
linear models only; per-fold extraction would hold 25 fitted ensembles in
memory). Smoke-tested across all model families. OOF prediction export
deliberately NOT added: saving it for every candidate is tens of GB; the
selected few combos regenerate OOF in Stage 3 (appendix-B comparison uses
those).

### 2026-07-21 (Claude, part 23) — Stage-2 split execution + a computational exclusion
- The single all-model Stage-2 job could not finish inside Argon's 240h wall
  (results are written only at the end -> total loss risk); killed at 43h and
  re-architected as 57 independent (model-group x feature) SGE jobs, each
  writing its own OUT_DIR under rm/prediction/split/, merged afterwards by
  code/21_merge_split_results.py (missing-part and duplicate-cell guards).
  argon_job/submit_split.sh generates the grid; argon_job/resubmit_missing.sh
  is the idempotent recovery loop (run any time: resubmits cells that have no
  results AND no live job — cluster nodes were being drained in early-morning
  maintenance windows, killing jobs with stray SIGTERMs).
- AUTHOR DECISION (option b): lasso/elasticnet are EXCLUDED from the pooled
  training unit for the BERT features (xlm_roberta, manifestoberta). Measured
  cost: one pooled candidate (n=757, p=1024, nested-CV LassoCV) = ~3h wall on
  16 cores; ~580 pooled candidates per cell x 4 cells = ~4,000 CPU-hours
  (weeks of queue time). Precedent: BoW is likewise excluded from pooled on
  engineering grounds. Coverage argument: RidgeCV (closed-form, completed)
  represents the penalized-linear family in pooled; lasso/enet's sparsity
  contribution remains fully observed in the language/country units. Their
  BERT cells rerun with GROUP_MODES=language,country (dirs lasso_lc_*/
  enet_lc_*). Paper footnote required when reporting the pooled comparison.

### 2026-07-26 (Claude, part 24) — qsub comma bug: 40% of the Stage-2 grid was silently missing
- Post-merge audit (author asked "why only 6 models?"): `qsub -v VAR=a,b,c`
  treats commas as VARIABLE separators, so every multi-model cell ran only
  its FIRST model, and GROUP_MODES="language,country" ran only "language".
  Verified per part: fast_all = dummy_mean only, svmxgb_* = linear_svr only,
  tree_* = rf only, lasso_lc/enet_lc = language only (14,364 rows = the
  language-only count; country would add 18,356).
- Coverage after the bug: complete = dummy_mean, lasso, elasticnet (minus
  BERT country), linear_svr, rf, gbrt (only xlm/mb/alc_fasttext splits).
  Missing = ols/ridge/svr_rbf/xgboost everywhere, gbrt on 11 features,
  lasso/enet country on the BERT features.
- Fix: 20_predict_models.job now translates '+' -> ',' in MODELS and
  GROUP_MODES; resubmit_missing.sh rewritten as the single source of truth
  for the FULL cell grid — legacy single-model dirs are honored as-is
  (fast_all=dummy, svmxgb_*=linear_svr, tree_*=rf) and gap-filling cells
  added: olsridge_all (ols+ridge), svr2_* (svr_rbf+xgboost, 14), gbrt_* /
  gbrt_{lang,ctry,pool}_* (11 features + alc_glove splits), lasso_ct_*/
  enet_ct_* (BERT country). Split-execution validity was audited on author
  question: candidate identity lives in row columns (not dir names; merge
  dup-guard found 0 duplicates over 916,616 rows) and every candidate
  reconstructs RepeatedKFold/model seeds fresh (random_state=42), so results
  are invariant to which job computes them.

### 2026-07-28 (Claude, part 25) — Stage-2 analysis headlines + Stage-3 design
Analysis of the merged grid (local, rm/prediction/analysis/):
- Winner profile: ManifestoBERTa x pooled x fixed chunking, ridge/gbrt.
  Flagship numbers (n=924, 28 languages, one model): lrgen CV R2 0.729 /
  RMSE 1.17; lrecon 0.712; core axes 0.63-0.73.
- FINE-TUNING EFFECT sealed: mb vs frozen XLM-R (same checkpoint), 61,516
  matched pairs, mb wins 76.6%, median RMSE -0.18; flagship fold-level
  Nadeau-Bengio tests all significant (gbrt t 6.0-11.3 p<1e-4; ridge
  t 2.8-5.2 p<=.011). CONTEXTUALIZATION EFFECT ~nil: alc vs wiki win rate
  54-55%, median RMSE improvement 0.007-0.012 — the paper's clean-comparison
  duo (fine-tuning >> contextualization).
- Pooled verdict: shared-space (mb .270/xlm .148/aligned .141 mean skill)
  beats unaligned negative controls (.096-.119); mb pooled ~= mb per-language
  -> single multilingual model suffices.
- Hard targets: dissent/blur/salience (skill .05-.18 even at n>900) —
  manifestos state positions, not internal dissent/ambiguity. Appendix mix:
  well-predicted lrgen/lrecon/galtan/eu_position/immigrate_policy vs hard
  eu_dissent/eu_salience (both n=923).
- Ceiling: CHES has ~15 experts/party -> statistical ceiling R2 ~.97-.98;
  we are at 65-74% of it. Remaining gap = substantive (experts score
  reputation/behavior, not just text) + untuned headroom.
- Coverage: conservative claim (CHES countries only) 924 -> 2,255 = 2.44x,
  +51 years (Norway 5.5x, back to 1945); ambitious claim 3,290 = 3.6x incl.
  30 non-CHES countries (1,035 docs; 623 predictable now, 412 need features
  for zero-label languages). match_close vs match_avg: indistinguishable
  (median paired skill diff 0.000) -> close as primary, avg as robustness.

STAGE-3 DESIGN (to implement):
1. Selection rule: default engine mb+pooled+fixed; per-target model chosen
   ridge vs gbrt by CV with paired test (fallback ridge).
2. Feature addendum: BERT features for the 413 zero-label-language docs
   (env flag in BERT scripts to disable the early skip and save test-only
   files when n_train==0; small GPU job).
3. Tuning: nested-CV grid on winner combos only (ridge alpha fine grid;
   gbrt lr/depth/n_estimators/subsample). Expected +0.02-0.05 R2.
4. Validation module: (a) leave-one-country-out within CHES countries;
   (b) temporal holdout (train <=2014, test 2017+); (c) external benchmark
   correlations (V-Party, Global Party Survey) esp. for non-CHES countries.
5. Product: refit on all 924, export predictions for all docs with text +
   OOF predictions for the 924 (appendix-B baseline) + per-target conformal
   prediction intervals; package as party-year x 73 targets with skill-based
   reliability flags + codebook.

### 2026-12-06 (Claude, part 26) — Stage 3 started: selection + addendum flag + tuning
- Stage-2 completeness re-verified from the merged CSV before starting
  (1,819,624 rows, all 10 models, all three group modes; the only gap is the
  intended lasso/enet BERT-pooled exclusion, 1,168 candidates).
- NEW `code/30_select.py` (LOCAL, done): per-target model selection from
  the Stage-2 fold records. Default ridge x mean; challengers {ridge x cls,
  gbrt x mean, gbrt x cls} replace it only on a one-sided Nadeau-Bengio
  corrected paired t-test (fold variance x (1/25 + 1/4), alpha=.05) AND lower
  mean RMSE; among significant challengers lowest RMSE wins. Pooling was
  added to the design's ridge-vs-gbrt rule as an implementation decision
  (mean/cls were near-tied in Stage 2). RESULT: 65/73 targets keep
  ridge x mean, 7 switch to ridge x cls, 1 to gbrt x mean; mean R2 of chosen
  0.4173 (vs 0.4094 default-only). Output: rm/stage3/selection.csv.
- Feature addendum (design item 2) implemented in BOTH BERT scripts:
  env flag `PPE_INCLUDE_UNLABELED_LANGS=1` disables the zero-label-language
  early skip and saves TEST-ONLY feature files when n_train == 0. The
  .complete resume markers on Argon make the addendum run cheap (labeled
  languages skip; only zero-label ones embed). Both GPU job scripts gained
  the env passthrough; submit with
  `qsub -v PPE_INCLUDE_UNLABELED_LANGS=1 argon_job/19_manifestoberta.job`.
- NEW `code/31_tune.py` + `argon_job/30_select_tune.job` (ARGON, to
  run): nested-CV tuning for the selected winners only, on
  mb x pooled x fixed (match_close). Outer RepeatedKFold(5x5, rs=42); inner:
  ridge = RidgeCV fine grid logspace(-3,5,81); gbrt = GridSearchCV(5-fold)
  over lr x depth x subsample with n_estimators=1000 + early stopping
  replacing an explicit n_estimators grid. The UNTUNED baseline is
  RE-EVALUATED on the same assembled matrix (deterministic sorted-language
  assembly) because Stage-2's pooled row order depended on filesystem
  iteration order — so tuned-vs-baseline is a perfectly paired NB test here.
  Final hyperparameters = inner selector fitted on the full training data,
  written to rm/stage3/tuned_params.json. Per-target incremental CSV append
  + resume (rerun skips finished targets). Smoke-tested end-to-end on
  synthetic features (ridge + gbrt paths, resume verified).
- NEXT: sync to Argon and (a) qsub the mb addendum GPU job, (b) qsub
  30_select_tune.job; then implement 32_final.py (refit + predictions
  for all docs with text + OOF export + conformal intervals + packaging)
  and 33_validate.py (leave-one-country-out, temporal holdout, external
  benchmark correlations).

### 2026-12-06 (Claude, part 27) — Argon jobs submitted + 32_final.py
- Code synced to Argon (rsync -e "ssh -p 40"; the Stage-3 scripts, updated
  BERT scripts/jobs, and the gitignored rm/stage3/selection.csv). Jobs
  submitted with the new code: 6866965 manifestoberta_embed (addendum,
  PPE_INCLUDE_UNLABELED_LANGS=1) and 6866966 31_tune. A pre-sync
  submission (6866951) ran the old script (no addendum flag = would no-op)
  and was qdel'ed.
- NEW `code/32_final.py` (design item 5; runs on Argon AFTER tuning +
  addendum finish): per target — OOF predictions (RepeatedKFold 5x5 rs=42,
  mean/std over the 5 repeats), CV-conformal intervals (finite-sample
  corrected quantile of |OOF residuals|, default alpha=.10), refit on all
  labeled docs, predictions for EVERY doc with features; exports
  predictions_wide/long, oof_predictions (appendix-B baseline), and
  target_codebook (params, skill, reliability flag high>=.25/moderate>=.10).
- Two methodological points fixed during smoke testing:
  (a) OOF re-runs the full TUNING PROCEDURE inside each fold (RidgeCV fine
      grid / GridSearchCV via 31_tune builders) instead of replaying the
      full-train parameters — replaying both leaks (params were selected on
      data including each fold's test rows) and mis-states the procedure's
      error; the deployed model still uses the full-train params (gbrt tree
      count = the recorded early-stop count, no re-early-stopping).
  (b) The script loads ONE feature matrix per pooling from a reference
      target (vectors are identical across targets for a frozen encoder) —
      a verify_feature_consistency spot check guards the assumption against
      partially regenerated feature trees (an initial smoke fixture that
      violated it produced exactly the silent failure the guard now catches:
      predictions at dummy-level RMSE with no error raised).
- Smoke chain (tune -> final) validated on a corrected synthetic fixture:
  OOF RMSE matches the nested-CV estimate (gbrt 1.89 vs 1.98, ridge 0.51 vs
  0.51); 90% conformal intervals cover 94.6% (conservative, as expected).
- Still to implement: 33_validate.py (LOCO, temporal holdout, external
  benchmarks — V-Party / Global Party Survey files not yet in source_data).

### 2026-12-06 (Claude, part 28) — 33_validate.py (design item 4)
- NEW `code/33_validate.py` + `argon_job/33_validate.job`
  (CPU; resumable per target like 31_tune). Three modules
  (--modules loco,temporal,external), all using the per-target winner with
  the tuning procedure re-run inside every fit:
  (a) loco: per (target, country) hold out one country's labeled docs;
      reports RMSE/MAE/mean_error (signed = country-level bias) per cell,
      plus a per-target summary pooling all held-out predictions with
      loco_vs_cv_rmse_ratio as the headline transfer number.
  (b) temporal: train electionyear <= 2014, test >= 2017 (both CLI-settable).
  (c) external: consumes a HAND-PREPARED link file
      source_data/external/benchmark_links.csv (manifesto_id, target_ches,
      benchmark_name, benchmark_value[, group]) and correlates Stage-3
      predictions with each benchmark overall and per group; skipped with a
      warning while the file doesn't exist. The V-Party / GPS party matching
      (via the PartyFacts crosswalk) is deliberately left as hand work.
- Smoke-tested on the synthetic fixture (3 countries x 3 election years):
  LOCO ratio ~1.0 on synthetic (no country structure, as expected), temporal
  and external outputs verified.

### 2026-12-30 (Claude, part 29) — folder cleanup + no-numeric-change fixes
- Folders: `code/` -> `Code/`, `paper/` -> `Manuscript/` (git-tracked rename);
  all jobs and `53_llm_scoring.py` now use `Code/` (Argon is case-sensitive:
  rsync `Code/` + `argon_job/` and delete the old `code/` on Argon).
  Unreferenced 2025-08 snapshot `rm/Data_set_rm/` (5.5 GB) moved to
  `Data/Archive/Data_set_rm_2025-08/`.
- `20_predict_models.py`: `--random-state` now also seeds the CV splitter
  (was hard-coded 42; default unchanged).
- `90_paper_assets.py`: temporal table reads both the legacy ragged
  `temporal_results.csv` and the fixed 13-column schema (verified identical
  rows on the current file and on a fixed-schema rewrite of it).
- `submit_split.sh` / `20_predict_models.job` example: multi-model lists use
  `+` (comma bug, see part 24).
- Stage 3 (`tune`, `final`, `validate`, `grouped_cv`, `cmp_combo`): default
  output/input dirs follow `--dataset` via `stage3_dir()` — `rm/stage3` for
  match_close (unchanged), `rm/stage3/<dataset>` otherwise, so resume keys
  and `tuned_params.json` never mix datasets. `--meta-csv` defaults to
  `source_data/<dataset>.csv`. `selection.csv` stays shared.
- Open: pooled Stage-2 file order is unsorted (`20_predict_models.py`
  iterdir/glob) — check Argon listing order before sorting (may change
  pooled numbers).

### 2026-12-30 (Claude, part 30) — dead-code removal (no output change)
- Transformer scripts (`17_xlm_roberta*.py`, `19_manifestoberta.py`):
  removed the retired TF-IDF pooling path (`get_token_embeddings_cached`,
  `build_tfidf_from_cache`, the cache pass and branch) and two never-called
  helpers (`get_chunk_embeddings`, `get_document_embedding`); ~800 lines.
  Active path (`get_chunk_embeddings_both`, mean/cls) untouched.
  XNLI script no longer loads the unused `match_avg.csv`.
- Static scripts: removed the unused `all_langs` block (fasttext, wiki_fasttext,
  glove_wiki). Unused imports/constants removed across Code/.
- Kept on purpose: `L2_NORMALIZE` flag, `load_model(cache=...)` param (goes
  with the shared-module refactor), `legacy_markers` in 20_predict_models.py.

### 2026-12-30 (Claude, part 31) — standard project layout
- Folder layout now matches the other Working Paper projects (see README):
  `source_data/` -> `Data/Raw/` (original inputs) + `Data/Processed/` (built
  files; `external/benchmark_links.csv` -> `Data/Processed/`,
  `external/raw/*` -> `Data/Raw/external/`); `rm/` -> `Data/Processed/rm/`;
  `argon_job/` -> `Code/argon_job/`. `.gitignore` now ignores `/Data/`.
- New `Code/paths.py` (`RAW`, `PROCESSED`, `RM`; honours `PPE_ROOT`); every
  Python script imports from it. R scripts use `here("Data", ...)`.
- Verified after the move: `90_paper_assets.py` regenerates all tables
  byte-identical (figures identical apart from the embedded timestamp);
  `30_select.py` reproduces `selection.csv` exactly; all CLIs start;
  R scripts parse; every referenced input exists (except the optional
  `cmp_unmatched_fix_direct.xlsx`).
- Argon: rsync `Code/`, then `bash Code/argon_job/migrate_layout_2026-12.sh`
  (same moves; removes old `code/` + `argon_job/`; safe to re-run).

### 2026-12-30 (Claude, part 32) — shared modules (no output change)
- `Code/static_common.py`: DIM, L2_NORMALIZE, MIN_TF, DEBUG_TFIDF + tokenize,
  l2_normalize, filter_tokens_by_min_tf, build_tfidf_embeddings,
  build_alc_tfidf_embeddings, save_embedding_csv — previously copied in the
  6 static/ALC scripts (AST-identical copies; constants identical).
- `Code/transformer_common.py`: CHUNK_SIZE, STRIDE, L2_NORMALIZE + l2_normalize,
  chunk_text_fixed, get_quasi_sentences_for_doc, mean/cls pooling,
  save_embedding_csv — previously copied in the 3 transformer scripts.
  Model-specific code (loading, BATCH_SIZE, get_chunk_embeddings_both, main)
  stays per script.
- `stage3_dir()` moved to `Code/paths.py` (was copied in 5 Stage-3 scripts).
- Checks: every moved function was AST-identical before moving; every
  function left in a script is AST-identical to before; old vs new static
  helpers give byte/array-identical outputs on test inputs (72 checks);
  paper tables and selection.csv reproduce exactly.
- Not done (needs end-to-end runs on Argon to verify): merging the per-script
  main() loops, nb_paired_test (3 differing variants), the job env block.

### 2026-12-30 (Claude, part 33) — baselines + two new GPU experiments
- `Code/41_baselines.py` (committed 36a3059): mean / CMP parfam /
  parfam x country / RILE / CMP shares / MB / MB+CMP / MB-OOF+parfam on the
  grouped folds. lrgen grouped R2: parfam 0.706, MB 0.664, MB+parfam 0.773;
  median over 73 targets: parfam 0.267, MB 0.390, MB+parfam 0.459.
  Within-party change r ~ 0.15-0.27 for every method.
- `Code/50_manifestoberta_topics.py` + `argon_job/50_51_manifestoberta_topics.job`:
  ManifestoBERTa classifier head on every sentence (ICU; quasi variant) ->
  56 CMP topic shares per manifesto (soft and hard), all 3,290 docs.
- `Code/51_topic_shares.py`: grouped-CV ridge on topic shares (+ parfam),
  paired against baselines_results; human-vs-model coding check. Pipeline
  tested locally with a stand-in feature file (human CMP shares reproduce
  the cmp_shares baseline, lrgen 0.608 vs 0.610).
- `Code/52_finetune_manifestoberta.py` + `argon_job/52_finetune_manifestoberta.job`: end-to-end
  multi-task fine-tuning (73 targets, masked MSE, chunk mean -> doc mean),
  party-grouped folds (identical to grouped_cv for n = 924 targets), inner
  party-held-out validation for early stopping. Not executable locally (no
  torch): run the smoke test in the job header first.

### 2026-12-30 (Claude, part 34) — local follow-ups to the review
- `Code/44_external_grouped.py` -> validation/external_correlations_grouped.csv:
  party-held-out external correlations + party-cluster bootstrap CIs
  (old construction reproduced exactly; CHES-country r drops 0.00-0.03).
- `Code/45_conformal_grouped.py` -> validation/conformal_grouped*.csv:
  exported intervals cover 0.86-0.87 of new-party docs on flagship axes;
  grouped recalibration (half-width ~+10-13%) restores 0.90; Mondrian by
  east/west fixes east under-coverage.
- validation/pooled_vs_language_units.csv: per-unit skill uses per-unit
  dummy baselines; flagship RMSE pooled ~ per-language.
- validation/grouped_contrasts_bh.csv: BH across targets (MB vs XLM-R 48->44,
  MB vs XNLI 43->36, XNLI vs XLM-R 15->0).
- Summary: Manuscript/LOCAL_ANALYSES_2026-12-30.md.
- (part 34, cont.) `Code/46_reliability_ceiling.py` + CHES expert-level
  files (2014/2019/2024) in Data/Raw/ches/expert_level/ (downloaded
  2026-12-30 from chesdata.eu GitHub releases) -> validation/reliability_ceiling.csv.
  Flagship R2 ceiling 0.96-0.98, RMSE floor 0.31-0.51; one expert's typical
  deviation 0.93-1.50 (lrgen 1.16 vs MB+parfam RMSE 1.05).
- (part 34, cont.) `Code/42_temporal_docs.py` + `argon_job/42_temporal_docs.job`:
  temporal holdout rerun keeping per-doc predictions; seen vs unseen party
  split and a time-and-party-held-out variant (5 test-party groups). Tested
  locally end to end on stand-in features in an isolated PPE_ROOT (75% of
  lrgen test docs from seen parties, as the review found); real run on Argon.
- (part 34, code review) baselines: + `cmp_shares+parfam` (one ridge); stacking
  caveat documented (nested check with CMP level-0: no optimistic bias).
  Fixes with no number changed: temporal summary uses all test docs for the
  original-design metrics; external_grouped classes labeled docs without
  grouped OOF as `labeled_no_oof`; reliability_ceiling skips unmappable
  columns and aligns int/float party ids.

### 2026-12-30 (Claude, part 35) — full pipeline review + local fixes
Review of Stages 0-3: Manuscript/PIPELINE_REVIEW_2026-12-30.md. Integrity
checks pass (labels exact vs raw CHES; X/y/id alignment; no duplicate or
failed cells; shared folds within cells). Fixes:
- 90_paper_assets.py: tbl_grid now averages within target first, over the
  58 targets common to every cell (was a cell-weighted mean over different
  target sets; MB language 0.192 -> 0.166, country 0.208 -> 0.163). Paired
  figure drops country cells that copy a single-country language's cell
  (n 125,372 -> 81,524; MB vs XLM-R win 78.2%, ALC-fastText 55.3%).
  tbl_audit adds the leakage row (standard - grouped on the same reshuffled
  data): mean +0.071, +0.137 to +0.155 on core axes; the old "max +0.042"
  used 0 as the no-leak reference, but grouped skill under reshuffling is
  -0.078. Codebook skill uses oof_rmse_single when present.
- 32_final.py: gbrt OOF fits the deployed configuration (fixed
  early-stopped tree count; was a per-fold early-stopping grid search);
  conformal q and skill use single-fit (per-repeat) OOF residuals, new column
  oof_rmse_single; oof std ddof=1 as grouped_cv. Takes effect on rerun.
- 34_grouped_cv.py: grouped OOF also saves per-repeat predictions
  (oof_pred_r1..r5); refuses to append to an old-format file. Rerun on Argon.
- 20_predict_models.py: sorted file discovery (pooled row order, hence folds,
  no longer depends on the filesystem); a failing CV fit records an error row
  for that variant only instead of dropping the language's remaining cells.
- 01_root_data.R / 02_quasi_sentences.R: corpus pinned with
  mp_use_corpus_version("2025-1") (newest originals in the cache are 2025-1).
- 03_suggest_cmp_matches.py: reads Data/Raw/master_party_link.rds (was a
  hard-coded path outside the project); handles empty years / no candidates.
- 44_external_grouped.py: unlabeled docs mapped to CHES ids via the
  Party Facts crosswalk; 19 rows reclassed seen_party, r_held_out max |diff|
  0.003.
- static_common.vocab_ok: GloVe/aligned text-vector loaders refuse files with
  < 10,000 vectors (truncated download).
Not changed (documented): ridge alpha grid (changing it would mix grids
across Stage-2 cells), BoW vocabulary/IDF on all labeled docs, selection
multiplicity.

### 2026-12-30 (Claude, part 36) — scripts renumbered in run order
Every pipeline script now carries a two-digit run-order prefix; the first
digit is the stage (0 data, 1 features, 2 grid, 3 engine, 4 validation
analyses, 5 extensions, 9 paper). Shared modules keep plain names. Argon jobs
carry the number of the script they run. Names in this file (including the
older changelog entries) were updated to the new names; old -> new:
- mk_ches_stack.R 00_ches_stack.R; mk_root_data.R 01_root_data.R;
  mk_quasi_sentences.R 02_quasi_sentences.R; suggest_cmp_matches.py 03_.
- bow_representation 10_bow; train_fasttext 11_fasttext_cc; train_fasttext_wiki
  12_; train_glove_wiki 13_; train_aligned_fasttext 14_; train_alc_fasttext_wiki
  15_; train_alc_glove_wiki 16_; train_xlm_roberta 17_; train_xlm_roberta_xnli
  18_; train_manifestoberta 19_.
- predict_models 20_; merge_split_results 21_.
- stage3_select 30_select; stage3_tune 31_tune; stage3_final 32_final;
  stage3_validate 33_validate; stage3_grouped_cv 34_grouped_cv.
- stage3_cmp_combo 40_; stage3_baselines 41_; stage3_temporal_docs 42_;
  build_benchmark_links 43_benchmark_links; stage3_external_grouped 44_;
  stage3_conformal_grouped 45_; stage3_reliability_ceiling 46_.
- train_manifestoberta_topics 50_; stage3_topic_shares 51_;
  finetune_manifestoberta 52_; llm_scoring 53_; make_paper_assets
  90_paper_assets.
- Jobs: run_<name>.job -> <NN>_<name>.job (run_stage3_tune.job ->
  30_select_tune.job; run_manifestoberta_topics.job ->
  50_51_manifestoberta_topics.job; run_finetune.job ->
  52_finetune_manifestoberta.job).
Numbered modules cannot be imported with `import`; scripts that reuse
another script's functions load it with importlib.import_module("34_grouped_cv")
etc. Removed: argon_job/submit_split.sh and resubmit_missing.sh (Stage-2
sweep complete; superseded), empty Code/Archive/. Checks: every script
compiles and passes --help; 30/41/43/44/45/46/90 and 03 rerun locally with
byte-identical outputs (18 files). On Argon, rsync Code/ with --delete so
the old-named copies are removed.
Local .venv now has torch 2.16 + transformers 5.27 (MPS available).
