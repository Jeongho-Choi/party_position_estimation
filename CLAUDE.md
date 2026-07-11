# CLAUDE.md

## 1) Project Summary

This dissertation project estimates party positions by combining:
- CHES (Chapel Hill Expert Survey) labels
- CMP manifesto texts

Core objective:
- Compare **feature family x model** combinations under a fair, fixed Stage-1 setup.
- Select best candidates for later Stage-2 tuning/final prediction.


## 2) Current Ground Truth (What Is Active Now)

### Stage-1 modeling script
- Active script: `code/predict_models.py`
- Purpose: comparison/evaluation only (no final prediction export)

### Stage-1 default settings
- CV: `RepeatedKFold` = `5 folds x 5 repeats` (25 evaluations per eligible candidate)
- Minimum training samples: `15`
- Candidate skip rules:
  - `too_few_samples` if `n_train < 15`
  - `constant_target` if target has one unique value

### Stage-1 output files (final contract)
- `model_results_all.csv` (all candidates: evaluated + skipped)
- `model_feature_method_summary.csv` (aggregated summary)

### Coverage metric used in Stage-1
- `train_coverage = n_train / (n_train + n_test)`
- If test label file is missing, `n_test = 0`
- If denominator is 0, coverage is `NaN`


## 3) End-to-End Workflow

1. Data prep (R)
   - `code/mk_ches_stack.R` (build CHES source: 1999-2024 trend + TR/NO/CH/IS wave supplement)
   - `code/mk_root_data.R`
   - `code/mk_quasi_sentences.R`
2. Feature generation (Python; each script writes to `rm/`)
   - `code/bow_representation.py`
   - `code/train_fasttext.py`
   - `code/train_fasttext_wiki.py`
   - `code/train_glove_wiki.py`
   - `code/train_alc_fasttext_wiki.py`
   - `code/train_alc_glove_wiki.py`
   - `code/train_xlm_roberta.py`
   - `code/train_manifestoberta.py`
3. Stage-1 model comparison
   - `code/predict_models.py`
4. Stage-2 (separate)
   - Tune and export final predictions only for selected top combinations


## 4) Feature Inputs (With Reasoning)

### BoW (count / tfidf)
- Script: `code/bow_representation.py`
- Input: tokenized manifesto text
- Modes:
  - `country`: vocabulary per country-language subset
  - `language`: vocabulary per language across countries
- Why keep:
  - Strong lexical baseline
  - High interpretability
  - Useful reference against dense embeddings
- Tradeoff:
  - Sparse/high-dimensional
  - Sensitive to lexical mismatch

### FastText (pre-trained)
- Script: `code/train_fasttext.py`
- Methods: `mean`, `tfidf`
- Dim: 300
- Why keep:
  - Subword reduces OOV risk
  - Efficient dense baseline
- Tradeoff:
  - Less interpretable than BoW

### Wiki FastText
- Script: `code/train_fasttext_wiki.py`
- Methods: `mean`, `tfidf`
- Dim: 300
- Why keep:
  - Tests corpus-source effect (wiki-trained vectors)
- Tradeoff:
  - Domain mismatch can still exist

### Wiki GloVe
- Script: `code/train_glove_wiki.py`
- Methods: `mean`, `tfidf`
- Dim: 300
- Why keep:
  - Non-subword baseline to compare with FastText
- Tradeoff:
  - More OOV sensitivity than FastText

### ALC FastText / ALC GloVe
- Scripts:
  - `code/train_alc_fasttext_wiki.py`
  - `code/train_alc_glove_wiki.py`
- Methods: `mean`, `tfidf`
- Dim: 300
- Why keep:
  - Lightweight contextualization via ALC transform matrices
  - Bridge between static embeddings and transformers
- Tradeoff:
  - Extra complexity
  - Language availability constraints

### XLM-RoBERTa
- Script: `code/train_xlm_roberta.py`
- Chunking: `fixed`, `quasi`
- Active pooling: `mean`, `cls`
- Dim: 768
- Why keep:
  - Strong multilingual semantic representation
  - Better context handling than static embeddings
- Tradeoff:
  - High runtime/memory
  - Lower interpretability

### ManifestoBERTa
- Script: `code/train_manifestoberta.py`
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

### Models
- `rf`
- `ridge` (StandardScaler + RidgeCV pipeline)
- `lasso` (StandardScaler + LassoCV pipeline)
- `elasticnet` (StandardScaler + ElasticNetCV pipeline)
- `svr_rbf` (StandardScaler + SVR pipeline)
- `linear_svr` (StandardScaler + LinearSVR pipeline)
- `gbrt`
- `hist_gbrt`
- `xgboost` (requires `xgboost` package; skipped with a warning under `--models all` when missing, error only if explicitly requested)

Scale-sensitive models are wrapped in `StandardScaler` pipelines (fit within
each CV training fold). Penalized linear models select alpha via their CV
variants: a fixed `alpha=1.0` on unscaled features collapsed lasso/elasticnet
to intercept-only models in the first Stage-1 run.

### Feature path schemas used by `predict_models.py`
- Standard embeddings:
  - `{dataset}/{lang}/{method}/...`
  - `fasttext`, `wiki_fasttext`, `wiki_glove`, `alc_fasttext`, `alc_glove`
- BERT embeddings:
  - `{dataset}/{chunking_mode}/{lang}/{pooling}/...`
  - `xlm_roberta`, `manifestoberta`
- BoW:
  - `{dataset}/{group}/...`
  - `bow_country_count`, `bow_country_tfidf`, `bow_language_count`, `bow_language_tfidf`


## 7) Output Interpretation

### `model_results_all.csv`
One row per candidate; includes:
- identifiers (model/feature/dataset/method/chunking/group/lang/target)
- data size (`n_train_samples`, `n_test_samples`, `n_total_docs`)
- coverage (`train_coverage`)
- CV metrics (`rmse`, `mae`, `medianae`, `r2`; means/stds computed over
  successful folds only)
- `n_failed_folds` (folds that errored during CV; 0 for clean evaluations)
- screening flags (`eligible_for_cv`, `skip_reason`)

### `model_feature_method_summary.csv`
Grouped by `(model, feature_type, method, chunking_mode)`:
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
Rscript code/mk_ches_stack.R
Rscript code/mk_root_data.R
Rscript code/mk_quasi_sentences.R
python code/bow_representation.py
python code/train_fasttext.py
python code/predict_models.py
```

### Argon (SGE) jobs
- CPU:
  - `qsub argon_job/run_bow.job`
  - `qsub argon_job/run_fasttext.job`
  - `qsub argon_job/run_fasttext_wiki.job`
  - `qsub argon_job/run_glove_wiki.job`
  - `qsub argon_job/run_alc_fasttext_wiki.job`
  - `qsub argon_job/run_alc_glove_wiki.job`
  - `qsub argon_job/run_predict_models.job`
- GPU:
  - `qsub argon_job/run_xlm_roberta.job`
  - `qsub argon_job/run_manifestoberta.job`


## 9) Environment and Dependencies

### Languages/tools
- R: data prep/merge
- Python 3.11.9: feature engineering + modeling
- HPC: Argon (SGE)

### Python deps (key)
- `pandas`, `numpy`, `scipy`, `scikit-learn`
- `PyICU`, `stopwordsiso`, `snowballstemmer`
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
  Norwegian texts stop at 2017. The new CHES stack (`mk_ches_stack.R`) derives
  supplement electionyears from the CMP election calendar, yielding 23 labeled
  Norwegian manifestos (2009/2013/2017).

### Missing-link recovery workflow
- `mk_root_data.R` exports `source_data/cmp_unmatched_ches_parties.csv`
  (CHES parties with no CMP link, or whose link never matches a manifesto year).
- Hand-verified recoveries go into `source_data/cmp_unmatched_fix_direct.xlsx`
  (columns: `ches_party_id`, `connected_cmp_id`); applied automatically when present.
- Mirrors the ESS-side workflow in `Research_Project/Data_set`
  (`ches_umatched_fix_*.xlsx` + BUILD_LOG pattern).
- Crosswalk source of truth: `Data_set/code/party_link.R` →
  `Data_set/output/master_party_link.rds`; copy into `source_data/` to refresh.

### ALC availability
- ALC vectors available for 29 languages in this project.
- Not available for 13 languages (including unmapped/NA cases).


## 11) Directory Layout (Quick Reference)

```text
party_position_estimation/
├── code/
├── source_data/       # gitignored
├── rm/                # generated outputs, gitignored
├── argon_job/
├── requirements.txt
└── CLAUDE.md
```

### source_data/ contents (as of 2026-07)

Raw inputs:
- `MPDataset_MPDS2025a.csv` — CMP manifesto dataset
- `ches/` — raw CHES files (1999-2024 trend + wave CSVs), input to `mk_ches_stack.R`
- `manifesto_apikey.txt` — Manifesto API key (never commit)
- `master_party_link.rds` — PartyFacts crosswalk (built in `Research_Project/Data_set` by `party_link.R`; copy here to refresh)

Pipeline outputs (regenerable):
- `ches_stack.rds` + `ches_combine.csv` — CHES source, from `mk_ches_stack.R`
- `match_close.csv`, `match_avg.csv`, `root_datasets.rds` — root data, from `mk_root_data.R`
- `quasi_sentences.csv`, `quasi_sentences_summary.csv` — from `mk_quasi_sentences.R`

Link-review workflow:
- `cmp_unmatched_ches_parties.csv` — unmatched CHES parties (auto-exported by `mk_root_data.R`; read-only)
- `cmp_match_suggestions.csv` — ranked CMP-code candidates (from `suggest_cmp_matches.py`; read-only)
- `cmp_unmatched_fix_direct.csv` — THE hand-edited file: approved links, optional `year_from`/`year_to` for code changes

(2026-07-11 cleanup: legacy `old/` folders, the retired `Combined_CHES_EU.rds`,
the cloned `fastText/` source repo, and all stale local `rm/` features + local
pretrained model binaries were deleted. Only the two `rm/cached_manifesto*`
API caches were kept; features regenerate on Argon.)


## 12) Security and Hygiene

- Do not commit/expose `source_data/manifesto_apikey.txt`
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
- Standardized Stage-1 to single script: `code/predict_models.py`.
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
- Added Argon Stage-1 job script: `argon_job/run_predict_models.job`.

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
    - Unused imports (`Counter`) in `train_alc_glove_wiki.py`, `train_xlm_roberta.py`, `train_manifestoberta.py`
    - Bare `except:` clauses in BERT TF-IDF code (lines 429, 454) — should be `except Exception:`
    - Unused variable `n_docs` in `bow_representation.py` (line 174)
  - All scripts follow consistent patterns for:
    - Memory management (`gc.collect()`, `torch.cuda.empty_cache()`)
    - Data leakage prevention (TF-IDF fit on train only)
    - Error handling (empty vocabulary, download failures)
    - Output file structure and `train_test_summary.csv` generation
  - Sparse matrix compatibility: `SVR(kernel="rbf")` and `GradientBoostingRegressor` require dense input; already handled with `supports_sparse=False` flag in `predict_models.py`.

### 2026-07-06 (Claude)
- Multi-agent code review of all Python + R scripts; fixes applied based on
  approved findings. **All prior `bow_*` rows in `model_results_all.csv` and
  the lasso/elasticnet columns are invalid; Stage-1 must be re-run** (BoW
  features regenerated first).
- `predict_models.py`:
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
  - `bow_representation.py`: vocabulary + MIN_TF now computed per target on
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
- `mk_root_data.R` (partyfacts/CHES linking hardening):
  - Refreshed `source_data/master_party_link.rds` to the 2026-07-03 build from
    `Data_set/output/` (old file kept as `master_party_link_2026-01-29_backup.rds`).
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
- Re-ran `mk_root_data.R` end-to-end: outputs validated (5,231 rows, zero
  duplicate manifesto_ids, join guards pass).

### 2026-07-06 (Claude, part 2) — CHES source switched to 1999-2024 stack
- New script `code/mk_ches_stack.R` replaces `Combined_CHES_EU.rds` (1999-2019)
  as the CHES source. It stacks the 1999-2024 CHES trend file with wave-file
  rows for Turkey/Norway/Switzerland/Iceland (countries the trend drops),
  keeping ALL target variables — unlike the populism-project supplement in
  `Data_set/code/party_link.R`, which only kept `lrgen`.
- Supplement `electionyear` is derived as the most recent CMP election <= the
  wave year (a wave-year proxy would never match the exact-year join).
- Wave/trend naming drift harmonized (`anti_islam`→`anti_islam_rhetoric`,
  `people_v_elite`→`people_vs_elite`, `anti_elite_salience`→`antielite_salience`,
  `environment_salience`→`enviro_salience`). The old source kept both spellings
  as separate columns, producing duplicate Stage-1 targets.
- Outputs: `source_data/ches_stack.rds` (read by `mk_root_data.R`) and
  `source_data/ches_combine.csv` (Python target list; positional
  eu_position..eu_russia contract preserved, 73 targets; old CSV backed up as
  `ches_combine_old_backup.csv`). Raw CHES files copied to `source_data/ches/`.
- Result after re-running `mk_root_data.R`: labeled rows 889 → 956
  (855 with text, was 790). New labeled rows: Norway 23, Switzerland 20,
  Iceland 16, Turkey 11, plus 47 rows from the 2024 wave. Norway edge case
  resolved. Zero duplicate manifesto_ids; join guards pass.
- Updated unmatched-parties export: 164 no_cmp_link + 279 year_mismatch
  candidates in `source_data/cmp_unmatched_ches_parties.csv` for hand review.
- Feature regeneration + Stage-1 re-run on Argon still required (root data,
  targets, and vocabulary policy all changed).
- Added `code/suggest_cmp_matches.py`: automated first pass over the unmatched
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
