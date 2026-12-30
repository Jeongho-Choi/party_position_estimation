# Project guide

| Folder | What goes here |
| --- | --- |
| `Manuscript/` | The manuscript and appendix being edited (`draft_v1.qmd`, companion, `assets/`, `lit/`). Earlier versions go to `Manuscript/Archive/`. |
| `Data/` | `Raw/` holds original data, unchanged. `Processed/` holds derived files; `Processed/rm/` holds generated features, predictions and Stage-3 outputs. |
| `Code/` | Scripts in use (run order below). `Code/argon_job/` holds the Argon jobs; `Code/paths.py` defines every data folder. |
| `Presentation/` | Slides, posters and talks. |
| `Submission/` | One folder per journal, such as `Submission/CPS/`. |
| `Legacy/` | Older files that have not been sorted yet. |

Any file name works. When you save a new version, move the previous one to `Archive/`.

## Submitting

Before submitting, create `Submission/<journal>/` with the exact files sent: manuscript, appendix and cover letter.
Put the matching analysis in `Submission/<journal>/Replication/` (`Code/`, `Data/`, `README.md`).
Do not change these files afterwards. Add the decision letter when it arrives, and keep the folder after a rejection.
For a revision at the same journal, use a subfolder such as `Submission/CPS/R1/`.

---

# Estimating Party Positions from Manifesto Text

**Author:** Jeongho Choi **Design:** Supervised text scaling — learn the mapping from party manifestos (CMP) to expert-survey positions (CHES), then predict positions for unlabeled parties.

## Overview

Four stages:

-   **Stage 0 — Data preparation:** build the CHES source (1999–2024 stack), link CHES parties to CMP manifestos via the PartyFacts crosswalk (+ hand-verified fix workflow below), attach texts → root data (`match_close/avg.csv`), quasi-sentences.
-   **Stage 1 — Text representation:** turn every manifesto into document vectors (23 representations, Part 1).
-   **Stage 2 — Model prediction (current):** compare every *representation × training unit × model* combination under a fixed, fair setup (same CV, same screening rules) and select the best candidates (Part 2).
-   **Stage 3 — Finalization (later):** tune only the selected combinations and export final predictions. (Appendix candidate: end-to-end transformer fine-tuning as a challenger to the representation → model separation.)

Train/test split is defined by label availability: a manifesto with a CHES score is training data; one without is test data (prediction target).

## Stage 0 — Data preparation

### Scripts (run in order)

| Script | What it does | Key outputs |
|----|----|----|
| `Code/00_ches_stack.R` | Builds the CHES source: 1999–2024 trend file + row-level wave supplement (every (party, wave) evaluation missing from the trend — TR/NO/CH/IS, dropped parties, the 2017 flash wave; election years derived from the CMP election calendar where absent). Harmonizes wave/trend variable-name drift. | `ches_stack.rds`, `ches_combine.csv` |
| `Code/01_root_data.R` | Party ID matching: links CHES parties to CMP manifestos via the PartyFacts crosswalk (`master_party_link.rds`), applies hand-verified fixes, resolves multi-wave and party-code-change cases, downloads/attaches manifesto texts (API-cached). Exports the unmatched-parties list. | `match_close.csv`, `match_avg.csv`, `root_datasets.rds`, `cmp_unmatched_ches_parties.csv` |
| `Code/02_quasi_sentences.R` | Extracts CMP quasi-sentences (human-coded meaning units) for the transformer `quasi` chunking mode. | `quasi_sentences.csv`, `quasi_sentences_summary.csv` |

### Data inventory (as of 2026-07-11; regenerated with each Stage-0 run)

```         
CHES (labels)  1,701 party-wave rows | 1999–2024 | 32 countries | 536 parties
               → 1,591 party-year evaluations | 73 target variables
               (trend file + row-level wave supplement: every evaluation that
                appears in any wave is kept, incl. the 2017 flash wave)

CMP (texts)    5,231 manifestos (latest per party-year; earlier same-year
               versions from double-election years are dropped) | 1920–2025
               67 countries | 42 language labels | 3,290 with text

Linking funnel
  CHES 1,591 party-year evaluations
    └─ (crosswalk ∪ CHES cmp_id) + fixes → 1,031 matched to a manifesto
         └─ text available → 924 = TRAINING documents
  unlabeled manifestos with text → 2,366 = PREDICTION targets

Quasi-sentences  2,237,818 units across 2,126 manifestos (41% of docs;
                 quasi-mode transformers fall back to fixed chunking on the
                 rest — counted in train_test_summary.csv)

Two dataset variants: match_close (CHES wave nearest the election) and
match_avg (waves averaged) — every downstream stage runs on both.
```

### Missing-link recovery workflow

`01_root_data.R` exports CHES parties that could not be attached to a manifesto — currently 461 (174 `no_cmp_link`: crosswalk has no CMP id; 5 `link_removed_manual`: every link the party had was hand-removed as erroneous or unidentifiable; 282 `year_mismatch`: no code of the party has a manifesto for the evaluated election year, \~50 of them 2024-only CMP release lag):

1.  Read `Data/Processed/cmp_unmatched_ches_parties.csv` (who is missing and why).
2.  Consult `Data/Processed/cmp_match_suggestions.csv` — ranked CMP-code candidates from `Code/03_suggest_cmp_matches.py` (849 suggestions, 135 high-confidence name matches). **Name similarity alone is never sufficient**: CHES dates each evaluation to the most recent national election, so a party founded between elections carries a pre-founding electionyear that can never match its own manifesto — a high-score candidate there is a different party or a name coincidence. Use the temporal-sanity columns (`candidate_manifesto_years`, `ches_party_waves`) and decide per row: `accept_direct` (same party, same code) / `accept_lineage` (predecessor–successor code — substantive call, e.g. NEOS ← LIF) / `reject`.
3.  Approve a link by adding a row to `Data/Raw/cmp_unmatched_fix_direct.csv` (`ches_party_id`, `connected_cmp_id`, optional `year_from`/`year_to` for party code changes, e.g. NEOS: LIF-era code → 42430 from 2013).
4.  Re-run `01_root_data.R` — fixes are applied automatically and the unmatched list is re-exported.

## Stage 1 — Text representation (23 representations, 4 tiers)

The tiers form a ladder: lexical → semantic space → contextualized meaning. Family selection follows what political scientists actually use; single-factor attribution is claimed only where the design allows it (see CLAUDE.md §4).

| Tier | Representations | Variants | Dim |
|----|----|----|----|
| **1. BoW** | word-count vectors | `count` → `relfreq` (+length norm) → `tfidf` (+IDF) | vocab |
| **2. Static embedding** (word = one pretrained vector) | fastText-CC+Wiki · fastText-Wiki · GloVe-Wiki · aligned-fastText | × `mean` / `tfidf` aggregation | 300 |
| **3a. Contextual: ALC** (word vector adjusted by document context, linear) | ALC-fastText · ALC-GloVe | × `mean` / `tfidf` | 300 |
| **3b. Contextual: Transformer** (frozen encoders) | XLM-R-large · ManifestoBERTa | × `fixed`/`quasi` chunking × `mean`/`cls` pooling | 1024 |

Key built-in comparisons:

-   BoW ladder separates the **length effect** (count→relfreq) from the **IDF effect** (relfreq→tfidf); embedding `mean`/`tfidf` repeats the IDF question in semantic space (`mean` ≡ relfreq-weighting).
-   `wiki_fasttext ↔ alc_fasttext` and `wiki_glove ↔ alc_glove` share identical base vectors → **pure contextualization effect**.
-   XLM-R-large is the exact checkpoint ManifestoBERTa was fine-tuned from → their gap is the **pure CMP domain-fine-tuning effect**.
-   aligned-fastText (RCSLS shared space) is the per-language control arm for **pooled multilingual training** (`group_mode=pooled`); the unaligned families also run pooled, but as negative controls (`shared_space=False`).

### Sources per representation

| Representation | Paper | Download |
|----|----|----|
| BoW | — (PyICU tokenization; built from our corpus) | — |
| fastText-CC+Wiki | Grave et al. (2018, LREC) | [fasttext.cc/crawl-vectors](https://fasttext.cc/docs/en/crawl-vectors.html) |
| fastText-Wiki | Wirsching, Rodriguez, Spirling & Stewart (2025, *Political Analysis*) | [alcembeddings.org](https://alcembeddings.org/) |
| GloVe-Wiki | algorithm: Pennington et al. (2014, EMNLP); resource: Wirsching et al. (2025) | [alcembeddings.org](https://alcembeddings.org/) |
| aligned-fastText | Joulin et al. (2018, EMNLP; RCSLS) | [fasttext.cc/aligned-vectors](https://fasttext.cc/docs/en/aligned-vectors.html) |
| ALC-fastText / ALC-GloVe | method: Khodak et al. (2018, ACL); inference framework: Rodriguez, Spirling & Stewart (2023, *APSR*); resource: Wirsching et al. (2025) | [alcembeddings.org](https://alcembeddings.org/) |
| XLM-R-large | Conneau et al. (2020, ACL) | [huggingface.co/FacebookAI/xlm-roberta-large](https://huggingface.co/FacebookAI/xlm-roberta-large) |
| ManifestoBERTa | Manifesto Project model card | [huggingface.co/manifesto-project](https://huggingface.co/manifesto-project/manifestoberta-xlm-roberta-56policy-topics-sentence-2024-1-1) |

## Stage 2 — Model prediction

### Training units (which documents share one model)

Prediction models are trained within a unit; three units are distinguished because word meaning and word→position effects can both vary across countries even within one language:

| Unit | Meaning | Code |
|----|----|----|
| `language` | one model per language, countries pooled (e.g., all German-language manifestos) | `group_mode=language` |
| `country-language` | one model per country×language cell (e.g., Belgium-French vs Belgium-Dutch) | `group_mode=country` (min-15 screen keeps cells only where estimable) |
| `pooled` (multilingual) | one model per target, all languages concatenated | `group_mode=pooled` — runs for every dense representation. Shared-space families (aligned-fastText, XLM-R, ManifestoBERTa) are the genuine candidates (the route to predicting languages with zero labels); unaligned static/ALC families run as **negative controls** (`shared_space=False`), whose expected failure shows pooled gains come from the shared space, not just larger n. BoW excluded (union-vocabulary explosion). |

All three units run in the Stage-2 comparison. Notes: for monolingual countries, `country-language` = whole country; a true whole-country unit for multilingual countries (Belgium fr+nl together) is only meaningful in shared space and is covered by `pooled`. For embedding/BERT features the document vectors are identical across units (frozen encoders), so unit comparisons isolate training-set composition; for BoW the vocabulary itself is unit-specific.

### Models (10, one selection frame — models political scientists actually use — ordered simple → flexible)

| Group | Models | Role |
|----|----|----|
| Baselines | `dummy_mean`, `ols` | no-information floor (enables skill scores); the polisci default regression (minimum-norm under p≫n — documents why penalization is needed) |
| Penalized linear | `ridge`, `lasso`, `elasticnet` | linear signal under p≫n; scaled, CV-selected alpha |
| SVR | `linear_svr`, `svr_rbf` | margin-based, linear vs kernel |
| Tree ensembles | `rf`, `gbrt`, `xgboost` | nonlinear + interactions; bagging vs boosting |

All scale-sensitive models run inside `StandardScaler` pipelines (fit per CV fold). Evaluation: `RepeatedKFold` 5×5, minimum 15 training samples, metrics averaged over successful folds (`n_failed_folds` reported).

## Pipeline

Scripts are numbered in run order; the first digit is the stage. Shared
modules (`paths.py`, `static_common.py`, `transformer_common.py`) have no
number. Run everything from the project root.

```
# Stage 0 - data preparation (R)
00_ches_stack.R              CHES source: 1999-2024 trend + wave supplement
01_root_data.R               link CHES <-> CMP, attach text -> match_close/avg.csv
02_quasi_sentences.R         quasi-sentence chunks for the BERT models
03_suggest_cmp_matches.py    helper: ranked CMP candidates for unmatched CHES parties

# Stage 1 - text representations (Argon)
10_bow.py                    bag of words (count / relfreq / tf-idf)
11_fasttext_cc.py            fastText Common Crawl+Wiki
12_fasttext_wiki.py          fastText Wiki
13_glove_wiki.py             GloVe Wiki
14_aligned_fasttext.py       aligned fastText
15_alc_fasttext_wiki.py      ALC on fastText Wiki
16_alc_glove_wiki.py         ALC on GloVe Wiki
17_xlm_roberta.py            frozen XLM-R-large
18_xlm_roberta_xnli.py       XLM-R-large XNLI
19_manifestoberta.py         ManifestoBERTa

# Stage 2 - model comparison grid (Argon)
20_predict_models.py         repeated 5x5 CV grid -> model_results_all.csv
21_merge_split_results.py    merge split-job outputs

# Stage 3 - engine (select, tune, deploy, validate)
30_select.py                 model/pooling choice per target -> selection.csv
31_tune.py                   hyperparameter tuning (Argon)
32_final.py                  OOF, conformal intervals, predictions for all docs (Argon)
33_validate.py               LOCO, temporal, external validation (Argon)
34_grouped_cv.py             party-grouped CV, reshuffle audit, grouped OOF (Argon)

# Stage 4 - validation analyses
40_cmp_combo.py              CMP codes vs ManifestoBERTa under grouped CV (Argon)
41_baselines.py              baseline table (party mean, family, CMP shares, stacks)
42_temporal_docs.py          per-document temporal holdout (Argon)
43_benchmark_links.py        link manifestos to GPS / V-Party / CHES-LA
44_external_grouped.py       held-out external correlations
45_conformal_grouped.py      interval coverage on new parties
46_reliability_ceiling.py    CHES expert-level reliability ceiling

# Stage 5 - extensions
50_manifestoberta_topics.py  sentence-level topic shares (GPU)
51_topic_shares.py           grouped CV on topic shares
52_finetune_manifestoberta.py  multi-task fine-tuning (GPU)
53_llm_scoring.py            LLM scoring arm (API budget needed)

# Paper
90_paper_assets.py           tables and figures -> Manuscript/assets/
```

Feature generation (Stage 1) and the Stage-2 comparison run on Argon (SGE): `qsub Code/argon_job/<NN>_<name>.job` (same number as the script it runs) (BERT jobs need the GPU queue; see CLAUDE.md §8 for resources).

**Argon locale note:** macOS Terminal sends `LC_CTYPE="UTF-8"` over SSH, which is not a valid Linux locale — SGE's perl-based submission verifier then rejects every `qsub` with `JSV stderr: perl: warning: Setting locale failed`. Fix once per session (or add to Argon's `~/.bashrc`):

``` bash
export LC_ALL=en_US.UTF-8
export LANG=en_US.UTF-8
```

## Required inputs (`Data/`)

-   `MPDataset_MPDS2025a.csv` — CMP manifesto dataset
-   `ches/` — raw CHES files (1999-2024 trend + wave CSVs)
-   `master_party_link.rds` — PartyFacts crosswalk (built by `party_link.R` in `Research_Project/Common_data`; copy here to refresh)
-   `manifesto_apikey.txt` — Manifesto API key (never commit)

Everything else in `Data/` is generated by the pipeline.

## Setup

``` bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

R packages are loaded via `pacman::p_load` at the top of each R script.

## Repository layout

```         
Code/         all pipeline scripts (R prep + Python features/models)
Code/argon_job/    SGE job scripts for the Argon HPC cluster
Data/  inputs + generated root data (gitignored)
Data/Processed/rm/           feature matrices, caches, model outputs (gitignored)
CLAUDE.md     operational contract: active settings, policies, changelog
```

`CLAUDE.md` is the source of truth for current defaults (CV setup, skip rules, TF-IDF/leakage policy, output schemas) and the full change history.
