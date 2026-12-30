# Pipeline review — 2026-12-30

Full code review of Stages 0–3 (four reviewers, one per stage), findings
checked against the local data where possible. "Verified" = re-checked by
the main session; "reported" = reviewer's check only.

## Integrity: what is correct

- **Labels.** All 924 labeled manifestos' CHES values equal the raw CHES files
  exactly (770 via the 1999–2024 trend file, 154 via wave files 2010/2014/
  2017/2019/2024; the 2017 file's EU position sits under `position` and is
  handled). Wave choice follows CHES's own election reference (verified).
- **Party groups.** No CMP code maps to two CHES ids; CHES ids spanning
  several CMP codes are merged (conservative). No `cmp_` fallback groups in
  the grouped OOF (reported).
- **Stage 1.** doc_id / X / y alignment correct in every script; ALC
  transform orientation correct (reported, with checks).
- **Stage 2.** 1.82M rows: no duplicates, no failed folds, identical n and
  identical folds across models and representations within a cell, pooled n
  = sum of language n; NB correction correct; FLAG constants in
  make_paper_assets match the CSV (reported, two reviewers).
- **Stage 3.** Reshuffle, LOCO, tuning and BH numbers in the text match the
  CSVs; external-benchmark scale reversals match the codebooks (reported).

## A. Findings that change published numbers or claims

| # | Finding | Effect | Status |
|---|---|---|---|
| A1 | Reshuffle audit uses skill > 0 as the leak threshold, but party-held-out CV on the same reshuffled data gives skill −0.078 on average (max −0.037). Leak = plain − grouped. | Leak is +0.071 mean, +0.137 to +0.155 on the flagship axes, not "at most +0.042" (draft l. 121, 533) | Verified |
| A2 | tbl_grid averages over target × cell rows, not over targets; language/country columns cover 59/58 targets, pooled 73 | MB language 0.192 → 0.167, country 0.208 → 0.163; BoW-country tf-idf 0.151 → 0.127 | Code verified; numbers reported by two reviewers independently |
| A3 | Paired-delta figure counts country cells that are byte-identical copies of the language cell (single-country languages) | Pair count inflated (reported 125,372 → 87,212); win rates shift by about 1 point | Duplicates verified (23% of MB ridge country cells); size reported |
| A4 | OOF RMSE is the RMSE of the mean of 5 repeats (a bagged ensemble), not of a single fit | Grouped: single-fit RMSE higher by 0.033 on average (lrgen 1.262 → 1.288). Standard: about 0.016. Affects codebook skill, conformal widths, and the new baselines / external / conformal analyses | Verified |
| A5 | Selection: 3 uncorrected challenger tests per target (219 tests); 5 of 8 switches have p = .018–.044; winner's CV score reported | Selection gains ("R² 0.417 vs 0.409") are optimistic | Reported |
| A6 | "quasi" chunking falls back to fixed chunks for 123 of 924 labeled docs, mostly older ones (mean year 2001 vs 2012) | quasi-vs-fixed contrast confounded with time. The headline uses fixed chunks | Verified |
| A7 | Representations cover different languages (wiki/GloVe/ALC lack gl, hr, is, tr = 43 labeled docs; aligned lacks gl, is, mt) | Cross-family comparisons (e.g. aligned vs wiki 0.110 vs 0.052) rest on slightly different documents | Verified (43 docs) |

## B. Reproducibility and latent bugs (no current number known to change)

| # | Finding | Action |
|---|---|---|
| B1 | Pooled Stage-2 file order unsorted (known); effect large for small targets (eu_russia RMSE 2.141 vs 2.304) | Sort; rerun pooled cells on Argon |
| B2 | CMP corpus version not pinned (`mp_use_corpus_version` never called); cache labelled MPDS2025a | Pin version in mk_root_data.R and mk_quasi_sentences.R |
| B3 | Stage-1 resume markers ignore label/data version; stale per-target files never deleted | Argon: compare *.y.csv with current match_close |
| B4 | Partial downloads of wiki/GloVe vectors can load as an empty vocabulary (no `.part` file) | Argon: check "vectors loaded" log lines; add .part pattern |
| B5 | predict_models.py: one failing country cell silently drops the language's remaining cells (0 error rows today) | Narrow the try block |
| B6 | gbrt OOF/conformal uses GridSearch per fold, deployed model uses fixed trees (1 target: immigrate_dissent) | Align |
| B7 | Ridge alpha grid saturated (upper bound in 27–32% of transformer cells; lower in ~87% of BoW cells, i.e. BoW ridge ≈ OLS) | Widen grid; flagship impact ≤ 0.008 (checked via stage3_tune) |
| B8 | stage3_external_grouped: unlabeled docs have no CHES id, so "seen party" is decided by CMP code only (12 rows misclassed) | Use the PartyFacts / crosswalk mapping |
| B9 | suggest_cmp_matches.py: hard-coded path outside the project; crashes on empty years / no candidates (helper only) | Fix |
| B10 | BoW vocabulary / IDF fitted on all labeled docs incl. CV validation folds (label-free) | Note in paper |

## C. Design caveats (known, keep in the paper)

- ManifestoBERTa was fine-tuned on CMP codes; 801 of 924 evaluation docs
  have CMP annotations (membership proxy).
- ALC "mean" ≈ a fixed linear transform of the static mean (cosine 0.99999
  in simulation): the ALC null for mean pooling is algebraic.

## Status after the local fixes (same day)

| Item | Status |
|---|---|
| A1 reshuffle audit | tbl_audit now has the leakage row (mean +0.071; core axes +0.137 to +0.155). Draft text (l. 36, 121, 533) still says +0.042: rewrite |
| A2 tbl_grid | Fixed: within-target mean over the 58 targets common to every cell (MB 0.166 / 0.163 / 0.270) |
| A3 paired figure | Fixed: duplicates dropped. MB vs XLM-R n 81,524, win 78.2%, median +0.197; ALC-fastText vs fastText-Wiki n 40,122, win 55.3%, median +0.009 |
| A4 bagged OOF | Code fixed (single-fit RMSE, per-repeat conformal, per-repeat grouped OOF columns); numbers change after the Argon rerun of stage3_final and grouped_cv `oof` |
| A5 selection multiplicity | Not changed; report in the paper |
| A6, A7 | Not changed; report in the paper |
| B1 | Fixed (sorted discovery); pooled Stage-2 cells need an Argon rerun to change |
| B2 | Fixed (corpus 2025-1 pinned) |
| B3, B4 | B4 guarded (vocab_ok); both still to check on Argon |
| B5, B6, B8, B9 | Fixed |
| B7, B10 | Not changed (B7 would mix alpha grids across Stage-2 cells) |
