# Stage-2 verified numbers for the draft (computed 2026-12-06)

Grid: 1,819,624 candidate rows, 788,134 eligible for CV.
Models: 10, feature types: 14, targets: 73.

## Matched-pair comparisons (all matched cells: model x dataset x method x chunking x unit x group x target)
- ManifestoBERTa vs frozen XLM-R-large (fine-tuning effect): n=139,432 pairs; second wins 69.1%; median RMSE improvement +0.1412
- ALC-fastText vs fastText-Wiki (contextualization effect): n=67,580 pairs; second wins 49.2%; median RMSE improvement +0.0000
- ALC-GloVe vs GloVe-Wiki (contextualization effect): n=67,580 pairs; second wins 50.1%; median RMSE improvement +0.0001
- aligned-fastText vs fastText-Wiki (alignment cost): n=67,580 pairs; second wins 42.8%; median RMSE improvement +0.0000

## Pooled unit, mean skill by representation (model=ridge, method=mean, dataset=match_close)
- alc_fasttext [negative control]: mean skill 0.073 (n=73)
- alc_glove [negative control]: mean skill 0.055 (n=73)
- aligned_fasttext [shared space]: mean skill 0.110 (n=73)
- fasttext [negative control]: mean skill 0.037 (n=73)
- manifestoberta [shared space]: mean skill 0.260 (n=146)
- wiki_fasttext [negative control]: mean skill 0.052 (n=73)
- wiki_glove [negative control]: mean skill 0.037 (n=73)
- xlm_roberta [shared space]: mean skill 0.158 (n=146)

## Flagship: manifestoberta x pooled x fixed x mean, match_close
- lrgen: ridge R2 0.726 / RMSE 1.173; gbrt R2 0.729; dummy RMSE 2.252; skill(ridge) 0.479; n=924
- lrecon: ridge R2 0.712 / RMSE 1.154; gbrt R2 0.698; dummy RMSE 2.163; skill(ridge) 0.467; n=924
- galtan: ridge R2 0.623 / RMSE 1.540; gbrt R2 0.636; dummy RMSE 2.521; skill(ridge) 0.389; n=924
- eu_position: ridge R2 0.624 / RMSE 1.038; gbrt R2 0.624; dummy RMSE 1.700; skill(ridge) 0.389; n=924
- immigrate_policy: ridge R2 0.639 / RMSE 1.439; gbrt R2 0.651; dummy RMSE 2.412; skill(ridge) 0.403; n=757
- redistribution: ridge R2 0.651 / RMSE 1.211; gbrt R2 0.630; dummy RMSE 2.067; skill(ridge) 0.414; n=680
- sociallifestyle: ridge R2 0.638 / RMSE 1.608; gbrt R2 0.633; dummy RMSE 2.688; skill(ridge) 0.402; n=629
- civlib_laworder: ridge R2 0.632 / RMSE 1.399; gbrt R2 0.642; dummy RMSE 2.320; skill(ridge) 0.397; n=678
- eu_dissent: ridge R2 0.130 / RMSE 1.309; gbrt R2 0.117; dummy RMSE 1.410; skill(ridge) 0.071; n=923
- eu_salience: ridge R2 0.242 / RMSE 1.432; gbrt R2 0.269; dummy RMSE 1.654; skill(ridge) 0.134; n=923
- lrecon_blur: ridge R2 0.211 / RMSE 1.400; gbrt R2 0.200; dummy RMSE 1.624; skill(ridge) 0.138; n=221
- galtan_blur: ridge R2 0.081 / RMSE 1.442; gbrt R2 -0.038; dummy RMSE 1.542; skill(ridge) 0.065; n=221

All 73 targets (flagship engine, ridge/mean): mean skill 0.269, median 0.279, n_targets=73
Position-style targets: mean skill 0.323 (n=44); dissent/blur/salience: mean 0.187, range -0.006 to 0.367 (n=29)

## Stage-3 selection (from rm/stage3/selection.csv)
- ridge x mean kept for 65/73; switched: [{'target_ches': 'civlib_salience', 'model': 'ridge', 'pooling': 'cls'}, {'target_ches': 'enviro_salience', 'model': 'ridge', 'pooling': 'cls'}, {'target_ches': 'ethnic_salience', 'model': 'ridge', 'pooling': 'cls'}, {'target_ches': 'immigrate_dissent', 'model': 'gbrt', 'pooling': 'mean'}, {'target_ches': 'international_salience', 'model': 'ridge', 'pooling': 'cls'}, {'target_ches': 'lrecon_blur', 'model': 'ridge', 'pooling': 'cls'}, {'target_ches': 'regions', 'model': 'ridge', 'pooling': 'cls'}, {'target_ches': 'russian_interference', 'model': 'ridge', 'pooling': 'cls'}]
- mean R2 of chosen 0.4173 vs default-only 0.4094; mean skill 0.2745
