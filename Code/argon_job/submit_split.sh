#!/bin/bash
# Split Stage-2 into independent (model-group x feature-key) SGE jobs.
#
# WHY: a single all-in-one run cannot finish inside the 240h job limit
# (lasso/elasticnet use nested CV and alone need hundreds of hours), and
# predict_models.py writes its CSVs only at the END — hitting the wall loses
# everything. The grid is embarrassingly parallel, so each cell becomes its
# own job with its own OUT_DIR; merge with Code/merge_split_results.py after
# all jobs finish.
#
# Usage (on Argon, from the project root):
#   export LC_ALL=en_US.UTF-8; export LANG=en_US.UTF-8
#   bash Code/argon_job/submit_split.sh
set -u
# Multi-value MODELS use "+" (qsub -v splits on commas); the job translates "+" back to ",".
# Superseded for gap-filling by resubmit_missing.sh.

JOB=Code/argon_job/run_predict_models.job
BASE=Data/Processed/rm/prediction/split

FEATURES="fasttext wiki_fasttext wiki_glove aligned_fasttext alc_fasttext alc_glove xlm_roberta manifestoberta bow_country_count bow_country_relfreq bow_country_tfidf bow_language_count bow_language_relfreq bow_language_tfidf"

# 1) Cheap models: one job over ALL features (~13h based on the aborted run)
qsub -N pm_fast -v MODELS="dummy_mean+ols+ridge",FEATURE_TYPE="all",OUT_DIR="$BASE/fast_all" "$JOB"

# 2) Per-feature jobs for the expensive model groups
for ft in $FEATURES; do
  # nested-CV linear models: the dominant cost, one model per job
  qsub -N "pm_las_$ft"  -v MODELS="lasso",FEATURE_TYPE="$ft",OUT_DIR="$BASE/lasso_$ft" "$JOB"
  qsub -N "pm_ene_$ft"  -v MODELS="elasticnet",FEATURE_TYPE="$ft",OUT_DIR="$BASE/enet_$ft" "$JOB"
  # tree ensembles (500 trees x 25 folds; heavy on dense BoW)
  qsub -N "pm_tree_$ft" -v MODELS="rf+gbrt",FEATURE_TYPE="$ft",OUT_DIR="$BASE/tree_$ft" "$JOB"
  # remaining moderate models
  qsub -N "pm_svm_$ft"  -v MODELS="linear_svr+svr_rbf+xgboost",FEATURE_TYPE="$ft",OUT_DIR="$BASE/svmxgb_$ft" "$JOB"
done

echo ""
echo "Submitted: 1 + 14x4 = 57 jobs. Monitor with: qstat -u \$USER | wc -l"
echo "After ALL finish: python Code/merge_split_results.py"
