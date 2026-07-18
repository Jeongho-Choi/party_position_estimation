#!/bin/bash
# Resubmit every split Stage-2 cell that (a) has no results CSV yet and
# (b) has no queued/running job — i.e. cells killed by node maintenance.
# Idempotent: safe to run any time, as often as you like; finished and
# in-flight cells are skipped.
#
# Usage (on Argon, from the project root):
#   export LC_ALL=en_US.UTF-8; export LANG=en_US.UTF-8
#   bash argon_job/resubmit_missing.sh
set -u

J=argon_job/run_predict_models.job
B=rm/prediction/split

FEATURES="fasttext wiki_fasttext wiki_glove aligned_fasttext alc_fasttext alc_glove xlm_roberta manifestoberta bow_country_count bow_country_relfreq bow_country_tfidf bow_language_count bow_language_relfreq bow_language_tfidf"

# Full (untruncated) names of every queued/running job
running=$(qstat -u "$USER" -r 2>/dev/null | awk '/Full jobname:/ {print $3}')

n_done=0; n_live=0; n_resub=0

submit_if_needed () {
  local name=$1 models=$2 ft=$3 dir=$4
  if [ -f "$B/$dir/model_results_all.csv" ]; then
    n_done=$((n_done + 1)); return
  fi
  if echo "$running" | grep -qx "$name"; then
    n_live=$((n_live + 1)); return
  fi
  echo "RESUBMIT: $name"
  qsub -N "$name" -v MODELS="$models",FEATURE_TYPE="$ft",OUT_DIR="$B/$dir" "$J"
  n_resub=$((n_resub + 1))
}

submit_if_needed pm_fast "dummy_mean,ols,ridge" all fast_all
for ft in $FEATURES; do
  submit_if_needed "pm_las_$ft"  "lasso"                      "$ft" "lasso_$ft"
  submit_if_needed "pm_ene_$ft"  "elasticnet"                 "$ft" "enet_$ft"
  submit_if_needed "pm_tree_$ft" "rf,gbrt"                    "$ft" "tree_$ft"
  submit_if_needed "pm_svm_$ft"  "linear_svr,svr_rbf,xgboost" "$ft" "svmxgb_$ft"
done

echo ""
echo "완료 $n_done / 실행·대기 $n_live / 재제출 $n_resub  (총 57 셀)"
[ $((n_done)) -eq 57 ] && echo "모든 셀 완료 — python code/merge_split_results.py 실행 가능"
