#!/bin/bash
# Resubmit every split Stage-2 cell that (a) has no results CSV yet and
# (b) has no queued/running job. Idempotent: run any time, as often as
# you like; finished and in-flight cells are skipped.
#
# LESSONS ENCODED HERE (2026-07):
# - qsub -v treats commas as SEPARATORS: multi-value MODELS/GROUP_MODES are
#   passed with '+' (run_predict_models.job translates back). The comma bug
#   silently ran only the first model of every multi-model cell and only
#   "language" of GROUP_MODES="language,country" — the gap-filling cells
#   below (olsridge/svr2/gbrt_*/las_ct/ene_ct) repair exactly that damage.
# - lasso/elasticnet on BERT features run language+country only (pooled
#   computationally excluded, author decision — ridge covers pooled).
# - Tree cells on contextual features are split per model x group mode
#   (long combined cells kept dying to node events / co-tenant memory).
# - Legacy dirs that DID complete are honored: fast_all (dummy_mean sweep),
#   svmxgb_* (linear_svr sweep), tree_* (rf sweep), tree_alc_glove (rf),
#   lasso_lc_*/enet_lc_* (language part).
#
# Usage (on Argon, from the project root):
#   export LC_ALL=en_US.UTF-8; export LANG=en_US.UTF-8
#   bash Code/argon_job/resubmit_missing.sh
set -u

J=Code/argon_job/run_predict_models.job
B=Data/Processed/rm/prediction/split

FEATURES="fasttext wiki_fasttext wiki_glove aligned_fasttext alc_fasttext alc_glove xlm_roberta manifestoberta bow_country_count bow_country_relfreq bow_country_tfidf bow_language_count bow_language_relfreq bow_language_tfidf"
BERT="xlm_roberta manifestoberta"
TREE_SPLIT="xlm_roberta manifestoberta alc_fasttext alc_glove"

running=$(qstat -u "$USER" -r 2>/dev/null | awk '/Full jobname:/ {print $3}')

n_done=0; n_live=0; n_resub=0; n_total=0

submit_if_needed () {
  local name=$1 models=$2 ft=$3 dir=$4 gm=${5:-}
  n_total=$((n_total + 1))
  if [ -f "$B/$dir/model_results_all.csv" ]; then
    n_done=$((n_done + 1)); return
  fi
  if echo "$running" | grep -qx "$name"; then
    n_live=$((n_live + 1)); return
  fi
  echo "RESUBMIT: $name"
  local vars="MODELS=$models,FEATURE_TYPE=$ft,OUT_DIR=$B/$dir"
  [ -n "$gm" ] && vars="$vars,GROUP_MODES=$gm"
  qsub -N "$name" -v "$vars" "$J"
  n_resub=$((n_resub + 1))
}

is_bert () { echo "$BERT" | grep -qw "$1"; }

# Completed legacy sweeps (single model each, thanks to the comma bug)
submit_if_needed pm_fast "dummy_mean" all fast_all
# Gap fill: ols + ridge over everything
submit_if_needed pm_olsridge "ols+ridge" all olsridge_all

for ft in $FEATURES; do
  if is_bert "$ft"; then
    # language part done under the lc_ dirs (comma bug ate "country");
    # country runs as its own cell.
    submit_if_needed "pm_las_lc_$ft" "lasso"      "$ft" "lasso_lc_$ft" "language"
    submit_if_needed "pm_ene_lc_$ft" "elasticnet" "$ft" "enet_lc_$ft"  "language"
    submit_if_needed "pm_las_ct_$ft" "lasso"      "$ft" "lasso_ct_$ft" "country"
    submit_if_needed "pm_ene_ct_$ft" "elasticnet" "$ft" "enet_ct_$ft"  "country"
  else
    submit_if_needed "pm_las_$ft"  "lasso"      "$ft" "lasso_$ft"
    submit_if_needed "pm_ene_$ft"  "elasticnet" "$ft" "enet_$ft"
  fi

  if echo "$TREE_SPLIT" | grep -qw "$ft"; then
    # rf covered either by a completed legacy tree_$ft dir (rf-only, comma
    # bug) or by rf_* split cells; gbrt always via its own split cells.
    if [ -f "$B/tree_$ft/model_results_all.csv" ]; then
      n_total=$((n_total + 1)); n_done=$((n_done + 1))
    else
      for g in lang ctry pool; do
        gm=language; [ "$g" = ctry ] && gm=country; [ "$g" = pool ] && gm=pooled
        submit_if_needed "pm_rf_${g}_$ft" "rf" "$ft" "rf_${g}_$ft" "$gm"
      done
    fi
    for g in lang ctry pool; do
      gm=language; [ "$g" = ctry ] && gm=country; [ "$g" = pool ] && gm=pooled
      submit_if_needed "pm_gbrt_${g}_$ft" "gbrt" "$ft" "gbrt_${g}_$ft" "$gm"
    done
  else
    # tree_$ft dirs hold the rf sweep (comma bug); gbrt as its own cell
    submit_if_needed "pm_tree_$ft" "rf"   "$ft" "tree_$ft"
    submit_if_needed "pm_gbrt_$ft" "gbrt" "$ft" "gbrt_$ft"
  fi

  # svmxgb_$ft dirs hold the linear_svr sweep; svr_rbf + xgboost refill
  submit_if_needed "pm_svm_$ft"  "linear_svr"        "$ft" "svmxgb_$ft"
  submit_if_needed "pm_svr2_$ft" "svr_rbf+xgboost"   "$ft" "svr2_$ft"
done

echo ""
echo "완료 $n_done / 실행·대기 $n_live / 재제출 $n_resub  (총 $n_total 셀)"
[ "$n_done" -eq "$n_total" ] && echo "모든 셀 완료 — python Code/merge_split_results.py 실행 가능"
