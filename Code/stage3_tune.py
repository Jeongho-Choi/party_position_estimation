"""
Stage 3, step 3 — nested-CV hyperparameter tuning of the selected combos.

Scope (design 2026-07-28, CLAUDE.md part 25): tuning runs ONLY for the
per-target winners chosen by stage3_select.py (Data/Processed/rm/stage3/selection.csv) on
the default engine manifestoberta x pooled x fixed (match_close primary).

Protocol:
- Outer CV: RepeatedKFold(5 x 5, random_state=42) — the Stage-2 protocol.
- Inner tuning:
  - ridge: RidgeCV over a FINE alpha grid (logspace(-3, 5, 81); Stage-2
    baseline used logspace(-3, 3, 13)). RidgeCV's efficient LOO is the
    inner loop, so the outer evaluation is honestly nested.
  - gbrt: GridSearchCV (inner 5-fold) over learning_rate x max_depth x
    subsample, with n_estimators=1000 + early stopping
    (n_iter_no_change=20) replacing an explicit n_estimators grid.
- The UNTUNED Stage-2 baseline is re-evaluated here on the SAME assembled
  matrix and the same outer folds, so tuned-vs-baseline is a perfectly
  PAIRED comparison (Stage-2's own pooled row assembly depended on
  filesystem iteration order, so its fold vectors are not reusable).
  Significance: one-sided Nadeau-Bengio corrected paired t-test
  (variance factor 1/25 + 1/4), as in stage3_select.py.
- Final hyperparameters for the Stage-3 refit come from the inner selector
  fitted once on the FULL training data (same convention as Stage-2's
  chosen_alpha diagnostic).

Inputs:
- Data/Processed/rm/stage3/selection.csv (from stage3_select.py; sync to Argon with code)
- Data/Processed/rm/embedding/manifestoberta/{dataset}/fixed/{lang}/{pooling}/train_data_*

Outputs (per-target rows appended as they finish — a killed job keeps
completed targets; rerunning skips targets already in the CSV):
- Data/Processed/rm/stage3/tuning_results.csv
- Data/Processed/rm/stage3/tuned_params.json  (target -> final hyperparameters)
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats as scistats
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import (GridSearchCV, KFold, RepeatedKFold,
                                     cross_validate)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from paths import RM  # Data/Raw, Data/Processed, Data/Processed/rm

logger = logging.getLogger("stage3_tune")

PROJECT_DIR = Path(__file__).resolve().parent.parent


def stage3_dir(dataset: str) -> Path:
    """Default Stage-3 output dir. match_close keeps the historical Data/Processed/rm/stage3;
    other datasets get Data/Processed/rm/stage3/<dataset> so resume keys (target only) and
    tuned_params.json never mix datasets."""
    base = RM / "stage3"
    return base if dataset == "match_close" else base / dataset


ENGINE_FEATURE = "manifestoberta"
ENGINE_CHUNKING = "fixed"

CV_SPLITS = 5
CV_REPEATS = 5
RANDOM_STATE = 42
NB_RHO = 1.0 / (CV_SPLITS - 1)  # n_test / n_train for k-fold

FINE_ALPHAS = np.logspace(-3, 5, 81)
BASE_ALPHAS = np.logspace(-3, 3, 13)  # Stage-2 ridge baseline grid
GBRT_GRID = {
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "max_depth": [2, 3, 4],
    "subsample": [0.7, 0.85, 1.0],
}


def nb_paired_test(d: np.ndarray) -> Tuple[float, float]:
    """One-sided NB-corrected paired t-test; d > 0 means tuned is better."""
    n = len(d)
    mean_d = float(np.mean(d))
    var_d = float(np.var(d, ddof=1))
    if var_d == 0.0:
        return (np.inf if mean_d > 0 else -np.inf if mean_d < 0 else 0.0,
                0.0 if mean_d > 0 else 1.0)
    se = np.sqrt(var_d * (1.0 / n + NB_RHO))
    t = mean_d / se
    return t, float(scistats.t.sf(t, df=n - 1))


# ---------------------------------------------------------------------------
# Model builders
# ---------------------------------------------------------------------------

def build_ridge_baseline() -> Pipeline:
    """Stage-2 ridge exactly (predict_models.build_ridge)."""
    return Pipeline([("scaler", StandardScaler()),
                     ("model", RidgeCV(alphas=BASE_ALPHAS))])


def build_ridge_tuned() -> Pipeline:
    return Pipeline([("scaler", StandardScaler()),
                     ("model", RidgeCV(alphas=FINE_ALPHAS))])


def build_gbrt_baseline(rs: int) -> GradientBoostingRegressor:
    """Stage-2 gbrt exactly (predict_models.build_gbrt)."""
    return GradientBoostingRegressor(
        loss="squared_error", learning_rate=0.05, n_estimators=300,
        subsample=1.0, max_depth=3, random_state=rs,
    )


def build_gbrt_tuned(rs: int, inner_n_jobs: int) -> GridSearchCV:
    base = GradientBoostingRegressor(
        loss="squared_error", random_state=rs,
        n_estimators=1000, validation_fraction=0.1,
        n_iter_no_change=20, tol=1e-4,
    )
    return GridSearchCV(
        base, GBRT_GRID,
        cv=KFold(n_splits=5, shuffle=True, random_state=rs),
        scoring="neg_root_mean_squared_error",
        n_jobs=inner_n_jobs, refit=True,
    )


# ---------------------------------------------------------------------------
# Feature assembly (deterministic: sorted language dirs)
# ---------------------------------------------------------------------------

def assemble_pooled(base_dir: Path, dataset: str, pooling: str,
                    target: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Concatenate all languages' train rows for one target (pooled unit)."""
    x_parts, y_parts, langs = [], [], []
    chunk_dir = base_dir / dataset / ENGINE_CHUNKING
    if not chunk_dir.exists():
        raise FileNotFoundError(f"Feature dir missing: {chunk_dir}")
    for lang_dir in sorted(chunk_dir.iterdir()):
        if not lang_dir.is_dir():
            continue
        lang = lang_dir.name
        stem = lang_dir / pooling / f"train_data_{target}_{lang}_{pooling}"
        x_path = Path(f"{stem}.x.csv")
        y_path = Path(f"{stem}.y.csv")
        if not (x_path.exists() and y_path.exists()):
            continue
        df_x = pd.read_csv(x_path)
        df_y = pd.read_csv(y_path)
        df = df_x.merge(df_y, on="doc_id", how="inner")
        feature_cols = [c for c in df.columns if c.startswith("dim_")]
        x_parts.append(df[feature_cols].values)
        y_parts.append(df["ches_target"].values)
        langs.append(lang)
    if not x_parts:
        raise FileNotFoundError(f"No train files found for target={target}, "
                                f"pooling={pooling} under {chunk_dir}")
    return np.vstack(x_parts), np.concatenate(y_parts), langs


# ---------------------------------------------------------------------------
# Per-target tuning
# ---------------------------------------------------------------------------

def eval_outer(model, X: np.ndarray, y: np.ndarray, n_jobs: int) -> Dict:
    cv = RepeatedKFold(n_splits=CV_SPLITS, n_repeats=CV_REPEATS,
                       random_state=RANDOM_STATE)
    t0 = time.perf_counter()
    out = cross_validate(
        model, X, y, cv=cv,
        scoring={"neg_rmse": "neg_root_mean_squared_error", "r2": "r2"},
        n_jobs=n_jobs, error_score=np.nan,
    )
    seconds = time.perf_counter() - t0
    rmse = -out["test_neg_rmse"]
    return {
        "fold_rmse": rmse,
        "rmse_mean": float(np.nanmean(rmse)),
        "r2_mean": float(np.nanmean(out["test_r2"])),
        "n_failed_folds": int(np.isnan(rmse).sum()),
        "seconds": round(seconds, 1),
    }


def tune_target(target: str, model_name: str, pooling: str, dataset: str,
                base_dir: Path, n_jobs: int) -> Tuple[Dict, Dict]:
    X, y, langs = assemble_pooled(base_dir, dataset, pooling, target)
    logger.info("[%s] model=%s pooling=%s n=%d p=%d langs=%d",
                target, model_name, pooling, len(y), X.shape[1], len(langs))

    if model_name == "ridge":
        baseline = build_ridge_baseline()
        tuned = build_ridge_tuned()
        outer_jobs_base, outer_jobs_tuned = n_jobs, n_jobs
    elif model_name == "gbrt":
        baseline = build_gbrt_baseline(RANDOM_STATE)
        # Parallelize the inner grid; keep the outer loop serial so memory
        # stays bounded (25 concurrent GridSearchCVs would each hold a grid).
        tuned = build_gbrt_tuned(RANDOM_STATE, inner_n_jobs=n_jobs)
        outer_jobs_base, outer_jobs_tuned = n_jobs, 1
    else:
        raise ValueError(f"Unsupported model for tuning: {model_name}")

    res_base = eval_outer(baseline, X, y, outer_jobs_base)
    res_tuned = eval_outer(tuned, X, y, outer_jobs_tuned)

    ok = (res_base["n_failed_folds"] == 0 and res_tuned["n_failed_folds"] == 0)
    if ok:
        t, p = nb_paired_test(res_base["fold_rmse"] - res_tuned["fold_rmse"])
    else:
        t, p = np.nan, np.nan

    # Final hyperparameters: inner selector fitted once on the full data.
    final_params: Dict = {}
    if model_name == "ridge":
        fit = build_ridge_tuned().fit(X, y)
        final_params = {"alpha": float(fit[-1].alpha_)}
    else:
        search = build_gbrt_tuned(RANDOM_STATE, inner_n_jobs=n_jobs).fit(X, y)
        final_params = {k: (float(v) if isinstance(v, float) else v)
                        for k, v in search.best_params_.items()}
        final_params["n_estimators_early_stop"] = int(
            search.best_estimator_.n_estimators_)

    row = {
        "target_ches": target,
        "model": model_name,
        "pooling": pooling,
        "dataset": dataset,
        "n_train_samples": int(len(y)),
        "n_languages": len(langs),
        "baseline_rmse_mean": res_base["rmse_mean"],
        "tuned_rmse_mean": res_tuned["rmse_mean"],
        "baseline_r2_mean": res_base["r2_mean"],
        "tuned_r2_mean": res_tuned["r2_mean"],
        "rmse_improvement": res_base["rmse_mean"] - res_tuned["rmse_mean"],
        "nb_t": round(t, 4) if np.isfinite(t) else t,
        "nb_p": round(p, 6) if np.isfinite(p) else p,
        "tuned_beats_baseline": bool(ok and p < 0.05
                                     and res_tuned["rmse_mean"] < res_base["rmse_mean"]),
        "n_failed_folds_baseline": res_base["n_failed_folds"],
        "n_failed_folds_tuned": res_tuned["n_failed_folds"],
        "final_params": json.dumps(final_params),
        "baseline_fold_rmse": json.dumps(
            [None if np.isnan(v) else round(float(v), 6)
             for v in res_base["fold_rmse"]]),
        "tuned_fold_rmse": json.dumps(
            [None if np.isnan(v) else round(float(v), 6)
             for v in res_tuned["fold_rmse"]]),
        "baseline_seconds": res_base["seconds"],
        "tuned_seconds": res_tuned["seconds"],
    }
    return row, final_params


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="match_close",
                        choices=["match_close", "match_avg"])
    parser.add_argument("--selection-csv",
                        default=str(RM / "stage3" / "selection.csv"))
    parser.add_argument("--out-dir", default=None,
                        help="Default: Data/Processed/rm/stage3 for match_close, Data/Processed/rm/stage3/<dataset> otherwise (keeps resume files per dataset).")
    parser.add_argument("--targets", default="all",
                        help="Comma-separated subset of targets (default all).")
    parser.add_argument("--feature-dir",
                        default=str(RM / "embedding" / ENGINE_FEATURE),
                        help="Root of the manifestoberta feature tree "
                             "(override for smoke tests).")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(level=args.log_level,
                        format="%(asctime)s %(levelname)s %(message)s")

    sel = pd.read_csv(args.selection_csv)
    sel = sel[sel.model.notna()]
    if args.targets != "all":
        wanted = {t.strip() for t in args.targets.split(",")}
        sel = sel[sel.target_ches.isin(wanted)]

    out_dir = Path(args.out_dir) if args.out_dir else stage3_dir(args.dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_csv = out_dir / "tuning_results.csv"
    params_json = out_dir / "tuned_params.json"

    done: set = set()
    if results_csv.exists():
        done = set(pd.read_csv(results_csv).target_ches)
        logger.info("Resume: %d targets already tuned", len(done))

    all_params: Dict[str, Dict] = {}
    if params_json.exists():
        all_params = json.loads(params_json.read_text())

    base_dir = Path(args.feature_dir)

    todo = [r for r in sel.itertuples() if r.target_ches not in done]
    logger.info("Tuning %d targets (dataset=%s)", len(todo), args.dataset)

    for i, r in enumerate(todo, 1):
        logger.info("=== [%d/%d] %s ===", i, len(todo), r.target_ches)
        try:
            row, final_params = tune_target(
                r.target_ches, r.model, r.pooling, args.dataset,
                base_dir, args.n_jobs)
        except Exception:
            logger.exception("Target %s failed; continuing", r.target_ches)
            continue
        # Append incrementally so a killed job keeps finished targets.
        pd.DataFrame([row]).to_csv(results_csv, mode="a", index=False,
                                   header=not results_csv.exists())
        all_params[r.target_ches] = {
            "model": r.model, "pooling": r.pooling, **final_params}
        params_json.write_text(json.dumps(all_params, indent=2))
        logger.info("[%s] baseline RMSE %.4f -> tuned %.4f (p=%s)",
                    r.target_ches, row["baseline_rmse_mean"],
                    row["tuned_rmse_mean"], row["nb_p"])

    logger.info("Done. Results: %s | Params: %s", results_csv, params_json)


if __name__ == "__main__":
    main()
