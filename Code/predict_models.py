#!/usr/bin/env python3
"""
Multi-model regression comparison for party position estimation.

Stage-1 objective:
- Compare feature x model combinations fairly using fixed default parameters.
- Save CV metrics and coverage/eligibility diagnostics.

Design decisions (important):
1) Comparison-only script
   - This script intentionally does NOT train final production models or export
     test predictions. It exists to rank combinations fairly.
2) Uniform data policy across models
   - The same filtering rules (minimum train size, target variation checks) are
     applied to every model to avoid selection bias.
3) Coverage as first-class output
   - We save candidate-level and aggregated coverage tables so "performance vs.
     applicability" can be reviewed together.
4) Fixed defaults first, tuning later
   - Model defaults are fixed for Stage-1 fairness. Hyperparameter tuning
     should be done only after selecting top candidates.
5) Dependency scope
   - Core baselines use scikit-learn.
   - XGBoost baseline is included when the `xgboost` package is available.

Output files:
- model_results_all.csv: all candidates (evaluated + skipped) with CV metrics when available
- model_feature_method_summary.csv: aggregated performance + coverage summary
"""

import argparse
import json
import logging
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import RepeatedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR, SVR
from paths import PROCESSED  # Data/Raw, Data/Processed, Data/Processed/rm
try:
    from xgboost import XGBRegressor
except ImportError:  # pragma: no cover - runtime environment dependent
    XGBRegressor = None

warnings.filterwarnings("ignore", category=UserWarning)


@dataclass
class CVConfig:
    """Cross-validation runtime configuration."""
    n_splits: int = 5
    n_repeats: int = 5
    random_state: int = 42
    n_jobs: int = -1


@dataclass
class ModelSpec:
    """Model registry item with a stable name and constructor function."""
    name: str
    builder: Callable[[int], object]


# Representation registry (paper naming in comments; code keys stay stable):
# - fasttext          = "fastText-CC+Wiki"   (official cc.{lang}.300, Grave et al. 2018)
# - wiki_fasttext     = "fastText-Wiki"      (Wirsching et al. 2025 retrain)
# - wiki_glove        = "GloVe-Wiki"         (Wirsching et al. 2025)
# - aligned_fasttext  = "aligned-fastText"   (RCSLS, Joulin et al. 2018; shared space)
# - alc_*             = contextual (ALC) versions of the wiki pair
# - xlm_roberta       = XLM-R-large frozen; manifestoberta = its CMP-fine-tuned sibling
FEATURE_TYPES = {
    "fasttext": {"base_dir": "Data/Processed/rm/embedding/fasttext", "methods": ["mean", "tfidf"], "path_schema": "embedding"},
    "wiki_fasttext": {"base_dir": "Data/Processed/rm/embedding/wiki_fasttext", "methods": ["mean", "tfidf"], "path_schema": "embedding"},
    "wiki_glove": {"base_dir": "Data/Processed/rm/embedding/wiki_glove", "methods": ["mean", "tfidf"], "path_schema": "embedding"},
    "aligned_fasttext": {"base_dir": "Data/Processed/rm/embedding/aligned_fasttext", "methods": ["mean", "tfidf"], "path_schema": "embedding"},
    "alc_fasttext": {"base_dir": "Data/Processed/rm/embedding/alc_fasttext", "methods": ["mean", "tfidf"], "path_schema": "embedding"},
    "alc_glove": {"base_dir": "Data/Processed/rm/embedding/alc_glove", "methods": ["mean", "tfidf"], "path_schema": "embedding"},
    "xlm_roberta": {"base_dir": "Data/Processed/rm/embedding/xlm_roberta", "methods": ["mean", "cls"], "path_schema": "bert"},
    "manifestoberta": {"base_dir": "Data/Processed/rm/embedding/manifestoberta", "methods": ["mean", "cls"], "path_schema": "bert"},
    "bow_country_count": {"base_dir": "Data/Processed/rm/bow/country", "methods": ["count"], "path_schema": "bow"},
    "bow_country_relfreq": {"base_dir": "Data/Processed/rm/bow/country", "methods": ["relfreq"], "path_schema": "bow"},
    "bow_country_tfidf": {"base_dir": "Data/Processed/rm/bow/country", "methods": ["tfidf"], "path_schema": "bow"},
    "bow_language_count": {"base_dir": "Data/Processed/rm/bow/language", "methods": ["count"], "path_schema": "bow"},
    "bow_language_relfreq": {"base_dir": "Data/Processed/rm/bow/language", "methods": ["relfreq"], "path_schema": "bow"},
    "bow_language_tfidf": {"base_dir": "Data/Processed/rm/bow/language", "methods": ["tfidf"], "path_schema": "bow"},
}

DATASETS = ["match_close", "match_avg"]

# Representations whose document vectors live in ONE cross-lingual space.
# Pooled candidates are built for EVERY dense representation (BoW excluded:
# a cross-language union vocabulary explodes the dense-CSV architecture);
# for the non-shared-space families the pooled run is a deliberate NEGATIVE
# CONTROL — concatenating unaligned spaces should fail, and that failure is
# the evidence that pooled gains for the shared-space families come from the
# shared space, not merely from the larger n. Key comparison:
# wiki_fasttext(pooled) vs aligned_fasttext(pooled) = value of alignment.
SHARED_SPACE_FEATURES = {"aligned_fasttext", "xlm_roberta", "manifestoberta"}


def build_rf(rs: int) -> RandomForestRegressor:
    """
    Random Forest baseline for Stage-1 fair comparison.

    Parameter rationale:
    - n_estimators=500:
      Uses enough trees for stable bagging behavior while staying practical in runtime.
    - max_features="sqrt":
      Standard RF regularization to decorrelate trees and reduce variance.
    - max_depth=None:
      Allows full tree growth; RF controls overfitting via averaging across trees.
    - min_samples_split=2 / min_samples_leaf=1:
      Keep sklearn defaults for neutral baseline behavior.
    - random_state=rs:
      Ensures reproducible bootstrap sampling and feature subsampling.
    - n_jobs=-1:
      Uses all CPU cores for tree construction.
    """
    return RandomForestRegressor(
        n_estimators=500,
        criterion="squared_error",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        min_weight_fraction_leaf=0.0,
        max_features="sqrt",
        max_leaf_nodes=None,
        min_impurity_decrease=0.0,
        bootstrap=True,
        oob_score=False,
        n_jobs=-1,
        random_state=rs,
        verbose=0,
        warm_start=False,
        ccp_alpha=0.0,
        max_samples=None,
    )


def build_ridge(rs: int) -> Pipeline:
    """
    Ridge regression (L2 regularization) with feature standardization.

    Parameter rationale:
    - StandardScaler:
      Penalized linear models are scale-sensitive; features (embedding dims,
      term counts) live on very different scales than the 0-10 CHES targets.
      Scaling inside the pipeline keeps it fit on each CV training fold only.
    - RidgeCV over a log-spaced alpha grid:
      A fixed alpha=1.0 is arbitrary once features are standardized; efficient
      leave-one-out CV picks the strength per candidate at negligible cost.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", RidgeCV(alphas=np.logspace(-3, 3, 13))),
    ])


def build_lasso(rs: int) -> Pipeline:
    """
    Lasso regression (L1 regularization, sparse coefficients) with scaling.

    Parameter rationale:
    - StandardScaler + LassoCV:
      With unscaled features and a fixed alpha=1.0 the L1 penalty exceeded
      alpha_max for essentially every candidate, collapsing lasso to an
      intercept-only model. LassoCV picks alpha along the regularization path
      per training fold, so the model actually uses the features.
    - max_iter=10000:
      Increases convergence budget for high-dimensional text features.
    - random_state=rs:
      Keeps reproducibility where solver path depends on randomness.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LassoCV(
            max_iter=10000,
            tol=1e-4,
            random_state=rs,
        )),
    ])


def build_elasticnet(rs: int) -> Pipeline:
    """
    Elastic Net regression (mixed L1/L2 regularization) with scaling.

    Parameter rationale:
    - StandardScaler + ElasticNetCV:
      Same intercept-only collapse as lasso under fixed alpha=1.0 on unscaled
      features; the CV path selects alpha per training fold instead.
    - l1_ratio=0.5:
      Equal L1/L2 mix, avoiding strong prior toward pure lasso or pure ridge.
    - max_iter=10000:
      Improves convergence robustness in sparse/high-dimensional settings.
    - random_state=rs:
      Reproducible solver behavior.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", ElasticNetCV(
            l1_ratio=0.5,
            max_iter=10000,
            tol=1e-4,
            random_state=rs,
        )),
    ])


def build_svr_rbf(_: int) -> Pipeline:
    """
    Kernel SVR baseline (RBF kernel) with feature standardization.

    Parameter rationale:
    - StandardScaler:
      The RBF kernel and epsilon tube operate on raw feature/target distances,
      so unscaled inputs confound the comparison against tree models.
    - kernel="rbf":
      Non-linear function class for capturing non-linear signal from text features.
    - C=1.0:
      Default regularization tradeoff between margin smoothness and fit errors.
    - epsilon=0.1:
      Standard epsilon-insensitive tube width in regression.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVR(
            kernel="rbf",
            degree=3,
            gamma="scale",
            coef0=0.0,
            tol=1e-3,
            C=1.0,
            epsilon=0.1,
            shrinking=True,
            cache_size=200,
            verbose=False,
            max_iter=-1,
        )),
    ])


def build_linear_svr(rs: int) -> Pipeline:
    """
    Linear SVR baseline with feature standardization.

    Parameter rationale:
    - StandardScaler:
      LinearSVR with C=1.0 on unscaled count features produced degenerate fits
      (r2 as low as -169 on raw BoW counts); scaling restores a fair baseline.
    - C=1.0:
      Default regularization level.
    - epsilon=0.0:
      Uses strict error sensitivity (no epsilon dead zone) as a neutral baseline.
    - max_iter=10000:
      More iterations to improve convergence stability on text features.
    - random_state=rs:
      Reproducibility for randomized solver components.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearSVR(
            epsilon=0.0,
            tol=1e-4,
            C=1.0,
            loss="epsilon_insensitive",
            fit_intercept=True,
            intercept_scaling=1.0,
            dual=True,
            verbose=0,
            random_state=rs,
            max_iter=10000,
        )),
    ])


def build_gbrt(rs: int) -> GradientBoostingRegressor:
    """
    Gradient Boosting Regressor baseline (tree boosting).

    Parameter rationale:
    - n_estimators=300:
      Enough boosting stages for stable learning while controlling runtime.
    - learning_rate=0.05:
      Conservative step size; paired with more estimators for smoother optimization.
    - max_depth=3:
      Shallow trees (weak learners), standard for boosting generalization.
    - subsample=1.0:
      Deterministic full-sample boosting baseline (no stochastic subsampling).
    - random_state=rs:
      Reproducible tree fitting order and splits.
    """
    return GradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.05,
        n_estimators=300,
        subsample=1.0,
        criterion="friedman_mse",
        min_samples_split=2,
        min_samples_leaf=1,
        min_weight_fraction_leaf=0.0,
        max_depth=3,
        min_impurity_decrease=0.0,
        init=None,
        random_state=rs,
        max_features=None,
        alpha=0.9,
        verbose=0,
        max_leaf_nodes=None,
        warm_start=False,
        validation_fraction=0.1,
        n_iter_no_change=None,
        tol=1e-4,
        ccp_alpha=0.0,
    )


def build_dummy_mean(_: int) -> DummyRegressor:
    """
    Mean-prediction baseline.

    Predicts the training-fold mean of y for every validation point. This is
    the "no information" floor: every model's RMSE can be read relative to it
    (skill = 1 - RMSE_model / RMSE_dummy), which makes candidates comparable
    across targets with different variances.
    """
    return DummyRegressor(strategy="mean")


def build_ols(_: int) -> Pipeline:
    """
    Ordinary least squares baseline (the political-science default model).

    NOTE: with p >> n (300-1024 features, 15-80 samples) classical OLS is not
    identified; sklearn's LinearRegression returns the minimum-norm
    least-squares solution via SVD. It is included deliberately: its expected
    failure documents empirically why penalization (ridge/lasso/elasticnet)
    is required in this regime.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression()),
    ])


def build_xgboost(rs: int):
    """
    XGBoost baseline (gradient-boosted trees, histogram backend).

    Parameter rationale:
    - objective='reg:squarederror':
      Standard squared-error regression objective.
    - n_estimators=500 and learning_rate=0.05:
      Conservative boosting schedule for Stage-1 stability.
    - max_depth=6 and min_child_weight=1:
      Balanced tree complexity defaults.
    - subsample/colsample_* = 1.0:
      Deterministic full-sample baseline with no stochastic row/column subsampling.
    - reg_alpha=0.0 / reg_lambda=1.0:
      Default L1/L2 regularization in XGBoost.
    - tree_method='hist':
      Efficient CPU histogram algorithm for larger workloads.
    - random_state=rs:
      Reproducibility.
    """
    if XGBRegressor is None:
        raise ImportError("xgboost is not installed. Install dependency to use xgboost model.")
    return XGBRegressor(
        objective="reg:squarederror",
        booster="gbtree",
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=1.0,
        max_delta_step=0.0,
        subsample=1.0,
        colsample_bytree=1.0,
        colsample_bylevel=1.0,
        colsample_bynode=1.0,
        reg_alpha=0.0,
        reg_lambda=1.0,
        gamma=0.0,
        scale_pos_weight=1.0,
        base_score=0.5,
        tree_method="hist",
        grow_policy="depthwise",
        max_bin=256,
        eval_metric="rmse",
        n_jobs=-1,
        random_state=rs,
        verbosity=0,
    )


# Lineup rationale: models political scientists actually use, simple -> flexible.
# dummy_mean (no information) -> ols (no penalty) -> ridge/lasso/elasticnet
# (penalty types) -> linear_svr/svr_rbf (margin-based) -> rf/gbrt/xgboost (trees).
# hist_gbrt was removed 2026-07: an implementation variant of gbrt, not a
# method that appears as such in the literature.
MODEL_SPECS: Dict[str, ModelSpec] = {
    "dummy_mean": ModelSpec(name="dummy_mean", builder=build_dummy_mean),
    "ols": ModelSpec(name="ols", builder=build_ols),
    "ridge": ModelSpec(name="ridge", builder=build_ridge),
    "lasso": ModelSpec(name="lasso", builder=build_lasso),
    "elasticnet": ModelSpec(name="elasticnet", builder=build_elasticnet),
    "linear_svr": ModelSpec(name="linear_svr", builder=build_linear_svr),
    "svr_rbf": ModelSpec(name="svr_rbf", builder=build_svr_rbf),
    "rf": ModelSpec(name="rf", builder=build_rf),
    "gbrt": ModelSpec(name="gbrt", builder=build_gbrt),
    "xgboost": ModelSpec(name="xgboost", builder=build_xgboost),
}


def load_embedding_data(x_path: Path, y_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load dense embedding features and align with labels by doc_id.

    Expected schema:
    - X: doc_id, dim_0 ... dim_N
    - y: doc_id, ches_target

    Returns (X, y, doc_ids); doc_ids enable country-level subsetting.
    """
    df_x = pd.read_csv(x_path)
    df_y = pd.read_csv(y_path)
    df = df_x.merge(df_y, on="doc_id", how="inner")
    feature_cols = [c for c in df.columns if c.startswith("dim_")]
    X = df[feature_cols].values
    y = df["ches_target"].values
    doc_ids = df["doc_id"].astype(str).values
    return X, y, doc_ids


def load_bow_data(x_path: Path, y_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load BoW dense (DTM) format as numpy array.

    Expected schema:
    - X wide format: doc_id, feature1, feature2, ...
    - y: doc_id, ches_target

    Train and Test share the same column order (vocabulary aligned at save time).
    Returns (X, y, doc_ids).
    """
    df_x = pd.read_csv(x_path)
    df_y = pd.read_csv(y_path)

    # Merge to align doc_id order
    df = df_x.merge(df_y, on="doc_id", how="inner")

    # Extract feature columns (everything except doc_id and ches_target)
    feature_cols = [c for c in df.columns if c not in ("doc_id", "ches_target")]
    X = df[feature_cols].values
    y = df["ches_target"].values
    doc_ids = df["doc_id"].astype(str).values

    return X, y, doc_ids


def count_y_rows(y_path: Optional[Path]) -> int:
    """Count documents in a label file for coverage accounting."""
    if y_path is None or not y_path.exists():
        return 0
    try:
        return len(pd.read_csv(y_path, usecols=["doc_id"]))
    except Exception:
        return 0


def read_y_doc_ids(y_path: Optional[Path]) -> List[str]:
    """Read the doc_id column of a label file (for country-level accounting)."""
    if y_path is None or not y_path.exists():
        return []
    try:
        return pd.read_csv(y_path, usecols=["doc_id"])["doc_id"].astype(str).tolist()
    except Exception:
        return []


def load_country_maps(project_dir: Path) -> Dict[str, Dict[str, str]]:
    """
    Build manifesto_id -> countryname maps from the root data CSVs.

    Used to construct country-level training candidates for embedding/BERT
    features at predict time: their document vectors do not depend on the
    grouping (pre-trained/frozen encoders), so the country split only changes
    which rows form the training set. BoW is different: its vocabulary is
    group-dependent, so country-level BoW comes from its own feature files.
    """
    maps: Dict[str, Dict[str, str]] = {}
    for dataset in DATASETS:
        csv_path = PROCESSED / f"{dataset}.csv"
        if not csv_path.exists():
            logging.getLogger(__name__).warning(
                "Country map source missing (%s); country-level candidates "
                "for embedding/BERT features will be skipped for %s.",
                csv_path, dataset,
            )
            maps[dataset] = {}
            continue
        # countryname (CMP side) covers every manifesto; country_std (CHES
        # side) is NaN on unlabeled docs and only serves as a fallback for
        # root data generated before countryname was added.
        header = pd.read_csv(csv_path, nrows=0).columns
        country_col = "countryname" if "countryname" in header else "country_std"
        df = pd.read_csv(csv_path, usecols=["manifesto_id", country_col], dtype=str)
        df = df.dropna(subset=[country_col])
        maps[dataset] = dict(zip(df["manifesto_id"], df[country_col]))
    return maps


def discover_embedding_files(base_dir: Path, dataset: str, method: str) -> List[Dict]:
    """Discover embedding train pairs and optional test label files."""
    files: List[Dict] = []
    dataset_dir = base_dir / dataset
    if not dataset_dir.exists():
        return files
    for lang_dir in sorted(dataset_dir.iterdir()):  # sorted: deterministic row/fold order
        if not lang_dir.is_dir():
            continue
        method_dir = lang_dir / method
        if not method_dir.exists():
            continue
        lang = lang_dir.name
        for f in sorted(method_dir.glob(f"train_data_*_{lang}_{method}.x.csv")):
            stem = f.stem.replace(".x", "")
            parts = stem.split("_")
            target = "_".join(parts[2:-2])
            train_y = method_dir / f"train_data_{target}_{lang}_{method}.y.csv"
            test_y = method_dir / f"test_data_{target}_{lang}_{method}.y.csv"
            if f.exists() and train_y.exists():
                files.append(
                    {
                        "lang": lang,
                        "target": target,
                        "method": method,
                        "train_x": f,
                        "train_y": train_y,
                        "test_y": test_y if test_y.exists() else None,
                    }
                )
    return files


def discover_bert_files(base_dir: Path, dataset: str, method: str) -> List[Dict]:
    """
    Discover BERT embedding files with chunking-level directories.

    Expected path:
    {base_dir}/{dataset}/{chunking_mode}/{lang}/{pooling}/
      train_data_{target}_{lang}_{pooling}.x.csv
      train_data_{target}_{lang}_{pooling}.y.csv
      test_data_{target}_{lang}_{pooling}.y.csv (optional)
    """
    files: List[Dict] = []
    dataset_dir = base_dir / dataset
    if not dataset_dir.exists():
        return files

    for chunk_dir in sorted(dataset_dir.iterdir()):  # sorted: pooled row order (= fold assignment) must not depend on the filesystem
        if not chunk_dir.is_dir():
            continue
        chunking_mode = chunk_dir.name

        for lang_dir in sorted(chunk_dir.iterdir()):
            if not lang_dir.is_dir():
                continue
            lang = lang_dir.name

            method_dir = lang_dir / method
            if not method_dir.exists():
                continue

            for f in sorted(method_dir.glob(f"train_data_*_{lang}_{method}.x.csv")):
                stem = f.stem.replace(".x", "")
                parts = stem.split("_")
                target = "_".join(parts[2:-2])
                train_y = method_dir / f"train_data_{target}_{lang}_{method}.y.csv"
                test_y = method_dir / f"test_data_{target}_{lang}_{method}.y.csv"
                if f.exists() and train_y.exists():
                    files.append(
                        {
                            "lang": lang,
                            "target": target,
                            "method": method,
                            "chunking_mode": chunking_mode,
                            "train_x": f,
                            "train_y": train_y,
                            "test_y": test_y if test_y.exists() else None,
                        }
                    )
    return files


def discover_bow_files(base_dir: Path, dataset: str, method: str) -> List[Dict]:
    """
    Discover BoW train pairs and optional test label files.

    Handles both split modes:
    - country: Data/Processed/rm/bow/country/{dataset}/{country}/train_data_{target}_{lang}.x.csv
    - language: Data/Processed/rm/bow/language/{dataset}/{lang}/train_data_{target}_{lang}.x.csv

    File naming: train_data_{target}_{lang}[_tfidf].x.csv
    """
    files: List[Dict] = []
    dataset_dir = base_dir / dataset
    if not dataset_dir.exists():
        return files

    # All BoW variants share one directory, distinguished only by the trailing
    # method suffix: no suffix = count, "_relfreq", "_tfidf". Match the
    # requested method exactly so one method's glob never swallows another's.
    suffix = {"count": "", "relfreq": "_relfreq", "tfidf": "_tfidf"}[method]
    # Filename markers from an older bow_representation.py version; those files
    # must never be discovered (they would parse into garbage lang/target).
    legacy_markers = ("_stop_on", "_stop_off", "_stem_on", "_stem_off")

    for group_dir in sorted(dataset_dir.iterdir()):
        if not group_dir.is_dir():
            continue
        group_name = group_dir.name  # country name or language name

        for f in sorted(group_dir.glob("train_data_*.x.csv")):
            stem = f.stem.replace(".x", "")
            if any(marker in stem for marker in legacy_markers):
                continue
            if stem.endswith("_tfidf"):
                file_method = "tfidf"
            elif stem.endswith("_relfreq"):
                file_method = "relfreq"
            else:
                file_method = "count"
            if file_method != method:
                continue
            if suffix:
                stem = stem[: -len(suffix)]
            # stem format: train_data_{target}_{lang}
            parts = stem.split("_")
            # parts = ["train", "data", ...target_parts..., lang]
            lang = parts[-1]
            target = "_".join(parts[2:-1])

            train_y = group_dir / f"train_data_{target}_{lang}{suffix}.y.csv"
            test_y = group_dir / f"test_data_{target}_{lang}{suffix}.y.csv"

            if f.exists() and train_y.exists():
                files.append({
                    "group": group_name,  # country or language depending on mode
                    "lang": lang,
                    "target": target,
                    "method": method,
                    "train_x": f,
                    "train_y": train_y,
                    "test_y": test_y if test_y.exists() else None,
                })
    return files


def evaluate_model_cv(
    model_name: str,
    X: np.ndarray,
    y: np.ndarray,
    cv_config: CVConfig,
    random_state: int,
) -> Dict:
    """
    Evaluate one model with repeated K-fold CV and return summary metrics.

    Metrics:
    - RMSE, MAE, MedianAE, R2 (mean and std across folds/repeats)
    """
    spec = MODEL_SPECS[model_name]
    model = spec.builder(random_state)

    cv = RepeatedKFold(
        n_splits=cv_config.n_splits,
        n_repeats=cv_config.n_repeats,
        random_state=cv_config.random_state,
    )
    scoring = {
        "neg_rmse": "neg_root_mean_squared_error",
        "neg_mae": "neg_mean_absolute_error",
        "neg_medianae": "neg_median_absolute_error",
        "r2": "r2",
    }
    t0 = time.perf_counter()
    out = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=cv_config.n_jobs,
        return_train_score=False,
        error_score=np.nan,
    )
    fit_seconds = time.perf_counter() - t0
    # Folds that failed to fit produce NaN scores (error_score above). Count
    # them explicitly and average over the successful folds only, so a partial
    # failure is visible in the output instead of silently NaN-ing the metrics.
    n_failed_folds = int(np.isnan(out["test_neg_rmse"]).sum())

    # Per-fold RMSE (JSON list, fold order = RepeatedKFold order, which is
    # identical across candidates thanks to the fixed cv random_state): the
    # mean/std alone cannot support PAIRED candidate comparisons — fold-level
    # values allow matched significance tests in the analysis stage.
    fold_rmse = json.dumps([
        None if np.isnan(v) else round(float(-v), 6)
        for v in out["test_neg_rmse"]
    ])

    # For CV-regularized linear models, record the alpha selected on the FULL
    # training data (one extra cheap fit): diagnoses how much shrinkage each
    # representation needs under p >> n. (Not extracted per fold — that would
    # require return_estimator=True, which keeps 25 fitted models in memory
    # and is prohibitive for the tree ensembles sharing this code path.)
    chosen_alpha = np.nan
    if model_name in ("ridge", "lasso", "elasticnet"):
        try:
            full_fit = spec.builder(random_state).fit(X, y)
            est = full_fit[-1] if hasattr(full_fit, "__getitem__") else full_fit
            chosen_alpha = float(getattr(est, "alpha_", np.nan))
        except Exception:
            pass

    return {
        "rmse_mean": -np.nanmean(out["test_neg_rmse"]),
        "rmse_std": np.nanstd(out["test_neg_rmse"]),
        "mae_mean": -np.nanmean(out["test_neg_mae"]),
        "mae_std": np.nanstd(out["test_neg_mae"]),
        "medianae_mean": -np.nanmean(out["test_neg_medianae"]),
        "medianae_std": np.nanstd(out["test_neg_medianae"]),
        "r2_mean": np.nanmean(out["test_r2"]),
        "r2_std": np.nanstd(out["test_r2"]),
        "n_failed_folds": n_failed_folds,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "y_train_std": float(np.nanstd(y)),
        "fit_seconds": round(fit_seconds, 3),
        "chosen_alpha": chosen_alpha,
        "fold_rmse": fold_rmse,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-model CV comparison for party position estimation")
    parser.add_argument("--feature-type", type=str, choices=list(FEATURE_TYPES.keys()) + ["all"], default="all")
    parser.add_argument("--models", type=str, default="all", help="Comma-separated model names or 'all'")
    parser.add_argument("--output-dir", type=str, default="Data/Processed/rm/prediction/models")
    parser.add_argument(
        "--group-modes", type=str, default="language,country,pooled",
        help="Comma-separated training-unit modes (axis B): language, "
             "country (= country-language cell), pooled (multilingual; only "
             "for shared-space representations). BoW group modes come from "
             "its own feature files; embedding/BERT country candidates are "
             "built by subsetting rows at predict time; pooled candidates "
             "concatenate all languages of a target.",
    )
    parser.add_argument("--min-train-samples", type=int, default=15)
    parser.add_argument("--cv-splits", type=int, default=5)
    parser.add_argument("--cv-repeats", type=int, default=5)
    parser.add_argument(
        "--cv-n-jobs", type=int, default=-1,
        help="Parallel workers for cross_validate. Lower it (e.g. 4) for "
             "memory-heavy cells: rf x pooled x 1024-dim features peaks past "
             "the cluster's ~16-18G per-job cap with 16 workers.")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--log-level", type=str, choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    logger = logging.getLogger(__name__)

    if args.models == "all":
        model_names = list(MODEL_SPECS.keys())
    else:
        model_names = [m.strip() for m in args.models.split(",") if m.strip()]
        invalid = [m for m in model_names if m not in MODEL_SPECS]
        if invalid:
            raise ValueError(f"Unknown models: {invalid}. Valid: {list(MODEL_SPECS.keys())}")

    if "xgboost" in model_names and XGBRegressor is None:
        if args.models == "all":
            logger.warning(
                "xgboost package not installed; skipping the xgboost model. "
                "Install with: pip install -r requirements.txt"
            )
            model_names = [m for m in model_names if m != "xgboost"]
        else:
            raise ImportError(
                "Model 'xgboost' was explicitly requested but dependency is missing. "
                "Install with: pip install -r requirements.txt"
            )

    if args.feature_type == "all":
        feature_types = list(FEATURE_TYPES.keys())
    else:
        feature_types = [args.feature_type]

    project_dir = Path(__file__).parent.parent
    out_dir = project_dir / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    group_modes = [g.strip() for g in args.group_modes.split(",") if g.strip()]
    invalid_modes = [g for g in group_modes if g not in ("language", "country", "pooled")]
    if invalid_modes:
        raise ValueError(f"Unknown group modes: {invalid_modes}. Valid: language, country, pooled")

    country_maps: Dict[str, Dict[str, str]] = {}
    if "country" in group_modes:
        country_maps = load_country_maps(project_dir)

    cv_config = CVConfig(n_splits=args.cv_splits, n_repeats=args.cv_repeats,
                         random_state=args.random_state,
                         n_jobs=args.cv_n_jobs)
    logger.info("Models: %s", model_names)
    logger.info("Feature types: %s", feature_types)
    logger.info("Group modes (axis B): %s", group_modes)
    logger.info("CV: %d-fold x %d repeats", cv_config.n_splits, cv_config.n_repeats)
    logger.info("Min train samples: %d", args.min_train_samples)

    result_rows: List[Dict] = []
    global_candidates_seen = 0

    # Main loop order is model -> feature type -> dataset -> method -> lang-target.
    # This keeps screening summaries easy to interpret per model family.
    for model_name in model_names:
        logger.info("=== Model start: %s ===", model_name)
        for feature_type in feature_types:
            logger.info("[Model=%s] Feature type start: %s", model_name, feature_type)
            config = FEATURE_TYPES[feature_type]
            base_dir = project_dir / config["base_dir"]
            if not base_dir.exists():
                logger.warning("Skip %s/%s: missing %s", model_name, feature_type, base_dir)
                continue

            stats = {
                "model": model_name,
                "feature_type": feature_type,
                "total_candidates": 0,
                "evaluated": 0,
                "skipped_too_few_samples": 0,
                "skipped_constant_target": 0,
                "errors": 0,
            }

            for dataset in DATASETS:
                for method in config["methods"]:
                    logger.info(
                        "[Model=%s][Feature=%s] Discovering candidates for dataset=%s, method=%s",
                        model_name,
                        feature_type,
                        dataset,
                        method,
                    )
                    path_schema = config["path_schema"]
                    if path_schema == "bow":
                        files = discover_bow_files(base_dir, dataset, method)
                    elif path_schema == "bert":
                        files = discover_bert_files(base_dir, dataset, method)
                    else:
                        files = discover_embedding_files(base_dir, dataset, method)
                    # total_candidates is counted per training-unit variant
                    # inside the loop below (a language file can spawn several
                    # country-level candidates).
                    logger.info(
                        "[Model=%s][Feature=%s][Dataset=%s][Method=%s] Candidate files found: %d",
                        model_name,
                        feature_type,
                        dataset,
                        method,
                        len(files),
                    )

                    for idx, file_info in enumerate(files, start=1):
                        lang = file_info["lang"]
                        target = file_info["target"]
                        # BoW group comes from its own feature files (its
                        # vocabulary is group-dependent); embedding/BERT files
                        # are language-level and get country variants below.
                        group = file_info.get("group", lang)
                        n_test_full = count_y_rows(file_info.get("test_y"))
                        if idx == 1 or idx % 20 == 0 or idx == len(files):
                            logger.info(
                                "[Model=%s][Feature=%s][Dataset=%s][Method=%s] Progress %d/%d: group=%s, lang=%s, target=%s",
                                model_name, feature_type, dataset, method,
                                idx, len(files), group, lang, target,
                            )
                        try:
                            # ---- Build training-unit variants (axis B) ------
                            # Each variant = (group_label, group_mode, X, y, n_test)
                            if path_schema == "bow":
                                X_all, y_all, _train_ids = load_bow_data(
                                    file_info["train_x"], file_info["train_y"]
                                )
                                bow_mode = "country" if "country" in feature_type else "language"
                                if bow_mode not in group_modes:
                                    continue
                                variants = [(group, bow_mode, X_all, y_all, n_test_full)]
                            else:
                                X_all, y_all, train_ids = load_embedding_data(
                                    file_info["train_x"], file_info["train_y"]
                                )
                                variants = []
                                if "language" in group_modes:
                                    variants.append((lang, "language", X_all, y_all, n_test_full))
                                if "country" in group_modes:
                                    cmap = country_maps.get(dataset, {})
                                    if cmap:
                                        train_countries = np.array(
                                            [cmap.get(d) for d in train_ids], dtype=object
                                        )
                                        test_countries = [
                                            cmap.get(d)
                                            for d in read_y_doc_ids(file_info.get("test_y"))
                                        ]
                                        for c in sorted({c for c in train_countries if c}):
                                            mask = train_countries == c
                                            n_test_c = sum(1 for tc in test_countries if tc == c)
                                            variants.append(
                                                (c, "country", X_all[mask], y_all[mask], n_test_c)
                                            )

                            for group_label, group_mode, X_train, y_train, n_test in variants:
                                global_candidates_seen += 1
                                stats["total_candidates"] += 1

                                n_train = int(len(y_train))
                                n_total = n_train + n_test
                                train_cov = (n_train / n_total) if n_total > 0 else np.nan
                                has_var = len(np.unique(y_train)) > 1
                                pass_min = n_train >= args.min_train_samples

                                # Base row for all cases
                                base_row = {
                                    "model": model_name,
                                    "feature_type": feature_type,
                                    "dataset": dataset,
                                    "method": method,
                                    "chunking_mode": file_info.get("chunking_mode"),
                                    "group_mode": group_mode,
                                    "group": group_label,
                                    "language": lang,
                                    "target_ches": target,
                                    "n_train_samples": n_train,
                                    "n_test_samples": n_test,
                                    "n_total_docs": n_total,
                                    "train_coverage": train_cov,
                                }

                                # Screening rule 1: skip very small training sets.
                                if not pass_min:
                                    stats["skipped_too_few_samples"] += 1
                                    result_rows.append({
                                        **base_row,
                                        "rmse_mean": np.nan, "rmse_std": np.nan,
                                        "mae_mean": np.nan, "mae_std": np.nan,
                                        "medianae_mean": np.nan, "medianae_std": np.nan,
                                        "r2_mean": np.nan, "r2_std": np.nan,
                                        "n_samples": n_train, "n_features": np.nan,
                                        "eligible_for_cv": False, "skip_reason": "too_few_samples",
                                    })
                                    continue

                                # Screening rule 2: regression needs variation in target.
                                if not has_var:
                                    stats["skipped_constant_target"] += 1
                                    result_rows.append({
                                        **base_row,
                                        "rmse_mean": np.nan, "rmse_std": np.nan,
                                        "mae_mean": np.nan, "mae_std": np.nan,
                                        "medianae_mean": np.nan, "medianae_std": np.nan,
                                        "r2_mean": np.nan, "r2_std": np.nan,
                                        "n_samples": n_train, "n_features": np.nan,
                                        "eligible_for_cv": False, "skip_reason": "constant_target",
                                    })
                                    continue

                                # Eligible candidate: run repeated CV. A failure is
                                # recorded for THIS variant only, so one bad country
                                # cell no longer skips the language's remaining cells
                                # (pipeline review 2026-12-30).
                                try:
                                    cv_res = evaluate_model_cv(
                                        model_name=model_name,
                                        X=X_train,
                                        y=y_train,
                                        cv_config=cv_config,
                                        random_state=args.random_state,
                                    )
                                except Exception as e:
                                    stats["errors"] += 1
                                    logger.warning("Error [%s/%s/%s/%s/%s/%s]: %s", model_name,
                                                   feature_type, dataset, group_label, group_mode,
                                                   target, e)
                                    result_rows.append({
                                        **base_row,
                                        "rmse_mean": np.nan, "rmse_std": np.nan,
                                        "mae_mean": np.nan, "mae_std": np.nan,
                                        "medianae_mean": np.nan, "medianae_std": np.nan,
                                        "r2_mean": np.nan, "r2_std": np.nan,
                                        "n_samples": n_train, "n_features": np.nan,
                                        "eligible_for_cv": False, "skip_reason": "error",
                                    })
                                    continue
                                stats["evaluated"] += 1

                                result_rows.append({
                                    **base_row,
                                    **cv_res,
                                    "eligible_for_cv": True,
                                    "skip_reason": None,
                                })
                                logger.info(
                                    "[Model=%s][Feature=%s][Dataset=%s][Method=%s] Evaluated: group=%s(%s), target=%s, RMSE=%.4f, R2=%.4f",
                                    model_name, feature_type, dataset, method,
                                    group_label, group_mode, target,
                                    cv_res["rmse_mean"], cv_res["r2_mean"],
                                )
                        except Exception as e:
                            stats["errors"] += 1
                            logger.warning(
                                "Error [%s/%s/%s/%s/%s]: %s",
                                model_name, feature_type, dataset, method, target, e,
                            )
                            result_rows.append({
                                "model": model_name, "feature_type": feature_type,
                                "dataset": dataset, "method": method,
                                "chunking_mode": file_info.get("chunking_mode"),
                                "group_mode": None,
                                "group": group, "language": lang, "target_ches": target,
                                "n_train_samples": np.nan, "n_test_samples": n_test_full,
                                "n_total_docs": n_test_full if n_test_full > 0 else np.nan,
                                "train_coverage": np.nan,
                                "rmse_mean": np.nan, "rmse_std": np.nan,
                                "mae_mean": np.nan, "mae_std": np.nan,
                                "medianae_mean": np.nan, "medianae_std": np.nan,
                                "r2_mean": np.nan, "r2_std": np.nan,
                                "n_samples": np.nan, "n_features": np.nan,
                                "eligible_for_cv": False, "skip_reason": "error",
                            })
                            continue

                    # ---- Pooled (multilingual) candidates ------------------
                    # One candidate per target, concatenating every language's
                    # rows. Shared-space features = real candidates; unaligned
                    # static/ALC features = negative controls (see
                    # SHARED_SPACE_FEATURES note). BoW excluded (union-vocab
                    # dimensionality explosion).
                    if "pooled" in group_modes and path_schema != "bow":
                        pooled_groups: Dict[tuple, List[Dict]] = {}
                        for fi in files:
                            key = (fi["target"], fi.get("chunking_mode"))
                            pooled_groups.setdefault(key, []).append(fi)

                        for (target, chunking_mode), lang_files in sorted(pooled_groups.items()):
                            if len(lang_files) < 2:
                                continue  # pooling a single language = language mode
                            global_candidates_seen += 1
                            stats["total_candidates"] += 1
                            try:
                                x_parts, y_parts = [], []
                                n_test = 0
                                for fi in lang_files:
                                    Xp, yp, _ = load_embedding_data(fi["train_x"], fi["train_y"])
                                    x_parts.append(Xp)
                                    y_parts.append(yp)
                                    n_test += count_y_rows(fi.get("test_y"))
                                X_train = np.vstack(x_parts)
                                y_train = np.concatenate(y_parts)

                                n_train = int(len(y_train))
                                n_total = n_train + n_test
                                base_row = {
                                    "model": model_name,
                                    "feature_type": feature_type,
                                    "dataset": dataset,
                                    "method": method,
                                    "chunking_mode": chunking_mode,
                                    "group_mode": "pooled",
                                    "group": "pooled",
                                    "language": "multi",
                                    # True = genuine pooled candidate;
                                    # False = negative control (unaligned spaces)
                                    "shared_space": feature_type in SHARED_SPACE_FEATURES,
                                    "target_ches": target,
                                    "n_train_samples": n_train,
                                    "n_test_samples": n_test,
                                    "n_total_docs": n_total,
                                    "train_coverage": (n_train / n_total) if n_total > 0 else np.nan,
                                }

                                if n_train < args.min_train_samples:
                                    stats["skipped_too_few_samples"] += 1
                                    result_rows.append({
                                        **base_row,
                                        "rmse_mean": np.nan, "rmse_std": np.nan,
                                        "mae_mean": np.nan, "mae_std": np.nan,
                                        "medianae_mean": np.nan, "medianae_std": np.nan,
                                        "r2_mean": np.nan, "r2_std": np.nan,
                                        "n_samples": n_train, "n_features": np.nan,
                                        "eligible_for_cv": False, "skip_reason": "too_few_samples",
                                    })
                                    continue
                                if len(np.unique(y_train)) <= 1:
                                    stats["skipped_constant_target"] += 1
                                    result_rows.append({
                                        **base_row,
                                        "rmse_mean": np.nan, "rmse_std": np.nan,
                                        "mae_mean": np.nan, "mae_std": np.nan,
                                        "medianae_mean": np.nan, "medianae_std": np.nan,
                                        "r2_mean": np.nan, "r2_std": np.nan,
                                        "n_samples": n_train, "n_features": np.nan,
                                        "eligible_for_cv": False, "skip_reason": "constant_target",
                                    })
                                    continue

                                cv_res = evaluate_model_cv(
                                    model_name=model_name,
                                    X=X_train,
                                    y=y_train,
                                    cv_config=cv_config,
                                    random_state=args.random_state,
                                )
                                stats["evaluated"] += 1
                                result_rows.append({
                                    **base_row,
                                    **cv_res,
                                    "eligible_for_cv": True,
                                    "skip_reason": None,
                                })
                                logger.info(
                                    "[Model=%s][Feature=%s][Dataset=%s][Method=%s] Evaluated POOLED: target=%s, n=%d langs=%d, RMSE=%.4f, R2=%.4f",
                                    model_name, feature_type, dataset, method,
                                    target, n_train, len(lang_files),
                                    cv_res["rmse_mean"], cv_res["r2_mean"],
                                )
                            except Exception as e:
                                stats["errors"] += 1
                                logger.warning(
                                    "Pooled error [%s/%s/%s/%s/%s]: %s",
                                    model_name, feature_type, dataset, method, target, e,
                                )
                                result_rows.append({
                                    "model": model_name, "feature_type": feature_type,
                                    "dataset": dataset, "method": method,
                                    "chunking_mode": chunking_mode,
                                    "group_mode": "pooled",
                                    "group": "pooled", "language": "multi",
                                    "target_ches": target,
                                    "n_train_samples": np.nan, "n_test_samples": np.nan,
                                    "n_total_docs": np.nan, "train_coverage": np.nan,
                                    "rmse_mean": np.nan, "rmse_std": np.nan,
                                    "mae_mean": np.nan, "mae_std": np.nan,
                                    "medianae_mean": np.nan, "medianae_std": np.nan,
                                    "r2_mean": np.nan, "r2_std": np.nan,
                                    "n_samples": np.nan, "n_features": np.nan,
                                    "eligible_for_cv": False, "skip_reason": "error",
                                })
                                continue
            logger.info(
                "[Model=%s][Feature=%s] Completed. total=%d, evaluated=%d, skipped_small=%d, skipped_constant=%d, errors=%d",
                model_name,
                feature_type,
                stats["total_candidates"],
                stats["evaluated"],
                stats["skipped_too_few_samples"],
                stats["skipped_constant_target"],
                stats["errors"],
            )
        logger.info("=== Model complete: %s ===", model_name)

    # Final table materialization and persistence.
    results_df = pd.DataFrame(result_rows)

    if len(results_df) > 0:
        results_df.to_csv(out_dir / "model_results_all.csv", index=False)
        logger.info("Saved model results to %s", out_dir)

        # Coverage summary from results_df
        coverage_summary = (
            results_df.groupby(["model", "feature_type", "method", "chunking_mode", "group_mode"], dropna=False)
            .agg(
                n_candidates=("eligible_for_cv", "size"),
                n_eligible_cv=("eligible_for_cv", "sum"),
                cv_pass_rate=("eligible_for_cv", "mean"),
                mean_train_coverage=("train_coverage", "mean"),
                mean_train_samples=("n_train_samples", "mean"),
                mean_total_docs=("n_total_docs", "mean"),
            )
            .reset_index()
        )

        # Performance summary from eligible candidates only
        perf_summary = (
            results_df[results_df["eligible_for_cv"] == True]
            .groupby(["model", "feature_type", "method", "chunking_mode", "group_mode"], dropna=False)
            .agg(
                n_evaluated=("rmse_mean", "size"),
                rmse_mean_avg=("rmse_mean", "mean"),
                mae_mean_avg=("mae_mean", "mean"),
                medianae_mean_avg=("medianae_mean", "mean"),
                r2_mean_avg=("r2_mean", "mean"),
            )
            .reset_index()
        )

        feature_method_summary = coverage_summary.merge(
            perf_summary,
            on=["model", "feature_type", "method", "chunking_mode", "group_mode"],
            how="left",
        )
        feature_method_summary["n_skipped"] = (
            feature_method_summary["n_candidates"] - feature_method_summary["n_eligible_cv"]
        )
        feature_method_summary.to_csv(out_dir / "model_feature_method_summary.csv", index=False)
        logger.info("Saved coverage/performance summary to %s", out_dir / "model_feature_method_summary.csv")
    else:
        logger.warning("No model results generated.")


if __name__ == "__main__":
    main()
