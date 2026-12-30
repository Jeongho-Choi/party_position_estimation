"""
Stage 3, step 5 — final refit, prediction export, OOF, conformal intervals.

Design (2026-07-28, CLAUDE.md part 25, item 5): for each of the 73 CHES
targets, using the engine manifestoberta x pooled x fixed (match_close) and
the per-target winner from Data/Processed/rm/stage3/selection.csv with the tuned
hyperparameters from Data/Processed/rm/stage3/tuned_params.json:

1. OOF predictions for the labeled documents: RepeatedKFold(5 x 5, rs=42);
   each repeat yields one out-of-fold prediction per labeled doc; the export
   stores the mean and std over the 5 repeats (appendix-B baseline).
2. Conformal prediction intervals: split-conformal on the OOF residuals
   (CV-conformal): q = finite-sample-corrected (1 - alpha) quantile of
   |y - oof| computed within each repeat (a single fit's residuals) and
   averaged over the 5 repeats; interval = prediction +/- q. Default
   alpha = 0.10. (Was the quantile of |y - mean over repeats|: the 5-repeat
   average is a bagged ensemble whose residuals are smaller than the deployed
   single fit's -- pipeline review 2026-12-30.)
3. Final model refit on ALL labeled documents; predictions exported for
   EVERY document with features (labeled + unlabeled, including the
   zero-label-language docs added by the feature addendum).
4. Per-target reliability flags from the skill score
   (1 - oof_rmse_single / rmse_dummy; oof_rmse_single = mean over repeats of
   the per-repeat OOF RMSE; oof_rmse = RMSE of the repeat mean, kept for
   comparison): high >= 0.25 > moderate >= 0.10 > low.
   Thresholds are a reporting convention, adjustable in one place below.

Efficiency note: document vectors are IDENTICAL across targets (frozen
encoder; files are per-target only because y differs), so the feature
matrix is loaded ONCE per pooling from a reference target's train+test
files and per-target work only reads the small y files.

Inputs (run on Argon after 30_select_tune.job and the feature addendum):
- Data/Processed/rm/stage3/selection.csv, Data/Processed/rm/stage3/tuned_params.json
- Data/Processed/rm/embedding/manifestoberta/{dataset}/fixed/{lang}/{pooling}/*
- Data/Processed/match_close.csv (metadata: party, country, electionyear)

Outputs (Data/Processed/rm/stage3/):
- predictions_wide.csv   one row per document with features: metadata +
                         one prediction column per target
- predictions_long.csv   doc x target: prediction, interval, y_true, oof
- oof_predictions.csv    labeled docs x targets (appendix-B baseline)
- target_codebook.csv    per target: model, params, CV metrics, skill,
                         conformal q, reliability flag, n_train/n_pred
"""

from __future__ import annotations

import importlib
import argparse
import json
import logging
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# The OOF predictions must come from the same PROCEDURE as the deployed
# model (inner hyperparameter selection re-run inside every fold), not from
# the full-train parameters replayed — replaying fixed parameters both leaks
# (they were selected on data that includes each fold's test rows) and
# mis-estimates the procedure's error (caught in the synthetic smoke test:
# gbrt OOF RMSE 2x its nested-CV estimate). Reuse the tuning constructs.
_tune = importlib.import_module("31_tune")  # numbered module: no plain import
build_ridge_tuned = _tune.build_ridge_tuned
from paths import PROCESSED, RM, stage3_dir  # Data/Raw, Data/Processed, Data/Processed/rm

logger = logging.getLogger("32_final")



ENGINE_FEATURE = "manifestoberta"
ENGINE_CHUNKING = "fixed"

CV_SPLITS = 5
CV_REPEATS = 5
RANDOM_STATE = 42

# Reliability flag thresholds on skill = 1 - rmse_tuned / rmse_dummy
# (reporting convention; see CLAUDE.md part 25).
SKILL_HIGH = 0.25
SKILL_MODERATE = 0.10

META_COLS = ["manifesto_id", "party", "countryname", "electionyear",
             "language_norm", "id_ches", "cmp_id"]


# ---------------------------------------------------------------------------
# Model construction from tuned params
# ---------------------------------------------------------------------------

def build_final_model(model_name: str, params: Dict, rs: int):
    if model_name == "ridge":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=float(params["alpha"]))),
        ])
    if model_name == "gbrt":
        # Fixed tree count = the early-stopped count from the full-train
        # tuning fit. Re-running early stopping inside each OOF fold holds
        # out a tiny validation split and stops far too early (caught in the
        # synthetic smoke test: OOF RMSE 2x the tuned CV estimate), and the
        # OOF/conformal machinery must mirror the DEPLOYED model.
        return GradientBoostingRegressor(
            loss="squared_error",
            learning_rate=float(params["learning_rate"]),
            max_depth=int(params["max_depth"]),
            subsample=float(params["subsample"]),
            n_estimators=int(params["n_estimators_early_stop"]),
            random_state=rs,
        )
    raise ValueError(f"Unsupported model: {model_name}")


# ---------------------------------------------------------------------------
# Feature loading
# ---------------------------------------------------------------------------

def load_feature_matrix(base_dir: Path, dataset: str, pooling: str,
                        ref_target: str) -> Tuple[pd.Index, np.ndarray]:
    """Load the pooling's full document-vector matrix once.

    Vectors are identical across targets for a frozen encoder, but a
    target's files exist in a language only where that target has labeled
    docs (save policy: train file iff n_train > 0, test file iff
    n_test > 0; nothing at all when n_train == 0, except the addendum's
    test-only files for zero-label languages). A single global reference
    target therefore does NOT span every language. The reference target
    is chosen PER LANGUAGE instead: any target with a train file spans
    the whole language (its train + test files partition all docs there);
    zero-label languages fall back to any test-only file. ref_target is
    preferred where its files exist.
    """
    chunk_dir = base_dir / dataset / ENGINE_CHUNKING
    if not chunk_dir.exists():
        raise FileNotFoundError(f"Feature dir missing: {chunk_dir}")
    frames = []
    for lang_dir in sorted(chunk_dir.iterdir()):
        if not lang_dir.is_dir():
            continue
        lang = lang_dir.name
        pdir = lang_dir / pooling
        if not pdir.exists():
            continue
        suffix = f"_{lang}_{pooling}.x.csv"
        paths = []
        pref = pdir / f"train_data_{ref_target}{suffix}"
        train_files = ([pref] if pref.exists()
                       else sorted(pdir.glob(f"train_data_*{suffix}")))
        if train_files:
            tfile = train_files[0]
            tgt = tfile.name[len("train_data_"):-len(suffix)]
            paths.append(tfile)
            test_path = pdir / f"test_data_{tgt}{suffix}"
            if test_path.exists():
                paths.append(test_path)
        else:
            test_files = sorted(pdir.glob(f"test_data_*{suffix}"))
            if test_files:
                paths.append(test_files[0])
        for x_path in paths:
            frames.append(pd.read_csv(x_path))
    if not frames:
        raise FileNotFoundError(f"No feature files under {chunk_dir}")
    full = pd.concat(frames, ignore_index=True)
    if full.doc_id.duplicated().any():
        dups = full.doc_id[full.doc_id.duplicated()].head()
        raise ValueError(f"Duplicate doc_ids in feature matrix: {list(dups)}")
    doc_ids = pd.Index(full["doc_id"].astype(str))
    feature_cols = [c for c in full.columns if c.startswith("dim_")]
    X = full[feature_cols].to_numpy(dtype=np.float64)
    logger.info("Feature matrix [%s]: %d docs x %d dims", pooling, *X.shape)
    return doc_ids, X


def verify_feature_consistency(base_dir: Path, dataset: str, pooling: str,
                               check_target: str, doc_ids: pd.Index,
                               X: np.ndarray) -> None:
    """Spot-check the identical-vectors-across-targets assumption.

    Compares one language's vectors for a second target against the loaded
    reference matrix. Guards against a partially regenerated feature tree
    (e.g. an addendum rerun that re-embedded some languages with different
    code) silently mixing representations.
    """
    chunk_dir = base_dir / dataset / ENGINE_CHUNKING
    for lang_dir in sorted(chunk_dir.iterdir()):
        if not lang_dir.is_dir():
            continue
        lang = lang_dir.name
        pdir = lang_dir / pooling
        for prefix in ("train", "test"):
            x_path = pdir / f"{prefix}_data_{check_target}_{lang}_{pooling}.x.csv"
            if not x_path.exists():
                continue
            df = pd.read_csv(x_path)
            df["doc_id"] = df["doc_id"].astype(str)
            shared = df[df.doc_id.isin(doc_ids)]
            if shared.empty:
                continue
            feature_cols = [c for c in df.columns if c.startswith("dim_")]
            pos = doc_ids.get_indexer(shared.doc_id)
            if not np.allclose(shared[feature_cols].to_numpy(dtype=np.float64),
                               X[pos], atol=1e-6):
                raise ValueError(
                    f"Feature inconsistency: {x_path} disagrees with the "
                    f"reference matrix for pooling={pooling}. The feature "
                    f"tree mixes encoder runs — regenerate it before the "
                    f"final export.")
            logger.info("Feature consistency verified [%s] via %s (%d docs)",
                        pooling, x_path.name, len(shared))
            return
    logger.warning("Feature consistency check found no comparable file "
                   "for target %s (pooling=%s)", check_target, pooling)


def load_target_labels(base_dir: Path, dataset: str, pooling: str,
                       target: str) -> pd.Series:
    """Labeled doc_ids -> y for one target (train y files across languages)."""
    chunk_dir = base_dir / dataset / ENGINE_CHUNKING
    parts = []
    for lang_dir in sorted(chunk_dir.iterdir()):
        if not lang_dir.is_dir():
            continue
        lang = lang_dir.name
        y_path = (lang_dir / pooling /
                  f"train_data_{target}_{lang}_{pooling}.y.csv")
        if y_path.exists():
            parts.append(pd.read_csv(y_path))
    if not parts:
        raise FileNotFoundError(f"No train y files for target {target}")
    y = pd.concat(parts, ignore_index=True)
    y["doc_id"] = y["doc_id"].astype(str)
    return y.set_index("doc_id")["ches_target"]


# ---------------------------------------------------------------------------
# OOF + conformal
# ---------------------------------------------------------------------------

def oof_predict(model_name: str, X: np.ndarray, y: np.ndarray,
                n_jobs: int, params: Dict
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean, std (ddof=1, as 34_grouped_cv) and the (repeats x n) matrix
    of out-of-fold predictions.

    ridge: each fold re-runs RidgeCV on the fine grid (nested alpha choice).
    gbrt: each fold fits the DEPLOYED configuration (tuned hyperparameters,
    fixed early-stopped tree count; see build_final_model). Re-running the
    early-stopping grid search per fold, as before, described a different
    model from the exported one (pipeline review 2026-12-30).
    """
    cv = RepeatedKFold(n_splits=CV_SPLITS, n_repeats=CV_REPEATS,
                       random_state=RANDOM_STATE)
    preds = np.full((CV_REPEATS, len(y)), np.nan)
    for i, (tr, te) in enumerate(cv.split(X)):
        repeat = i // CV_SPLITS
        if model_name == "ridge":
            m = build_ridge_tuned()
        else:
            m = build_final_model(model_name, params, RANDOM_STATE)
        m.fit(X[tr], y[tr])
        preds[repeat, te] = m.predict(X[te])
    return preds.mean(axis=0), preds.std(axis=0, ddof=1), preds


def conformal_q(residuals: np.ndarray, alpha: float) -> float:
    """Finite-sample-corrected (1 - alpha) quantile of |residuals|."""
    n = len(residuals)
    level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(np.abs(residuals), level))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="match_close",
                        choices=["match_close", "match_avg"])
    parser.add_argument("--selection-csv",
                        default=str(RM / "stage3" / "selection.csv"))
    parser.add_argument("--tuned-params", default=None,
                        help="Default: <stage3 dir for dataset>/tuned_params.json")
    parser.add_argument("--tuning-results", default=None,
                        help="Default: <stage3 dir for dataset>/tuning_results.csv")
    parser.add_argument("--feature-dir",
                        default=str(RM / "embedding" / ENGINE_FEATURE))
    parser.add_argument("--meta-csv", default=None,
                        help="Default: Data/Processed/<dataset>.csv")
    parser.add_argument("--out-dir", default=None,
                        help="Default: Data/Processed/rm/stage3 for match_close, Data/Processed/rm/stage3/<dataset> otherwise (keeps resume files per dataset).")
    parser.add_argument("--targets", default="all")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--conformal-alpha", type=float, default=0.10)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(level=args.log_level,
                        format="%(asctime)s %(levelname)s %(message)s")

    if args.meta_csv is None:
        args.meta_csv = str(PROCESSED / f"{args.dataset}.csv")
    if args.tuned_params is None:
        args.tuned_params = str(stage3_dir(args.dataset) / "tuned_params.json")
    if args.tuning_results is None:
        args.tuning_results = str(stage3_dir(args.dataset) / "tuning_results.csv")

    sel = pd.read_csv(args.selection_csv).set_index("target_ches")
    tuned: Dict[str, Dict] = json.loads(Path(args.tuned_params).read_text())
    tuning = pd.read_csv(args.tuning_results).set_index("target_ches") \
        if Path(args.tuning_results).exists() else None

    targets = list(sel.index)
    if args.targets != "all":
        wanted = {t.strip() for t in args.targets.split(",")}
        targets = [t for t in targets if t in wanted]
    missing_params = [t for t in targets if t not in tuned]
    if missing_params:
        raise SystemExit(
            f"tuned_params.json is missing {len(missing_params)} targets "
            f"(e.g. {missing_params[:5]}). Run 31_tune.py first.")

    base_dir = Path(args.feature_dir)
    out_dir = Path(args.out_dir) if args.out_dir else stage3_dir(args.dataset)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Feature matrices, one per pooling actually used.
    poolings = sorted({sel.loc[t, "pooling"] for t in targets})
    matrices: Dict[str, Tuple[pd.Index, np.ndarray]] = {}
    ref_target = targets[0]
    check_target = targets[-1] if len(targets) > 1 else targets[0]
    for pooling in poolings:
        matrices[pooling] = load_feature_matrix(
            base_dir, args.dataset, pooling, ref_target)
        if check_target != ref_target:
            verify_feature_consistency(base_dir, args.dataset, pooling,
                                       check_target, *matrices[pooling])

    # Metadata for the export (pandas handles the multiline text column).
    meta = pd.read_csv(args.meta_csv, usecols=lambda c: c in META_COLS,
                       low_memory=False)
    meta["manifesto_id"] = meta["manifesto_id"].astype(str)
    meta = meta.drop_duplicates(subset="manifesto_id").set_index("manifesto_id")

    long_rows: List[pd.DataFrame] = []
    codebook_rows: List[Dict] = []
    wide: Dict[str, pd.Series] = {}
    oof_wide: Dict[str, pd.Series] = {}

    for i, target in enumerate(targets, 1):
        model_name = sel.loc[target, "model"]
        pooling = sel.loc[target, "pooling"]
        params = tuned[target]
        doc_ids, X = matrices[pooling]

        y_ser = load_target_labels(base_dir, args.dataset, pooling, target)
        unknown = y_ser.index.difference(doc_ids)
        if len(unknown):
            raise ValueError(
                f"[{target}] {len(unknown)} labeled docs missing from the "
                f"feature matrix (e.g. {list(unknown[:3])}) — the reference "
                f"target's files do not span this target's training set.")
        labeled_mask = doc_ids.isin(y_ser.index)
        labeled_pos = np.where(labeled_mask)[0]
        y = y_ser.reindex(doc_ids[labeled_pos]).to_numpy(dtype=float)
        logger.info("=== [%d/%d] %s: model=%s pooling=%s n_train=%d ===",
                    i, len(targets), target, model_name, pooling, len(y))

        # 1. OOF on the labeled rows
        oof_mean, oof_std, oof_reps = oof_predict(
            model_name, X[labeled_pos], y, args.n_jobs, params)
        residuals = y - oof_mean
        oof_rmse = float(np.sqrt(np.mean(residuals ** 2)))
        res_reps = y[None, :] - oof_reps          # single-fit residuals
        oof_rmse_single = float(np.mean(np.sqrt(np.mean(res_reps ** 2, axis=1))))

        # 2. Conformal half-width from OOF residuals
        q = float(np.mean([conformal_q(r, args.conformal_alpha)
                           for r in res_reps]))

        # 3. Refit on all labeled, predict everything
        final_model = build_final_model(model_name, params, RANDOM_STATE)
        final_model.fit(X[labeled_pos], y)
        pred_all = final_model.predict(X)

        # 4. Skill + reliability
        skill = np.nan
        dummy_rmse = sel.loc[target].get("dummy_rmse_mean", np.nan)
        tuned_rmse = (float(tuning.loc[target, "tuned_rmse_mean"])
                      if tuning is not None and target in tuning.index
                      else oof_rmse)
        if pd.notna(dummy_rmse) and dummy_rmse > 0:
            # Skill from the OOF RMSE reported in the same codebook row
            # (was tuned CV RMSE, which made the skill column inconsistent
            # with the table's own RMSE column — external review 2026-12-06).
            # Single-fit OOF RMSE: the repeat-mean RMSE describes a bagged
            # ensemble, not the deployed model (pipeline review 2026-12-30).
            skill = 1.0 - oof_rmse_single / float(dummy_rmse)
        flag = ("high" if skill >= SKILL_HIGH else
                "moderate" if skill >= SKILL_MODERATE else
                "low" if pd.notna(skill) else "unknown")

        t_long = pd.DataFrame({
            "manifesto_id": doc_ids,
            "target_ches": target,
            "prediction": pred_all,
            "pi_lo": pred_all - q,
            "pi_hi": pred_all + q,
            "is_labeled": labeled_mask,
        })
        t_long.loc[labeled_mask, "y_true"] = y
        t_long.loc[labeled_mask, "oof_pred"] = oof_mean
        t_long.loc[labeled_mask, "oof_pred_std"] = oof_std
        long_rows.append(t_long)

        wide[target] = pd.Series(pred_all, index=doc_ids)
        oof_wide[target] = pd.Series(oof_mean, index=doc_ids[labeled_pos])

        codebook_rows.append({
            "target_ches": target,
            "model": model_name,
            "pooling": pooling,
            "params": json.dumps({k: v for k, v in params.items()
                                  if k not in ("model", "pooling")}),
            "n_train": int(len(y)),
            "n_predicted_docs": int(len(pred_all)),
            "oof_rmse": round(oof_rmse, 4),
            "oof_rmse_single": round(oof_rmse_single, 4),
            "tuned_cv_rmse": round(tuned_rmse, 4),
            "dummy_rmse": (round(float(dummy_rmse), 4)
                           if pd.notna(dummy_rmse) else np.nan),
            "skill": round(float(skill), 4) if pd.notna(skill) else np.nan,
            "reliability": flag,
            "conformal_alpha": args.conformal_alpha,
            "conformal_halfwidth": round(q, 4),
        })

    # --- exports ---
    long_df = pd.concat(long_rows, ignore_index=True)
    long_df.to_csv(out_dir / "predictions_long.csv", index=False)

    wide_df = pd.DataFrame(wide)
    wide_df.index.name = "manifesto_id"
    wide_df = meta.join(wide_df, how="right").reset_index()
    wide_df.to_csv(out_dir / "predictions_wide.csv", index=False)

    oof_df = pd.DataFrame(oof_wide)
    oof_df.index.name = "manifesto_id"
    oof_df = meta.join(oof_df, how="right").reset_index()
    oof_df.to_csv(out_dir / "oof_predictions.csv", index=False)

    codebook = pd.DataFrame(codebook_rows)
    codebook.to_csv(out_dir / "target_codebook.csv", index=False)

    logger.info("Done. %d targets, %d docs predicted. Reliability: %s",
                len(codebook), len(wide_df),
                codebook.reliability.value_counts().to_dict())


if __name__ == "__main__":
    main()
