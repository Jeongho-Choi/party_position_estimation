"""
Stage 3, step 4 — validation module (design 2026-07-28, CLAUDE.md part 25).

Three validation designs for the final engine (manifestoberta x pooled x
fixed, per-target winner from Data/Processed/rm/stage3/selection.csv, tuning procedure
re-run inside every fit, as in stage3_final.py):

(a) loco — leave-one-country-out within the labeled data: for each target
    and each country with labeled documents, train on every other country
    and predict the held-out one. Tests the cross-country transfer that the
    coverage-extension claim rests on. Reports per-(target, country) RMSE /
    MAE / mean error (country-level bias), and a per-target summary pooling
    all held-out predictions, with the random-CV RMSE alongside (the
    LOCO-vs-CV gap is the headline number).

(b) temporal — temporal holdout: train on electionyear <= TRAIN_END (2014),
    predict electionyear >= TEST_START (2017). Tests forward extrapolation
    (the historical back-casting claim is the mirror image).

(c) external — correlations with external expert benchmarks (V-Party,
    Global Party Survey). The hard part is party matching, which is hand
    work; this module consumes a prepared link file and only computes:
      Data/Processed/benchmark_links.csv with columns
        manifesto_id, target_ches, benchmark_name, benchmark_value
        [, group]  (optional free label, e.g. "ches_country"/"non_ches")
    Correlations (Pearson + Spearman) of the Stage-3 predictions
    (Data/Processed/rm/stage3/predictions_long.csv) with each benchmark are reported
    overall and per group. Skipped with a warning if the file is absent.

Run on Argon ((a)/(b) need the feature tree; (c) only needs the exports):
  python Code/stage3_validate.py --modules loco,temporal,external

Outputs under Data/Processed/rm/stage3/validation/:
  loco_results.csv, loco_summary.csv, temporal_results.csv,
  external_correlations.csv
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from stage3_final import load_feature_matrix, load_target_labels
from stage3_tune import build_gbrt_tuned, build_ridge_tuned
from paths import PROCESSED, RM  # Data/Raw, Data/Processed, Data/Processed/rm

logger = logging.getLogger("stage3_validate")

PROJECT_DIR = Path(__file__).resolve().parent.parent


def stage3_dir(dataset: str) -> Path:
    """Default Stage-3 output dir. match_close keeps the historical Data/Processed/rm/stage3;
    other datasets get Data/Processed/rm/stage3/<dataset> so resume keys (target only) and
    tuned_params.json never mix datasets."""
    base = RM / "stage3"
    return base if dataset == "match_close" else base / dataset


ENGINE_FEATURE = "manifestoberta"
RANDOM_STATE = 42

MIN_TRAIN = 15          # same screen as Stage 2
TRAIN_END = 2014        # temporal holdout: train <= this
TEST_START = 2017       # temporal holdout: test >= this


def build_procedure(model_name: str, n_jobs: int):
    """The tuning procedure, re-run per fit (see stage3_final rationale)."""
    if model_name == "ridge":
        return build_ridge_tuned()
    if model_name == "gbrt":
        return build_gbrt_tuned(RANDOM_STATE, inner_n_jobs=n_jobs)
    raise ValueError(f"Unsupported model: {model_name}")


def metrics(y: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    err = y - pred
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "mean_error": float(np.mean(err)),  # signed: country/period bias
    }


def pooled_r2(y: np.ndarray, pred: np.ndarray) -> float:
    sst = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - float(np.sum((y - pred) ** 2)) / sst if sst > 0 else np.nan


def load_doc_meta(meta_csv: Path) -> pd.DataFrame:
    meta = pd.read_csv(
        meta_csv, usecols=["manifesto_id", "countryname", "electionyear"],
        low_memory=False)
    meta["manifesto_id"] = meta["manifesto_id"].astype(str)
    return meta.drop_duplicates(subset="manifesto_id").set_index("manifesto_id")


def assemble_target(base_dir: Path, dataset: str, pooling: str, target: str,
                    matrices: Dict[str, Tuple[pd.Index, np.ndarray]],
                    meta: pd.DataFrame
                    ) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Labeled X, y, and per-doc metadata rows for one target."""
    doc_ids, X = matrices[pooling]
    y_ser = load_target_labels(base_dir, dataset, pooling, target)
    unknown = y_ser.index.difference(doc_ids)
    if len(unknown):
        raise ValueError(
            f"[{target}] {len(unknown)} labeled docs missing from the "
            f"feature matrix (e.g. {list(unknown[:3])}) — the matrix does "
            f"not span this target's training set.")
    labeled_pos = np.where(doc_ids.isin(y_ser.index))[0]
    ids = doc_ids[labeled_pos]
    y = y_ser.reindex(ids).to_numpy(dtype=float)
    doc_meta = meta.reindex(ids)
    if doc_meta.countryname.isna().any():
        missing = ids[doc_meta.countryname.isna()][:3]
        raise ValueError(f"[{target}] labeled docs missing from metadata, "
                         f"e.g. {list(missing)}")
    return X[labeled_pos], y, doc_meta.reset_index()


# ---------------------------------------------------------------------------
# (a) Leave-one-country-out
# ---------------------------------------------------------------------------

def run_loco(targets: List[str], sel: pd.DataFrame, base_dir: Path,
             dataset: str, matrices: Dict, meta: pd.DataFrame,
             tuning: pd.DataFrame | None, out_dir: Path, n_jobs: int) -> None:
    results_csv = out_dir / "loco_results.csv"
    done: set = set()
    if results_csv.exists():
        done = set(pd.read_csv(results_csv).target_ches)
        logger.info("LOCO resume: %d targets already done", len(done))

    for i, target in enumerate(targets, 1):
        if target in done:
            continue
        model_name = sel.loc[target, "model"]
        pooling = sel.loc[target, "pooling"]
        X, y, doc_meta = assemble_target(base_dir, dataset, pooling, target,
                                         matrices, meta)
        countries = doc_meta.countryname.to_numpy()
        logger.info("=== LOCO [%d/%d] %s (%s, n=%d, %d countries) ===",
                    i, len(targets), target, model_name, len(y),
                    len(np.unique(countries)))
        rows = []
        for country in sorted(np.unique(countries)):
            te = countries == country
            tr = ~te
            if tr.sum() < MIN_TRAIN:
                continue
            m = build_procedure(model_name, n_jobs)
            m.fit(X[tr], y[tr])
            pred = m.predict(X[te])
            rows.append({
                "target_ches": target, "model": model_name,
                "country": country,
                "n_test": int(te.sum()), "n_train": int(tr.sum()),
                **metrics(y[te], pred),
                "y_test_mean": float(y[te].mean()),
                "pred_mean": float(pred.mean()),
                "_pred": pred, "_y": y[te],
            })
        if not rows:
            continue
        res = pd.DataFrame(rows)
        all_pred = np.concatenate(res.pop("_pred").to_list())
        all_y = np.concatenate(res.pop("_y").to_list())
        res.to_csv(results_csv, mode="a", index=False,
                   header=not results_csv.exists())

        cv_rmse = (float(tuning.loc[target, "tuned_rmse_mean"])
                   if tuning is not None and target in tuning.index else np.nan)
        summ = {
            "target_ches": target, "model": model_name, "pooling": pooling,
            "n_countries": len(res), "n_held_out_docs": int(len(all_y)),
            "loco_rmse": metrics(all_y, all_pred)["rmse"],
            "loco_mae": metrics(all_y, all_pred)["mae"],
            "loco_r2": pooled_r2(all_y, all_pred),
            "cv_rmse": cv_rmse,
            "loco_vs_cv_rmse_ratio": (metrics(all_y, all_pred)["rmse"] / cv_rmse
                                      if np.isfinite(cv_rmse) and cv_rmse > 0
                                      else np.nan),
        }
        summary_csv = out_dir / "loco_summary.csv"
        pd.DataFrame([summ]).to_csv(summary_csv, mode="a", index=False,
                                    header=not summary_csv.exists())
        logger.info("[%s] LOCO RMSE %.4f (CV %.4f, ratio %.3f)",
                    target, summ["loco_rmse"], cv_rmse,
                    summ["loco_vs_cv_rmse_ratio"])


# ---------------------------------------------------------------------------
# (b) Temporal holdout
# ---------------------------------------------------------------------------

def run_temporal(targets: List[str], sel: pd.DataFrame, base_dir: Path,
                 dataset: str, matrices: Dict, meta: pd.DataFrame,
                 out_dir: Path, n_jobs: int, train_end: int,
                 test_start: int) -> None:
    results_csv = out_dir / "temporal_results.csv"
    done: set = set()
    if results_csv.exists():
        done = set(pd.read_csv(results_csv).target_ches)
        logger.info("Temporal resume: %d targets already done", len(done))

    for i, target in enumerate(targets, 1):
        if target in done:
            continue
        model_name = sel.loc[target, "model"]
        pooling = sel.loc[target, "pooling"]
        X, y, doc_meta = assemble_target(base_dir, dataset, pooling, target,
                                         matrices, meta)
        years = pd.to_numeric(doc_meta.electionyear, errors="coerce").to_numpy()
        tr = years <= train_end
        te = years >= test_start
        row = {
            "target_ches": target, "model": model_name, "pooling": pooling,
            "train_end": train_end, "test_start": test_start,
            "n_train": int(tr.sum()), "n_test": int(te.sum()),
        }
        # Fixed schema: skip rows carry the metric columns as NaN so the
        # appended CSV never goes ragged (a skip row written first used to
        # freeze an 8-column header under 13-column evaluated rows).
        for c in ("rmse", "mae", "mean_error", "r2", "y_test_std"):
            row[c] = np.nan
        if tr.sum() < MIN_TRAIN or te.sum() == 0:
            row["skip_reason"] = ("too_few_train" if tr.sum() < MIN_TRAIN
                                  else "no_test_docs")
            logger.info("[%s] temporal skipped: %s", target, row["skip_reason"])
        else:
            m = build_procedure(model_name, n_jobs)
            m.fit(X[tr], y[tr])
            pred = m.predict(X[te])
            row.update(metrics(y[te], pred))
            row["r2"] = pooled_r2(y[te], pred)
            row["y_test_std"] = float(y[te].std())
            row["skip_reason"] = None
            logger.info("=== temporal [%d/%d] %s: RMSE %.4f R2 %.4f "
                        "(train %d, test %d)", i, len(targets), target,
                        row["rmse"], row["r2"], tr.sum(), te.sum())
        pd.DataFrame([row]).to_csv(results_csv, mode="a", index=False,
                                   header=not results_csv.exists())


# ---------------------------------------------------------------------------
# (c) External benchmark correlations
# ---------------------------------------------------------------------------

def run_external(out_dir: Path, predictions_csv: Path,
                 links_csv: Path) -> None:
    if not links_csv.exists():
        logger.warning(
            "External module skipped: %s not found. Prepare it by hand "
            "(columns: manifesto_id, target_ches, benchmark_name, "
            "benchmark_value[, group]) from V-Party / Global Party Survey "
            "via the PartyFacts crosswalk.", links_csv)
        return
    if not predictions_csv.exists():
        logger.warning("External module skipped: %s not found "
                       "(run stage3_final.py first).", predictions_csv)
        return
    links = pd.read_csv(links_csv)
    links["manifesto_id"] = links["manifesto_id"].astype(str)
    preds = pd.read_csv(predictions_csv,
                        usecols=["manifesto_id", "target_ches", "prediction",
                                 "is_labeled"])
    preds["manifesto_id"] = preds["manifesto_id"].astype(str)
    df = links.merge(preds, on=["manifesto_id", "target_ches"], how="inner")
    unmatched = len(links) - len(df)
    if unmatched:
        logger.warning("External: %d/%d link rows had no prediction",
                       unmatched, len(links))
    if "group" not in df.columns:
        df["group"] = "all"
    rows = []
    group_keys = ["benchmark_name", "target_ches", "group"]
    for keys, g in df.groupby(group_keys):
        if len(g) < 3:
            continue
        rows.append({
            **dict(zip(group_keys, keys)),
            "n": len(g),
            "n_unlabeled_docs": int((~g.is_labeled).sum()),
            "pearson": float(g.prediction.corr(g.benchmark_value)),
            "spearman": float(g.prediction.corr(g.benchmark_value,
                                                method="spearman")),
        })
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "external_correlations.csv", index=False)
    logger.info("External correlations written (%d rows)", len(out))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modules", default="loco,temporal,external",
                        help="Comma-separated subset of loco,temporal,external")
    parser.add_argument("--dataset", default="match_close",
                        choices=["match_close", "match_avg"])
    parser.add_argument("--selection-csv",
                        default=str(RM / "stage3" / "selection.csv"))
    parser.add_argument("--tuning-results", default=None,
                        help="Default: <stage3 dir for dataset>/tuning_results.csv")
    parser.add_argument("--feature-dir",
                        default=str(RM / "embedding" / ENGINE_FEATURE))
    parser.add_argument("--meta-csv", default=None,
                        help="Default: Data/Processed/<dataset>.csv")
    parser.add_argument("--predictions-csv", default=None,
                        help="Default: <stage3 dir for dataset>/predictions_long.csv")
    parser.add_argument("--external-links",
                        default=str(PROCESSED / "benchmark_links.csv"))
    parser.add_argument("--out-dir", default=None,
                        help="Default: <stage3 dir for dataset>/validation")
    parser.add_argument("--targets", default="all")
    parser.add_argument("--train-end", type=int, default=TRAIN_END)
    parser.add_argument("--test-start", type=int, default=TEST_START)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(level=args.log_level,
                        format="%(asctime)s %(levelname)s %(message)s")
    modules = {m.strip() for m in args.modules.split(",")}
    bad = modules - {"loco", "temporal", "external"}
    if bad:
        raise SystemExit(f"Unknown modules: {sorted(bad)}")

    s3 = stage3_dir(args.dataset)
    out_dir = Path(args.out_dir) if args.out_dir else s3 / "validation"
    if args.tuning_results is None:
        args.tuning_results = str(s3 / "tuning_results.csv")
    if args.predictions_csv is None:
        args.predictions_csv = str(s3 / "predictions_long.csv")
    if args.meta_csv is None:
        args.meta_csv = str(PROCESSED / f"{args.dataset}.csv")
    out_dir.mkdir(parents=True, exist_ok=True)

    if "external" in modules:
        run_external(out_dir, Path(args.predictions_csv),
                     Path(args.external_links))
        modules.discard("external")
        if not modules:
            return

    sel = pd.read_csv(args.selection_csv).set_index("target_ches")
    sel = sel[sel.model.notna()]
    targets = list(sel.index)
    if args.targets != "all":
        wanted = {t.strip() for t in args.targets.split(",")}
        targets = [t for t in targets if t in wanted]

    tuning = (pd.read_csv(args.tuning_results).set_index("target_ches")
              if Path(args.tuning_results).exists() else None)

    base_dir = Path(args.feature_dir)
    meta = load_doc_meta(Path(args.meta_csv))
    poolings = sorted({sel.loc[t, "pooling"] for t in targets})
    matrices = {p: load_feature_matrix(base_dir, args.dataset, p, targets[0])
                for p in poolings}

    if "loco" in modules:
        run_loco(targets, sel, base_dir, args.dataset, matrices, meta,
                 tuning, out_dir, args.n_jobs)
    if "temporal" in modules:
        run_temporal(targets, sel, base_dir, args.dataset, matrices, meta,
                     out_dir, args.n_jobs, args.train_end, args.test_start)
    logger.info("Validation done. Outputs under %s", out_dir)


if __name__ == "__main__":
    main()
