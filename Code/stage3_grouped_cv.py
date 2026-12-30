"""
Party-grouped cross-validation + label-reshuffle audit (review response,
2026-12-06).

Addresses the central identification critique of the external review: the
Stage-2 protocol (plain RepeatedKFold over manifestos) lets other election
years of the SAME party sit in the training folds (205 of 324 parties have
>= 2 manifestos, covering 805/924 training documents), which is exactly the
Jankowski-Huber failure mode. This script re-runs the paper's headline
quantities under party-grouped folds, where no party ever appears in both
train and test.

Modules (--modules):
  pooled    : grouped RepeatedGroupKFold(5x5) on the pooled unit —
              (a) ridge x mean on manifestoberta AND xlm_roberta, PAIRED on
                  identical folds (fine-tuning contrast under grouped CV),
              (b) ridge x mean on xlm_roberta_xnli when its feature tree
                  exists (non-political fine-tuning control; pairs vs both),
              (c) gbrt x mean on manifestoberta for the flagship axes,
              (d) each target's SELECTED engine (selection.csv) when it is
                  not ridge x mean.
  percell   : alc_fasttext vs wiki_fasttext (mean, ridge), per-language
              cells, paired on identical grouped folds (contextualization
              contrast under grouped CV).
  reshuffle : Jankowski-Huber-style audit on manifestoberta pooled ridge:
              party-level label permutation (every doc of party A gets party
              B's mean label), evaluated under BOTH plain RepeatedKFold and
              grouped folds. Expected: plain CV retains positive skill
              (party-identity leak), grouped CV collapses to ~0.
  oof       : per-document party-grouped out-of-fold predictions on the
              pooled unit, for each target's SELECTED engine (selection.csv;
              Stage-2 default hyperparameters, as in the other modules).
              Every repeat partitions all parties once, so each document
              gets exactly 5 predictions; their mean is the OOF prediction.
              This is the baseline for the LLM reference arm. --oof-feature
              points it at another feature tree (e.g. the masked-text
              ManifestoBERTa embeddings for the comparative contamination
              probe); --oof-targets restricts the targets.

Grouping key: CHES party id (id_ches from match_close), which tracks parties
across CMP code changes; falls back to the CMP code prefix of manifesto_id
for rows without a CHES id (none among labeled docs, but kept for safety).

Outputs (per-row append + resume, like stage3_tune):
  Data/Processed/rm/stage3/grouped_cv_results.csv   one row per evaluated cell
  Data/Processed/rm/stage3/grouped_cv_pairs.csv     paired contrasts with NB tests
  Data/Processed/rm/stage3/grouped_reshuffle.csv    reshuffle audit rows
  Data/Processed/rm/stage3/grouped_oof_{feature}.csv  per-document grouped OOF (long)
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats as scistats
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import RepeatedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from paths import PROCESSED, RM, stage3_dir  # Data/Raw, Data/Processed, Data/Processed/rm

logger = logging.getLogger("grouped_cv")



CV_SPLITS = 5
CV_REPEATS = 5
RANDOM_STATE = 42
NB_RHO = 1.0 / (CV_SPLITS - 1)

BASE_ALPHAS = np.logspace(-3, 3, 13)  # Stage-2 ridge grid
FEATURE_ROOT = RM / "embedding"  # --feature-root override
FLAGSHIP = ["lrgen", "lrecon", "galtan", "eu_position", "immigrate_policy"]
MIN_PARTIES = 10   # a per-cell grouped 5-fold needs enough groups
MIN_TRAIN = 15     # Stage-2 screen


# ---------------------------------------------------------------------------
# Models (Stage-2 defaults — this is a protocol change, not a tuning change)
# ---------------------------------------------------------------------------

def build_model(name: str) -> object:
    if name == "ridge":
        return Pipeline([("scaler", StandardScaler()),
                         ("model", RidgeCV(alphas=BASE_ALPHAS))])
    if name == "gbrt":
        return GradientBoostingRegressor(
            loss="squared_error", learning_rate=0.05, n_estimators=300,
            subsample=1.0, max_depth=3, random_state=RANDOM_STATE)
    if name == "dummy":
        return DummyRegressor(strategy="mean")
    raise ValueError(name)


def nb_paired_test(d: np.ndarray) -> Tuple[float, float]:
    """One-sided NB-corrected paired t; d > 0 means first (treat) better."""
    n = len(d)
    mean_d, var_d = float(np.mean(d)), float(np.var(d, ddof=1))
    if var_d == 0.0:
        return (np.inf if mean_d > 0 else -np.inf if mean_d < 0 else 0.0,
                0.0 if mean_d > 0 else 1.0)
    t = mean_d / np.sqrt(var_d * (1.0 / n + NB_RHO))
    return t, float(scistats.t.sf(t, df=n - 1))


# ---------------------------------------------------------------------------
# Grouped folds: repeated group k-fold (sklearn has no repeated variant)
# ---------------------------------------------------------------------------

def grouped_folds(groups: np.ndarray, n_splits: int = CV_SPLITS,
                  n_repeats: int = CV_REPEATS,
                  seed: int = RANDOM_STATE) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Randomly partition unique groups into folds, repeated with reseeding.

    Mirrors RepeatedKFold's 5x5 structure but at the group (party) level, so
    no party ever has documents in both train and test of one fold.
    """
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    for _ in range(n_repeats):
        perm = rng.permutation(unique)
        for part in np.array_split(perm, n_splits):
            test_mask = np.isin(groups, part)
            folds.append((np.flatnonzero(~test_mask), np.flatnonzero(test_mask)))
    return folds


def eval_on_folds(model, X: np.ndarray, y: np.ndarray,
                  folds: List[Tuple[np.ndarray, np.ndarray]],
                  n_jobs: int) -> Dict:
    t0 = time.perf_counter()
    out = cross_validate(
        model, X, y, cv=folds,
        scoring={"neg_rmse": "neg_root_mean_squared_error", "r2": "r2"},
        n_jobs=n_jobs, error_score=np.nan)
    rmse = -out["test_neg_rmse"]
    return {"fold_rmse": rmse,
            "rmse_mean": float(np.nanmean(rmse)),
            "r2_mean": float(np.nanmean(out["test_r2"])),
            "n_failed_folds": int(np.isnan(rmse).sum()),
            "seconds": round(time.perf_counter() - t0, 1)}


# ---------------------------------------------------------------------------
# Feature assembly (returns doc ids so rows can be grouped / aligned)
# ---------------------------------------------------------------------------

def load_party_map(dataset: str) -> Dict[str, str]:
    """manifesto_id -> party group key (CHES id; CMP-prefix fallback)."""
    path = PROCESSED / f"{dataset}.csv"
    df = pd.read_csv(path, usecols=["manifesto_id", "id_ches"],
                     low_memory=False)
    out: Dict[str, str] = {}
    for mid, ches in zip(df.manifesto_id, df.id_ches):
        if pd.notna(ches):
            out[str(mid)] = f"ches_{int(ches)}"
        else:
            out[str(mid)] = f"cmp_{str(mid).split('_')[0]}"
    return out


def read_cell(stem: Path) -> Optional[pd.DataFrame]:
    x_path, y_path = Path(f"{stem}.x.csv"), Path(f"{stem}.y.csv")
    if not (x_path.exists() and y_path.exists()):
        return None
    df = pd.read_csv(x_path).merge(pd.read_csv(y_path), on="doc_id",
                                   how="inner")
    return df


def assemble_pooled(feature: str, dataset: str, chunking: str, pooling: str,
                    target: str) -> Optional[pd.DataFrame]:
    """Concatenate all languages' train rows; deterministic sorted order."""
    chunk_dir = FEATURE_ROOT / feature / dataset / chunking
    if not chunk_dir.exists():
        return None
    parts = []
    for lang_dir in sorted(p for p in chunk_dir.iterdir() if p.is_dir()):
        lang = lang_dir.name
        stem = lang_dir / pooling / f"train_data_{target}_{lang}_{pooling}"
        df = read_cell(stem)
        if df is not None:
            parts.append(df)
    if not parts:
        return None
    return pd.concat(parts, ignore_index=True)


def assemble_language(feature: str, dataset: str, method: str, lang: str,
                      target: str) -> Optional[pd.DataFrame]:
    stem = (FEATURE_ROOT / feature / dataset / lang / method
            / f"train_data_{target}_{lang}_{method}")
    return read_cell(stem)


def xy(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    cols = [c for c in df.columns if c.startswith("dim_")]
    return (df[cols].values, df["ches_target"].values,
            df["doc_id"].astype(str).values)


# ---------------------------------------------------------------------------
# Row / pair evaluation
# ---------------------------------------------------------------------------

def single_row(module: str, feature: str, model_name: str, pooling: str,
               unit: str, lang: str, target: str, dataset: str,
               df: pd.DataFrame, party_map: Dict[str, str],
               n_jobs: int) -> Optional[Dict]:
    X, y, ids = xy(df)
    groups = np.array([party_map.get(i, f"cmp_{i.split('_')[0]}")
                       for i in ids])
    n_parties = len(np.unique(groups))
    if len(y) < MIN_TRAIN or n_parties < MIN_PARTIES or len(np.unique(y)) < 2:
        return None
    folds = grouped_folds(groups)
    res = eval_on_folds(build_model(model_name), X, y, folds, n_jobs)
    dum = eval_on_folds(build_model("dummy"), X, y, folds, n_jobs)
    skill = (1.0 - res["rmse_mean"] / dum["rmse_mean"]
             if dum["rmse_mean"] > 0 else np.nan)
    return {"module": module, "feature": feature, "model": model_name,
            "pooling": pooling, "unit": unit, "language": lang,
            "target_ches": target, "dataset": dataset,
            "n_train": int(len(y)), "n_parties": int(n_parties),
            "rmse_mean": res["rmse_mean"], "r2_mean": res["r2_mean"],
            "dummy_rmse_mean": dum["rmse_mean"], "skill": skill,
            "n_failed_folds": res["n_failed_folds"],
            "fold_rmse": json.dumps([round(float(v), 6) for v in
                                     res["fold_rmse"]]),
            "seconds": res["seconds"]}


def paired_rows(contrast: str, treat: Tuple[str, pd.DataFrame],
                ctrl: Tuple[str, pd.DataFrame], model_name: str,
                pooling: str, unit: str, lang: str, target: str,
                dataset: str, party_map: Dict[str, str],
                n_jobs: int) -> Tuple[List[Dict], Optional[Dict]]:
    """Evaluate two feature sets on the intersection of their documents,
    on IDENTICAL grouped folds, and NB-test the fold-RMSE differences."""
    (f_t, df_t), (f_c, df_c) = treat, ctrl
    common = sorted(set(df_t.doc_id.astype(str))
                    & set(df_c.doc_id.astype(str)))
    if not common:
        return [], None
    df_t = df_t[df_t.doc_id.astype(str).isin(common)]
    df_c = df_c[df_c.doc_id.astype(str).isin(common)]
    df_t = df_t.sort_values("doc_id").reset_index(drop=True)
    df_c = df_c.sort_values("doc_id").reset_index(drop=True)
    X_t, y_t, ids = xy(df_t)
    X_c, y_c, _ = xy(df_c)
    if not np.allclose(y_t, y_c):
        raise ValueError(f"Label mismatch between {f_t} and {f_c} "
                         f"({target}, {lang or 'pooled'})")
    groups = np.array([party_map.get(i, f"cmp_{i.split('_')[0]}")
                       for i in ids])
    n_parties = len(np.unique(groups))
    if len(y_t) < MIN_TRAIN or n_parties < MIN_PARTIES \
            or len(np.unique(y_t)) < 2:
        return [], None
    folds = grouped_folds(groups)
    res_t = eval_on_folds(build_model(model_name), X_t, y_t, folds, n_jobs)
    res_c = eval_on_folds(build_model(model_name), X_c, y_t, folds, n_jobs)
    dum = eval_on_folds(build_model("dummy"), X_t, y_t, folds, n_jobs)

    rows = []
    for f, res in [(f_t, res_t), (f_c, res_c)]:
        skill = (1.0 - res["rmse_mean"] / dum["rmse_mean"]
                 if dum["rmse_mean"] > 0 else np.nan)
        rows.append({"module": "pair:" + contrast, "feature": f,
                     "model": model_name, "pooling": pooling, "unit": unit,
                     "language": lang, "target_ches": target,
                     "dataset": dataset, "n_train": int(len(y_t)),
                     "n_parties": int(n_parties),
                     "rmse_mean": res["rmse_mean"],
                     "r2_mean": res["r2_mean"],
                     "dummy_rmse_mean": dum["rmse_mean"], "skill": skill,
                     "n_failed_folds": res["n_failed_folds"],
                     "fold_rmse": json.dumps([round(float(v), 6) for v in
                                              res["fold_rmse"]]),
                     "seconds": res["seconds"]})
    d = res_c["fold_rmse"] - res_t["fold_rmse"]  # >0: treat better
    ok = (res_t["n_failed_folds"] == 0 and res_c["n_failed_folds"] == 0)
    t_stat, p = nb_paired_test(d) if ok else (np.nan, np.nan)
    pair = {"contrast": contrast, "treat": f_t, "ctrl": f_c,
            "model": model_name, "pooling": pooling, "unit": unit,
            "language": lang, "target_ches": target, "dataset": dataset,
            "n_train": int(len(y_t)), "n_parties": int(n_parties),
            "rmse_treat": res_t["rmse_mean"], "rmse_ctrl": res_c["rmse_mean"],
            "delta_mean": float(np.nanmean(d)),
            "delta_median": float(np.nanmedian(d)),
            "treat_wins_fold_share": float(np.nanmean(d > 0)),
            "nb_t": t_stat, "nb_p": p}
    return rows, pair


# ---------------------------------------------------------------------------
# Incremental writers with resume
# ---------------------------------------------------------------------------

def _norm(v) -> str:
    """Key normalization: NaN / None / 'nan' / '' all mean 'empty'."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    s = str(v)
    return "" if s in ("nan", "") else s


class Appender:
    def __init__(self, path: Path, key_cols: List[str]):
        self.path, self.key_cols = path, key_cols
        self.done: set = set()
        if path.exists():
            prev = pd.read_csv(path)
            self.done = {tuple(_norm(r[c]) for c in key_cols)
                         for _, r in prev.iterrows()}

    def has(self, *key) -> bool:
        return tuple(_norm(k) for k in key) in self.done

    def write(self, row: Dict) -> None:
        pd.DataFrame([row]).to_csv(self.path, mode="a", index=False,
                                   header=not self.path.exists())
        self.done.add(tuple(_norm(row[c]) for c in self.key_cols))


# ---------------------------------------------------------------------------
# Modules
# ---------------------------------------------------------------------------

def run_pooled(targets: List[str], selection: pd.DataFrame, dataset: str,
               party_map: Dict[str, str], results: Appender, pairs: Appender,
               n_jobs: int) -> None:
    have_xnli = (FEATURE_ROOT / "xlm_roberta_xnli"
                 / dataset / "fixed").exists()
    contrasts = [("finetune_grouped", "manifestoberta", "xlm_roberta")]
    if have_xnli:
        contrasts += [("cmp_specific_grouped", "manifestoberta",
                       "xlm_roberta_xnli"),
                      ("generic_ft_grouped", "xlm_roberta_xnli",
                       "xlm_roberta")]
    else:
        logger.info("xlm_roberta_xnli features absent — running the "
                    "mb-vs-xlm contrast only (rerun after the GPU job).")
    for target in targets:
        cache: Dict[str, Optional[pd.DataFrame]] = {}

        def get(feature: str) -> Optional[pd.DataFrame]:
            if feature not in cache:
                cache[feature] = assemble_pooled(feature, dataset, "fixed",
                                                 "mean", target)
            return cache[feature]

        for contrast, f_t, f_c in contrasts:
            if pairs.has(contrast, target, ""):
                continue
            df_t, df_c = get(f_t), get(f_c)
            if df_t is None or df_c is None:
                logger.warning("[%s] missing features for %s/%s", target,
                               f_t, f_c)
                continue
            rows, pair = paired_rows(contrast, (f_t, df_t), (f_c, df_c),
                                     "ridge", "mean", "pooled", "", target,
                                     dataset, party_map, n_jobs)
            for r in rows:
                results.write(r)
            if pair:
                pairs.write(pair)
                logger.info("[%s] %s: treat %.4f vs ctrl %.4f (p=%.4g)",
                            target, contrast, pair["rmse_treat"],
                            pair["rmse_ctrl"], pair["nb_p"])

        # gbrt on flagship axes (grouped analogue of Table 3's gbrt column)
        if target in FLAGSHIP and not results.has(
                "pooled_single", "manifestoberta", "gbrt", "mean", "",
                target):
            df = get("manifestoberta")
            if df is not None:
                row = single_row("pooled_single", "manifestoberta", "gbrt",
                                 "mean", "pooled", "", target, dataset, df,
                                 party_map, n_jobs)
                if row:
                    results.write(row)

        # selected engine where it differs from ridge x mean
        sel = selection[selection.target_ches == target]
        if len(sel):
            model_s = str(sel.model.iloc[0])
            pool_s = str(sel.pooling.iloc[0])
            if (model_s, pool_s) != ("ridge", "mean") and not results.has(
                    "pooled_selected", "manifestoberta", model_s, pool_s,
                    "", target):
                df = assemble_pooled("manifestoberta", dataset, "fixed",
                                     pool_s, target)
                if df is not None:
                    row = single_row("pooled_selected", "manifestoberta",
                                     model_s, pool_s, "pooled", "", target,
                                     dataset, df, party_map, n_jobs)
                    if row:
                        results.write(row)


def run_percell(targets: List[str], dataset: str,
                party_map: Dict[str, str], results: Appender,
                pairs: Appender, n_jobs: int) -> None:
    alc_root = FEATURE_ROOT / "alc_fasttext" / dataset
    if not alc_root.exists():
        logger.warning("alc_fasttext features absent — skipping percell")
        return
    langs = sorted(p.name for p in alc_root.iterdir() if p.is_dir())
    for lang in langs:
        for target in targets:
            if pairs.has("contextualization_grouped", target, lang):
                continue
            df_t = assemble_language("alc_fasttext", dataset, "mean", lang,
                                     target)
            df_c = assemble_language("wiki_fasttext", dataset, "mean", lang,
                                     target)
            if df_t is None or df_c is None:
                continue
            rows, pair = paired_rows(
                "contextualization_grouped", ("alc_fasttext", df_t),
                ("wiki_fasttext", df_c), "ridge", "mean", "language", lang,
                target, dataset, party_map, n_jobs)
            for r in rows:
                results.write(r)
            if pair:
                pairs.write(pair)


def run_reshuffle(targets: List[str], dataset: str,
                  party_map: Dict[str, str], out: Appender, n_perms: int,
                  n_jobs: int) -> None:
    for target in targets:
        df = assemble_pooled("manifestoberta", dataset, "fixed", "mean",
                             target)
        if df is None:
            continue
        X, y, ids = xy(df)
        groups = np.array([party_map.get(i, f"cmp_{i.split('_')[0]}")
                           for i in ids])
        unique = np.unique(groups)
        if len(y) < MIN_TRAIN or len(unique) < MIN_PARTIES:
            continue
        party_mean = {g: float(np.mean(y[groups == g])) for g in unique}
        for cv_type in ("plain", "grouped"):
            if out.has(target, cv_type):
                continue
            skills, r2s = [], []
            for perm in range(n_perms):
                rng = np.random.default_rng(1000 + perm)
                donor = dict(zip(unique, rng.permutation(unique)))
                y_sh = np.array([party_mean[donor[g]] for g in groups])
                if len(np.unique(y_sh)) < 2:
                    continue
                if cv_type == "plain":
                    folds = list(RepeatedKFold(
                        n_splits=CV_SPLITS, n_repeats=CV_REPEATS,
                        random_state=RANDOM_STATE + perm).split(X))
                else:
                    folds = grouped_folds(groups,
                                          seed=RANDOM_STATE + perm)
                res = eval_on_folds(build_model("ridge"), X, y_sh, folds,
                                    n_jobs)
                dum = eval_on_folds(build_model("dummy"), X, y_sh, folds,
                                    n_jobs)
                if dum["rmse_mean"] > 0:
                    skills.append(1.0 - res["rmse_mean"] / dum["rmse_mean"])
                    r2s.append(res["r2_mean"])
            if not skills:
                continue
            out.write({"target_ches": target, "cv_type": cv_type,
                       "n_perms": len(skills),
                       "n_train": int(len(y)),
                       "n_parties": int(len(unique)),
                       "mean_skill": float(np.mean(skills)),
                       "sd_skill": float(np.std(skills, ddof=1))
                       if len(skills) > 1 else np.nan,
                       "mean_r2": float(np.mean(r2s))})
            logger.info("[%s] reshuffle %s: mean skill %.4f over %d perms",
                        target, cv_type, float(np.mean(skills)),
                        len(skills))


def _fit_predict(model_name: str, X: np.ndarray, y: np.ndarray,
                 tr: np.ndarray, te: np.ndarray) -> np.ndarray:
    m = build_model(model_name)
    m.fit(X[tr], y[tr])
    return m.predict(X[te])


def run_oof(targets: List[str], selection: pd.DataFrame, dataset: str,
            party_map: Dict[str, str], out_path: Path, feature: str,
            n_jobs: int) -> None:
    from joblib import Parallel, delayed

    done: set = set()
    if out_path.exists():
        cols = pd.read_csv(out_path, nrows=0).columns
        if "oof_pred_r1" not in cols:
            raise SystemExit(f"{out_path} predates the per-repeat columns "
                             "(oof_pred_r1..r5); move it aside and rerun.")
        done = set(pd.read_csv(out_path, usecols=["target_ches"])
                   .target_ches.unique())
    for target in targets:
        if target in done:
            continue
        sel = selection[selection.target_ches == target]
        model_s = str(sel.model.iloc[0]) if len(sel) else "ridge"
        pool_s = str(sel.pooling.iloc[0]) if len(sel) else "mean"
        df = assemble_pooled(feature, dataset, "fixed", pool_s, target)
        if df is None:
            logger.warning("[%s] no %s/%s features — skipped", target,
                           feature, pool_s)
            continue
        df = df.sort_values("doc_id").reset_index(drop=True)
        X, y, ids = xy(df)
        groups = np.array([party_map.get(i, f"cmp_{i.split('_')[0]}")
                           for i in ids])
        if len(y) < MIN_TRAIN or len(np.unique(groups)) < MIN_PARTIES \
                or len(np.unique(y)) < 2:
            continue
        folds = grouped_folds(groups)
        preds = Parallel(n_jobs=n_jobs)(
            delayed(_fit_predict)(model_s, X, y, tr, te) for tr, te in folds)
        P = np.full((CV_REPEATS, len(y)), np.nan)
        for k, ((_, te), p) in enumerate(zip(folds, preds)):
            P[k // CV_SPLITS, te] = p
        if np.isnan(P).any():
            raise RuntimeError(f"[{target}] a document missed a repeat")
        oof = P.mean(axis=0)
        rmse = float(np.sqrt(np.mean((oof - y) ** 2)))
        # Per-repeat predictions too: oof_pred (the repeat mean) is a bagged
        # ensemble and scores better than a single fit; consumers that need
        # single-fit residuals (conformal, held-out correlations) use these
        # (pipeline review 2026-12-30).
        out_df = pd.DataFrame({
            "manifesto_id": ids, "party_group": groups,
            "target_ches": target, "feature": feature, "model": model_s,
            "pooling": pool_s, "y": y, "oof_pred": oof,
            "oof_sd": P.std(axis=0, ddof=1),
        })
        for r in range(CV_REPEATS):
            out_df[f"oof_pred_r{r + 1}"] = P[r]
        out_df.to_csv(out_path, mode="a", index=False,
                  header=not out_path.exists())
        logger.info("[%s] grouped OOF %s x %s: n=%d, RMSE %.4f", target,
                    model_s, pool_s, len(y), rmse)


# ---------------------------------------------------------------------------

def main() -> None:
    global FEATURE_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="match_close",
                        choices=["match_close", "match_avg"])
    parser.add_argument("--modules", default="pooled,percell,reshuffle")
    parser.add_argument("--targets", default="all")
    parser.add_argument("--selection-csv",
                        default=str(RM / "stage3"
                                    / "selection.csv"))
    parser.add_argument("--out-dir", default=None,
                        help="Default: Data/Processed/rm/stage3 for match_close, Data/Processed/rm/stage3/<dataset> otherwise (keeps resume files per dataset).")
    parser.add_argument("--n-perms", type=int, default=10)
    parser.add_argument("--feature-root",
                        default=str(FEATURE_ROOT),
                        help="Root of the embedding feature trees "
                             "(override for smoke tests).")
    parser.add_argument("--oof-feature", default="manifestoberta",
                        help="Feature tree for the oof module.")
    parser.add_argument("--oof-targets", default="all",
                        help="Comma list of targets for the oof module.")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(level=args.log_level,
                        format="%(asctime)s %(levelname)s %(message)s")

    FEATURE_ROOT = Path(args.feature_root)

    selection = pd.read_csv(args.selection_csv)
    all_targets = sorted(selection.target_ches.dropna().unique())
    targets = (all_targets if args.targets == "all"
               else [t.strip() for t in args.targets.split(",")])

    party_map = load_party_map(args.dataset)
    out_dir = Path(args.out_dir) if args.out_dir else stage3_dir(args.dataset)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = Appender(out_dir / "grouped_cv_results.csv",
                       ["module", "feature", "model", "pooling", "language",
                        "target_ches"])
    pairs = Appender(out_dir / "grouped_cv_pairs.csv",
                     ["contrast", "target_ches", "language"])
    reshuffle = Appender(out_dir / "grouped_reshuffle.csv",
                         ["target_ches", "cv_type"])

    modules = {m.strip() for m in args.modules.split(",")}
    if "pooled" in modules:
        run_pooled(targets, selection, args.dataset, party_map, results,
                   pairs, args.n_jobs)
    if "percell" in modules:
        run_percell(targets, args.dataset, party_map, results, pairs,
                    args.n_jobs)
    if "reshuffle" in modules:
        run_reshuffle(targets, args.dataset, party_map, reshuffle,
                      args.n_perms, args.n_jobs)
    if "oof" in modules:
        oof_targets = (targets if args.oof_targets == "all"
                       else [t.strip() for t in args.oof_targets.split(",")])
        run_oof(oof_targets, selection, args.dataset, party_map,
                out_dir / f"grouped_oof_{args.oof_feature}.csv",
                args.oof_feature, args.n_jobs)
    logger.info("Done.")


if __name__ == "__main__":
    main()
