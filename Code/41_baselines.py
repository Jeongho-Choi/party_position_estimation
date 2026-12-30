"""
Baselines for the headline results, under the SAME party-grouped 5x5 folds
(seed 42) as 34_grouped_cv.py (review item B1, 2026-12-30).

Question: how much of ManifestoBERTa's out-of-party accuracy could a reader
get from party family or from the CMP's own hand coding, and does the text
track change within a party?

Methods (all fitted inside each training fold only):
  mean              training-fold mean (skill baseline)
  parfam            CMP party-family lookup (fold mean per CMP `parfam`;
                    unseen family -> fold mean). CMP-coded, independent of CHES.
  parfam_country    family x country lookup; fallback family -> fold mean
  rile              RILE index, linearly calibrated (ridge on rile)
  cmp_shares        56 CMP category shares + rile, ridge (should reproduce
                    cmp_combo_results.csv "cmp" rows exactly: fold check)
  mb                ManifestoBERTa (ridge, from cmp_combo_results.csv; OOF
                    predictions from grouped_oof_manifestoberta.csv)
  mb_cmp            ManifestoBERTa + CMP shares as features (cmp_combo rows)
  cmp_shares+parfam CMP shares + rile + family one-hot in ONE ridge (no
                    stacking, no leakage)
  mb_oof+parfam     STACKED: MB grouped-OOF prediction + family one-hot,
                    ridge. Approximation of "MB + family" because the MB
                    embeddings live on Argon. Caveat (code review 2026-12-30):
                    a training row's OOF value came from models whose training
                    data included the outer test fold, so the level-1 fit is
                    not strictly nested. Checked with CMP shares as the
                    level-0 model: nested vs this construction differ by
                    0.004-0.006 RMSE on the flagship axes, and the nested
                    version is the better one, so no optimistic bias was
                    found. A fully nested MB version needs the embeddings
                    (Argon).

Outputs (Data/Processed/rm/stage3/):
  baselines_results.csv       one row per target x method (fold metrics)
  baselines_pairs.csv         each method vs mb: NB-corrected paired test
  baselines_oof.csv           per-document OOF predictions (repeat-averaged)
  baselines_correlations.csv  pooled / within-country / within-election /
                              within-party correlations of OOF predictions

Run from the project root:  python Code/41_baselines.py
"""
from __future__ import annotations

import importlib
import json
import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

gcv = importlib.import_module("34_grouped_cv")  # numbered module: no plain import
from paths import RAW, RM

OUT = RM / "stage3"
OOF_MB = OUT / "grouped_oof_manifestoberta.csv"
COMBO = OUT / "cmp_combo_results.csv"
N_JOBS = -1


class LookupRegressor(BaseEstimator, RegressorMixin):
    """Fold mean per category key, with hierarchical fallback.

    X columns are category keys from most to least specific; a test row uses
    the first key seen in training, else the training mean.
    """

    def fit(self, X, y):
        X = np.asarray(X, dtype=object)
        y = np.asarray(y, dtype=float)
        self.global_ = float(y.mean())
        self.tables_ = []
        for j in range(X.shape[1]):
            s = pd.Series(y).groupby(X[:, j]).mean()
            self.tables_.append(s.to_dict())
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=object)
        out = np.full(len(X), self.global_)
        done = np.zeros(len(X), dtype=bool)
        for j, table in enumerate(self.tables_):
            vals = np.array([table.get(k, np.nan) for k in X[:, j]], dtype=float)
            take = ~done & ~np.isnan(vals)
            out[take] = vals[take]
            done |= take
        return out


def ridge() -> Pipeline:
    return Pipeline([("scaler", StandardScaler()),
                     ("model", RidgeCV(alphas=gcv.BASE_ALPHAS))])


def stacked(n_num: int = 1) -> Pipeline:
    # first n_num columns numeric, last column = parfam (category)
    pre = ColumnTransformer([
        ("num", StandardScaler(), list(range(n_num))),
        ("fam", OneHotEncoder(handle_unknown="ignore"), [n_num]),
    ])
    return Pipeline([("pre", pre), ("model", RidgeCV(alphas=gcv.BASE_ALPHAS))])


def load_cmp() -> pd.DataFrame:
    mp = pd.read_csv(RAW / "MPDataset_MPDS2025a.csv", low_memory=False)
    mp["doc_id"] = (mp["party"].astype(int).astype(str) + "_"
                    + mp["date"].astype(int).astype(str))
    cats = [c for c in mp.columns if re.fullmatch(r"per\d{3}", c)]
    keep = ["doc_id", "parfam", "countryname", "date", "rile"] + cats
    out = mp[keep].copy()
    out["parfam"] = out["parfam"].astype("Int64").astype(str)
    out["fam_country"] = out["parfam"] + "|" + out["countryname"].astype(str)
    out["election"] = out["countryname"].astype(str) + "|" + out["date"].astype(str)
    return out, cats


def oof_predict(model, X, y, folds):
    """Repeat-averaged out-of-fold predictions over the 5x5 grouped folds."""
    n_rep = gcv.CV_REPEATS
    per = len(folds) // n_rep
    preds = np.zeros((n_rep, len(y)))
    for r in range(n_rep):
        for tr, te in folds[r * per:(r + 1) * per]:
            preds[r, te] = clone(model).fit(X[tr], y[tr]).predict(X[te])
    return preds.mean(axis=0)


def corr(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def within(df: pd.DataFrame, key: str, col: str, min_size: int = 2) -> float:
    d = df[df.groupby(key)[key].transform("size") >= min_size]
    if d.empty:
        return np.nan
    yd = d["y"] - d.groupby(key)["y"].transform("mean")
    pd_ = d[col] - d.groupby(key)[col].transform("mean")
    return corr(yd, pd_)


def main() -> None:
    cmp, cats = load_cmp()
    mb = pd.read_csv(OOF_MB)
    combo = pd.read_csv(COMBO)
    party_map = gcv.load_party_map("match_close")

    res_rows, pair_rows, oof_rows, corr_rows = [], [], [], []
    for target, t in mb.groupby("target_ches", sort=True):
        t = t.copy()
        t["doc_id"] = t["manifesto_id"].astype(str)
        d = t.merge(cmp, on="doc_id", how="left")
        if d["parfam"].isna().any() or d[cats].isna().any().any():
            raise SystemExit(f"{target}: documents without CMP coding")
        groups = np.array([party_map[m] for m in d["doc_id"]])
        if not np.array_equal(groups, d["party_group"].astype(str).values):
            raise SystemExit(f"{target}: party groups differ from the OOF file")
        y = d["y"].to_numpy(float)
        folds = gcv.grouped_folds(groups)

        feats = {
            "mean": (gcv.build_model("dummy"), np.zeros((len(d), 1))),
            "parfam": (LookupRegressor(), d[["parfam"]].to_numpy(object)),
            "parfam_country": (LookupRegressor(),
                               d[["fam_country", "parfam"]].to_numpy(object)),
            "rile": (ridge(), d[["rile"]].to_numpy(float)),
            "cmp_shares": (ridge(), d[cats + ["rile"]].to_numpy(float)),
            "cmp_shares+parfam": (stacked(len(cats) + 1),
                                  np.column_stack([d[cats + ["rile"]].to_numpy(object),
                                                   d["parfam"].to_numpy(object)])),
            "mb_oof+parfam": (stacked(),
                              np.column_stack([d["oof_pred"].to_numpy(float),
                                               d["parfam"].to_numpy(object)])),
        }
        fold_rmse = {}
        for name, (model, X) in feats.items():
            ev = gcv.eval_on_folds(model, X, y, folds, N_JOBS)
            fold_rmse[name] = ev["fold_rmse"]
            res_rows.append({"target_ches": target, "method": name,
                             "n_docs": len(y), "n_parties": len(set(groups)),
                             "rmse_mean": ev["rmse_mean"], "r2_mean": ev["r2_mean"],
                             "fold_rmse": json.dumps([round(v, 6) for v in ev["fold_rmse"]])})
            d[f"oof_{name}"] = oof_predict(model, X, y, folds)

        # ManifestoBERTa rows from cmp_combo (same folds, ridge, mean pooling)
        for feat, name in [("manifestoberta", "mb"), ("manifestoberta+cmp", "mb_cmp")]:
            r = combo[(combo.target_ches == target) & (combo.feature == feat)]
            if len(r) != 1:
                raise SystemExit(f"{target}: expected one {feat} row in cmp_combo")
            r = r.iloc[0]
            if int(r.n_train) != len(y):
                raise SystemExit(f"{target}: cmp_combo n={r.n_train} vs {len(y)}")
            fr = np.array(json.loads(r.fold_rmse), dtype=float)
            fold_rmse[name] = fr
            res_rows.append({"target_ches": target, "method": name,
                             "n_docs": len(y), "n_parties": len(set(groups)),
                             "rmse_mean": float(r.rmse_mean), "r2_mean": float(r.r2_mean),
                             "fold_rmse": r.fold_rmse})
        # fold-identity check: our cmp_shares must reproduce cmp_combo "cmp"
        chk = combo[(combo.target_ches == target) & (combo.feature == "cmp")].iloc[0]
        if not np.allclose(fold_rmse["cmp_shares"],
                           np.array(json.loads(chk.fold_rmse)), atol=1e-5):
            raise SystemExit(f"{target}: cmp_shares does not reproduce cmp_combo "
                             "(fold mismatch)")

        for name in fold_rmse:
            if name == "mb":
                continue
            diff = fold_rmse[name] - fold_rmse["mb"]  # > 0: MB better
            tstat, p = gcv.nb_paired_test(diff)
            pair_rows.append({"target_ches": target, "method": name,
                              "mean_rmse_gain_mb": float(diff.mean()),
                              "t_mb_better": tstat, "p_mb_better": p,
                              "p_method_better": float(1 - p) if np.isfinite(p) else np.nan})

        d["oof_mb"] = d["oof_pred"]
        cols = ["mean", "parfam", "parfam_country", "rile", "cmp_shares",
                "cmp_shares+parfam", "mb_oof+parfam", "mb"]
        for name in cols:
            c = f"oof_{name}"
            corr_rows.append({
                "target_ches": target, "method": name,
                "r_pooled": corr(d["y"], d[c]),
                "r_within_country": within(d, "countryname", c),
                "r_within_election": within(d, "election", c),
                "r_within_party": within(d.assign(pg=groups), "pg", c),
                "n_party_multi_docs": int((pd.Series(groups).value_counts() >= 2).sum()),
            })
        keep = ["doc_id", "party_group", "countryname", "date", "y"] + \
               [f"oof_{n}" for n in cols]
        oof_rows.append(d[keep].assign(target_ches=target))
        print(f"{target}: n={len(y)} done", flush=True)

    pd.DataFrame(res_rows).to_csv(OUT / "baselines_results.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(OUT / "baselines_pairs.csv", index=False)
    pd.concat(oof_rows).to_csv(OUT / "baselines_oof.csv", index=False)
    pd.DataFrame(corr_rows).to_csv(OUT / "baselines_correlations.csv", index=False)
    print("wrote baselines_*.csv")


if __name__ == "__main__":
    main()
