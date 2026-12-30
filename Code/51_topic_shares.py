"""
Grouped-CV evaluation of ManifestoBERTa sentence-level topic shares
(output of 50_manifestoberta_topics.py), on the SAME party-grouped 5x5
folds as 34_grouped_cv.py / 41_baselines.py. Runs locally (CPU,
~2 min) once topic_shares.csv has been copied back from Argon.

Methods (ridge, fitted inside training folds):
  topics_soft          56 mean class probabilities
  topics_hard          56 hard-label shares
  topics_soft+parfam   topics_soft + CMP party-family one-hot
Compared, fold by fold (NB-corrected paired test), with rows already in
baselines_results.csv: mb, parfam, cmp_shares, mb_oof+parfam.

Also a coding check: for manifestos with hand-coded quasi-sentences,
correlation between the human category shares and topics_hard shares.

Outputs (Data/Processed/rm/stage3/):
  topic_shares_results.csv, topic_shares_pairs.csv, topic_coding_check.csv

Usage:  python Code/51_topic_shares.py [--mode icu|quasi] [--features PATH]
"""
from __future__ import annotations

import importlib
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

gcv = importlib.import_module("34_grouped_cv")  # numbered module: no plain import
from paths import PROCESSED, RAW, RM

OUT = RM / "stage3"
COMPARE_TO = ["mb", "parfam", "cmp_shares", "mb_oof+parfam"]


def ridge_with_family(n_num: int) -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), list(range(n_num))),
        ("fam", OneHotEncoder(handle_unknown="ignore"), [n_num]),
    ])
    return Pipeline([("pre", pre), ("model", RidgeCV(alphas=gcv.BASE_ALPHAS))])


def coding_check(feats: pd.DataFrame) -> pd.DataFrame:
    """Human vs model category shares on hand-coded manifestos."""
    q = pd.read_csv(PROCESSED / "quasi_sentences.csv",
                    usecols=["manifesto_id", "cmp_code"], low_memory=False)
    q["code"] = q["cmp_code"].astype(str).str.extract(r"^(\d{3})")[0]
    q = q.dropna(subset=["code"])
    human = pd.crosstab(q.manifesto_id, q.code, normalize="index")
    hard = feats.set_index("manifesto_id").filter(like="hard_")
    hard.columns = [c.replace("hard_", "") for c in hard.columns]
    common_docs = human.index.intersection(hard.index)
    common_codes = sorted(set(human.columns) & set(hard.columns))
    if not len(common_docs) or not common_codes:
        return pd.DataFrame()
    H = human.loc[common_docs, common_codes]
    M = hard.loc[common_docs, common_codes]
    rows = [{"code": c, "n_docs": len(common_docs),
             "r_human_model": float(np.corrcoef(H[c], M[c])[0, 1])
             if H[c].std() > 0 and M[c].std() > 0 else np.nan,
             "mean_human": float(H[c].mean()), "mean_model": float(M[c].mean())}
            for c in common_codes]
    within_doc = [float(np.corrcoef(H.loc[d], M.loc[d])[0, 1]) for d in common_docs]
    rows.append({"code": "ALL_within_doc_median", "n_docs": len(common_docs),
                 "r_human_model": float(np.nanmedian(within_doc))})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="icu", choices=["icu", "quasi"])
    ap.add_argument("--features", default=None,
                    help="override path to topic_shares.csv")
    args = ap.parse_args()
    path = args.features or RM / "embedding" / "manifestoberta_topics" / args.mode / "topic_shares.csv"
    feats = pd.read_csv(path)
    soft = [c for c in feats.columns if c.startswith("soft_")]
    hard = [c for c in feats.columns if c.startswith("hard_")]

    mb_oof = pd.read_csv(OUT / "grouped_oof_manifestoberta.csv")
    base = pd.read_csv(OUT / "baselines_results.csv")
    mp = pd.read_csv(RAW / "MPDataset_MPDS2025a.csv",
                     usecols=["party", "date", "parfam"], low_memory=False)
    mp["doc_id"] = mp.party.astype(int).astype(str) + "_" + mp.date.astype(int).astype(str)
    fam = dict(zip(mp.doc_id, mp.parfam.astype("Int64").astype(str)))
    party_map = gcv.load_party_map("match_close")

    res, pairs = [], []
    for target, t in mb_oof.groupby("target_ches", sort=True):
        # same documents, same order, same groups as the baselines / grouped OOF
        d = t[["manifesto_id", "party_group", "y"]].merge(
            feats, on="manifesto_id", how="left")
        if d[soft].isna().any().any():
            raise SystemExit(f"{target}: {int(d[soft[0]].isna().sum())} documents "
                             "lack topic shares")
        groups = np.array([party_map[m] for m in d.manifesto_id])
        y = d.y.to_numpy(float)
        folds = gcv.grouped_folds(groups)
        fam_col = np.array([fam[m] for m in d.manifesto_id], dtype=object)
        variants = {
            "topics_soft": (gcv.build_model("ridge"), d[soft].to_numpy(float)),
            "topics_hard": (gcv.build_model("ridge"), d[hard].to_numpy(float)),
            "topics_soft+parfam": (ridge_with_family(len(soft)),
                                   np.column_stack([d[soft].to_numpy(object), fam_col])),
        }
        fr = {}
        for name, (model, X) in variants.items():
            ev = gcv.eval_on_folds(model, X, y, folds, -1)
            fr[name] = ev["fold_rmse"]
            res.append({"target_ches": target, "method": name, "n_docs": len(y),
                        "rmse_mean": ev["rmse_mean"], "r2_mean": ev["r2_mean"],
                        "fold_rmse": json.dumps([round(v, 6) for v in ev["fold_rmse"]])})
        for ref in COMPARE_TO:
            b = base[(base.target_ches == target) & (base.method == ref)]
            if len(b) != 1:
                continue
            ref_rmse = np.array(json.loads(b.fold_rmse.iloc[0]), float)
            for name in variants:
                diff = ref_rmse - fr[name]   # > 0: topic variant better
                tstat, p = gcv.nb_paired_test(diff)
                pairs.append({"target_ches": target, "method": name, "vs": ref,
                              "mean_rmse_gain": float(diff.mean()),
                              "t_method_better": tstat, "p_method_better": p,
                              "p_ref_better": float(1 - p) if np.isfinite(p) else np.nan})
        print(f"{target}: n={len(y)} done", flush=True)

    pd.DataFrame(res).to_csv(OUT / "topic_shares_results.csv", index=False)
    pd.DataFrame(pairs).to_csv(OUT / "topic_shares_pairs.csv", index=False)
    coding_check(feats).to_csv(OUT / "topic_coding_check.csv", index=False)
    print("wrote topic_shares_*.csv and topic_coding_check.csv")


if __name__ == "__main__":
    main()
