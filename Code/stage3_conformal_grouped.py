"""
Do the exported 90% intervals hold for parties the model has not seen?
(review items B4/B7, 2026-12-30)

stage3_final.py calibrated split-conformal intervals on STANDARD-CV OOF
residuals and checked coverage on those same residuals. This script uses the
party-grouped OOF predictions (grouped_oof_manifestoberta.csv) instead:

1. old_q coverage: share of party-held-out residuals inside the exported
   half-width (target_codebook.conformal_halfwidth). Below 0.90 means the
   exported intervals are too narrow for new parties.
2. grouped_q: half-width recalibrated on grouped residuals, with honest
   coverage from cross-conformal over parties (5 party folds: quantile from
   four, coverage on the fifth), overall and by stratum:
   east/west, decade of the manifesto, party size (vote share tercile).
3. Mondrian (east/west) half-widths, coverage checked the same way.

Caveat: the grouped OOF value is the mean over 5 repeats, a little more
accurate than a single fit, so coverage is, if anything, slightly optimistic.

Outputs (Data/Processed/rm/stage3/validation/):
  conformal_grouped.csv         per target
  conformal_grouped_strata.csv  per target x stratum
Usage:  python Code/stage3_conformal_grouped.py
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from paths import PROCESSED, RM

S3 = RM / "stage3"
ALPHA = 0.10
SEED = 42
K = 5


def q_level(abs_res: np.ndarray, alpha: float = ALPHA) -> float:
    n = len(abs_res)
    level = min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(abs_res, level))


def cross_conformal(abs_res, parties, strata=None):
    """Per-document covered flag (and half-width used) from party folds."""
    rng = np.random.default_rng(SEED)
    uniq = rng.permutation(np.unique(parties))
    fold_of = {p: i % K for i, p in enumerate(uniq)}
    f = np.array([fold_of[p] for p in parties])
    covered = np.zeros(len(abs_res), bool)
    width = np.zeros(len(abs_res))
    for k in range(K):
        te, tr = f == k, f != k
        if strata is None:
            q = q_level(abs_res[tr])
            width[te] = q
        else:
            for s in np.unique(strata[te]):
                cal = tr & (strata == s)
                q = q_level(abs_res[cal]) if cal.sum() >= 20 else q_level(abs_res[tr])
                width[te & (strata == s)] = q
        covered[te] = abs_res[te] <= width[te]
    return covered, width


def main() -> None:
    g = pd.read_csv(S3 / "grouped_oof_manifestoberta.csv")
    cb = pd.read_csv(S3 / "target_codebook.csv").set_index("target_ches")
    meta = pd.read_csv(PROCESSED / "match_close.csv",
                       usecols=["manifesto_id", "eastwest", "date", "vote"],
                       low_memory=False).drop_duplicates("manifesto_id")
    g = g.merge(meta, on="manifesto_id", how="left")
    g["decade"] = (pd.to_numeric(g.date, errors="coerce") // 100 // 10 * 10).astype("Int64").astype(str) + "s"
    g["region"] = g.eastwest.map({0: "east", 1: "west", 0.0: "east", 1.0: "west"}).fillna("unknown")

    rows, srows = [], []
    for t, s in g.groupby("target_ches", sort=True):
        r = np.abs(s.y.to_numpy() - s.oof_pred.to_numpy())
        parties = s.party_group.to_numpy()
        old_q = float(cb.loc[t, "conformal_halfwidth"])
        cov, w = cross_conformal(r, parties)
        cov_m, w_m = cross_conformal(r, parties, s.region.to_numpy())
        rows.append({"target_ches": t, "n": len(s),
                     "old_halfwidth": old_q,
                     "old_coverage_new_parties": float((r <= old_q).mean()),
                     "grouped_halfwidth": q_level(r),
                     "grouped_cross_coverage": float(cov.mean()),
                     "mondrian_cross_coverage": float(cov_m.mean()),
                     "mondrian_median_halfwidth": float(np.median(w_m)),
                     "y_sd": float(s.y.std())})
        vote = pd.to_numeric(s.vote, errors="coerce")
        size = pd.qcut(vote.rank(method="first"), 3, labels=["small", "medium", "large"]) \
            if vote.notna().sum() >= 30 else pd.Series("unknown", index=s.index)
        for col, vals in [("region", s.region), ("decade", s.decade),
                          ("party_size", size.astype(str).where(vote.notna(), "unknown"))]:
            for lev in pd.unique(vals):
                m = (vals == lev).to_numpy()
                if m.sum() < 10:
                    continue
                srows.append({"target_ches": t, "stratum": col, "level": lev,
                              "n": int(m.sum()),
                              "old_coverage": float((r[m] <= old_q).mean()),
                              "grouped_cross_coverage": float(cov[m].mean()),
                              "mondrian_cross_coverage": float(cov_m[m].mean())})
    out = S3 / "validation"
    pd.DataFrame(rows).to_csv(out / "conformal_grouped.csv", index=False)
    pd.DataFrame(srows).to_csv(out / "conformal_grouped_strata.csv", index=False)
    print("wrote conformal_grouped.csv, conformal_grouped_strata.csv")


if __name__ == "__main__":
    main()
