"""
How well could ANY model predict the CHES party means? Expert-disagreement
ceiling from the public CHES expert-level files (review item B6, 2026-12-30).

A party's CHES score is the mean of n experts. Even a perfect model of the
party's "true" position misses that mean by the sampling error of the expert
average, sd_party / sqrt(n_party). Per wave and target:

  rmse_floor = sqrt(mean over parties of sd_p^2 / n_p)
               the lowest RMSE a perfect model could reach on CHES means
  r2_ceiling = 1 - rmse_floor^2 / var(party means)
               the matching highest R^2 (Spearman-Brown reliability of the mean)
  single_expert_rmse = sqrt(mean within-party expert variance)
               how far ONE expert is from another expert, typically, / sqrt(2)

Inputs: Data/Raw/ches/expert_level/{2014_CHES_dataset_expert-level,
        CHES2019_experts, CHES_2024_ALL_Stacked_Expert}.csv (chesdata.eu).
The 2014 CSV stores endpoint/midpoint value labels ("extreme left",
"center", ...) instead of numbers; labels are mapped to scale values and the
reconstructed party means are checked against the published means file
(correlation printed; must be ~1).

Output: Data/Processed/rm/stage3/validation/reliability_ceiling.csv
Usage:  python Code/stage3_reliability_ceiling.py
"""
from __future__ import annotations

from itertools import permutations

import numpy as np
import pandas as pd

from paths import RAW, RM

EXP = RAW / "ches" / "expert_level"
WAVES = {
    2014: ("2014_CHES_dataset_expert-level.csv", "2014_CHES_dataset_means.csv"),
    2019: ("CHES2019_experts.csv", "2019_CHES_dataset_means.csv"),
    2024: ("CHES_2024_ALL_Stacked_Expert.csv", "2024_CHES_dataset_means.csv"),
}
RENAME = {"position": "eu_position", "religious_principle": "religious_principles",
          "immigra_salience": "immigrate_salience"}
EU7 = {"strongly opposed": 1, "opposed": 2, "somewhat opposed": 3, "neutral": 4,
       "somewhat in favor": 5, "in favor": 6, "strongly in favor": 7}
MIN_EXPERTS = 2


def to_numeric_scale(col: pd.Series, party: pd.Series, ref: pd.Series | None) -> pd.Series:
    """Numbers stay; text labels become scale values.

    7-point EU labels use EU7. Other columns: their (up to 3) text labels are
    endpoint/midpoint labels of a 0-10 scale; the assignment of {0, 5, 10}
    that best reproduces the published party means is used.
    """
    num = pd.to_numeric(col, errors="coerce")
    text = col.where(num.isna() & col.notna()).astype("string").str.strip().str.lower()
    labels = sorted(text.dropna().unique())
    if not labels:
        return num
    if set(labels) <= set(EU7):
        return num.fillna(text.map(EU7))
    if len(labels) > 3 or ref is None:
        raise ValueError(f"cannot map labels {labels}")
    ref = ref.copy()
    ref.index = ref.index.astype(float)   # int vs float party ids across files
    best, best_err = None, np.inf
    for vals in permutations([0, 5, 10], len(labels)):
        cand = num.fillna(text.map(dict(zip(labels, vals))))
        m = cand.groupby(party.astype(float)).mean()
        common = m.index.intersection(ref.dropna().index)
        err = float(((m[common] - ref[common]) ** 2).mean())
        if err < best_err:
            best, best_err = cand, err
    if best is None:
        raise ValueError(f"no party ids shared with the means file for labels {labels}")
    return best


def main() -> None:
    targets = set(pd.read_csv(RM / "stage3" / "target_codebook.csv").target_ches)
    rows = []
    for wave, (fexp, fmean) in WAVES.items():
        e = pd.read_csv(EXP / fexp, low_memory=False).rename(columns=RENAME)
        m = pd.read_csv(RAW / "ches" / fmean, low_memory=False).rename(columns=RENAME)
        m = m.drop_duplicates("party_id").set_index("party_id")
        for t in sorted(targets & set(e.columns)):
            ref = pd.to_numeric(m[t], errors="coerce") if t in m.columns else None
            try:
                x = to_numeric_scale(e[t], e.party_id, ref)
            except ValueError as err:
                print(f"skip {wave} {t}: {err}")
                continue
            x = x.where((x >= 0) & (x <= 10))
            g = pd.DataFrame({"p": e.party_id, "x": x}).dropna().groupby("p").x
            stats = pd.DataFrame({"n": g.size(), "mean": g.mean(), "var": g.var(ddof=1)})
            stats = stats[stats.n >= MIN_EXPERTS]
            if len(stats) < 10:
                continue
            se2 = stats["var"] / stats["n"]
            var_means = stats["mean"].var(ddof=1)
            check = np.nan
            if ref is not None:
                c = stats.index.intersection(ref.dropna().index)
                if len(c) > 10:
                    check = float(np.corrcoef(stats["mean"][c], ref[c])[0, 1])
            rows.append({"wave": wave, "target_ches": t, "n_parties": len(stats),
                         "median_experts": float(stats.n.median()),
                         "sd_party_means": float(np.sqrt(var_means)),
                         "single_expert_sd": float(np.sqrt(stats["var"].mean())),
                         "rmse_floor": float(np.sqrt(se2.mean())),
                         "r2_ceiling": float(1 - se2.mean() / var_means),
                         "check_r_vs_published_means": check})
    out = pd.DataFrame(rows)
    bad = out[out.check_r_vs_published_means < 0.98]
    if len(bad):
        print("WARNING: reconstructed means differ from published means:\n",
              bad[["wave", "target_ches", "check_r_vs_published_means"]])
    path = RM / "stage3" / "validation" / "reliability_ceiling.csv"
    out.to_csv(path, index=False)
    print(f"wrote {path} ({len(out)} rows)")


if __name__ == "__main__":
    main()
