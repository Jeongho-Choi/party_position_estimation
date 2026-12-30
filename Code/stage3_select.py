"""
Stage 3, step 1 — per-target model selection from the Stage-2 grid.

Selection rule (design 2026-07-28, CLAUDE.md part 25):
- Default engine: manifestoberta x pooled x fixed chunking (match_close).
- Per target, choose the task-2 model between ridge and gbrt by CV with a
  PAIRED significance test on the 25 per-fold RMSEs (fold order is identical
  across candidates thanks to the fixed CV seed). Fallback: ridge.
- Pooling (mean vs cls) is included in the candidate set under the same rule
  (implementation decision 2026-12-06): the default is ridge x mean; a
  challenger among {ridge x cls, gbrt x mean, gbrt x cls} replaces it only
  when it beats the default significantly. Among significant challengers the
  lowest mean RMSE wins.

Significance test: Nadeau-Bengio corrected paired t-test (variance of the
fold differences inflated by 1/n_folds + n_test/n_train = 1/25 + 1/4 for
5-fold x 5-repeat CV), one-sided, alpha = 0.05. This is the same correction
used in the Stage-2 analysis.

Inputs:  Data/Processed/rm/prediction/models/model_results_all.csv (merged Stage-2 grid)
Outputs: Data/Processed/rm/stage3/selection.csv       — one row per target: chosen
         (model, pooling), test statistics vs the default, CV metrics
         Data/Processed/rm/stage3/selection_summary.txt — human-readable recap

Local script (no Argon needed): everything comes from the Stage-2 CSV.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as scistats
from paths import RM  # Data/Raw, Data/Processed, Data/Processed/rm

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_CSV = RM / "prediction" / "models" / "model_results_all.csv"
OUT_DIR = RM / "stage3"

ENGINE = {
    "feature_type": "manifestoberta",
    "group_mode": "pooled",
    "chunking_mode": "fixed",
    "dataset": "match_close",
}
DEFAULT_CAND = ("ridge", "mean")
CANDIDATES = [("ridge", "mean"), ("ridge", "cls"), ("gbrt", "mean"), ("gbrt", "cls")]
ALPHA = 0.05

# Nadeau-Bengio correction for RepeatedKFold(5, 5): 25 folds, each fold's
# test set is 1/5 of the data -> n_test/n_train = 1/4.
N_FOLDS = 25
NB_RHO = 1.0 / 4.0


def nb_paired_test(d: np.ndarray) -> tuple[float, float]:
    """One-sided Nadeau-Bengio corrected paired t-test.

    d = rmse_default - rmse_challenger per fold (positive = challenger
    better). Returns (t, p) for H1: mean(d) > 0.
    """
    n = len(d)
    mean_d = float(np.mean(d))
    var_d = float(np.var(d, ddof=1))
    if var_d == 0.0:
        return (np.inf if mean_d > 0 else -np.inf if mean_d < 0 else 0.0,
                0.0 if mean_d > 0 else 1.0)
    se = np.sqrt(var_d * (1.0 / n + NB_RHO))
    t = mean_d / se
    p = float(scistats.t.sf(t, df=n - 1))
    return t, p


def main() -> None:
    df = pd.read_csv(RESULTS_CSV, low_memory=False)
    mask = (df.eligible_for_cv == True)  # noqa: E712
    for col, val in ENGINE.items():
        mask &= df[col] == val
    sub = df[mask & df.model.isin({m for m, _ in CANDIDATES})
             & df.method.isin({p for _, p in CANDIDATES})].copy()

    rows = []
    for target, g in sub.groupby("target_ches"):
        cand_rows = {}
        for model, pooling in CANDIDATES:
            r = g[(g.model == model) & (g.method == pooling)]
            if len(r) != 1:
                continue
            r = r.iloc[0]
            folds = r["fold_rmse"]
            folds = json.loads(folds) if isinstance(folds, str) else None
            if folds is None or any(v is None for v in folds) or len(folds) != N_FOLDS:
                continue  # failed folds -> not a safe paired comparison
            cand_rows[(model, pooling)] = (r, np.asarray(folds, dtype=float))

        if DEFAULT_CAND not in cand_rows:
            # Should not happen on the complete grid; record and move on.
            rows.append({"target_ches": target, "model": None, "pooling": None,
                         "selection": "missing_default"})
            continue

        default_row, default_folds = cand_rows[DEFAULT_CAND]
        chosen = DEFAULT_CAND
        chosen_stats = (np.nan, np.nan)
        significant = []
        for cand, (r, folds) in cand_rows.items():
            if cand == DEFAULT_CAND:
                continue
            t, p = nb_paired_test(default_folds - folds)
            if p < ALPHA and r["rmse_mean"] < default_row["rmse_mean"]:
                significant.append((cand, r, t, p))
        if significant:
            significant.sort(key=lambda item: item[1]["rmse_mean"])
            chosen, chosen_row, t, p = significant[0]
            chosen_stats = (t, p)
        else:
            chosen_row = default_row

        dummy = df[mask & (df.model == "dummy_mean") & (df.method == chosen[1])
                   & (df.target_ches == target)]
        dummy_rmse = float(dummy.rmse_mean.iloc[0]) if len(dummy) == 1 else np.nan

        rows.append({
            "target_ches": target,
            "model": chosen[0],
            "pooling": chosen[1],
            "selection": "default" if chosen == DEFAULT_CAND else "switched",
            "nb_t_vs_default": round(chosen_stats[0], 4) if significant else np.nan,
            "nb_p_vs_default": round(chosen_stats[1], 6) if significant else np.nan,
            "rmse_mean": chosen_row["rmse_mean"],
            "r2_mean": chosen_row["r2_mean"],
            "n_train_samples": int(chosen_row["n_train_samples"]),
            "n_test_samples": int(chosen_row["n_test_samples"]),
            "dummy_rmse_mean": dummy_rmse,
            "skill": 1.0 - chosen_row["rmse_mean"] / dummy_rmse if dummy_rmse else np.nan,
            "default_rmse_mean": default_row["rmse_mean"],
            "default_r2_mean": default_row["r2_mean"],
        })

    out = pd.DataFrame(rows).sort_values("target_ches").reset_index(drop=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / "selection.csv"
    out.to_csv(out_csv, index=False)

    summary = [
        f"Stage-3 selection — engine: {ENGINE['feature_type']} x {ENGINE['group_mode']} "
        f"x {ENGINE['chunking_mode']} ({ENGINE['dataset']})",
        f"targets: {len(out)}",
        f"default (ridge x mean) kept: {(out.selection == 'default').sum()}",
        f"switched: {(out.selection == 'switched').sum()}",
        "",
        "chosen (model x pooling) counts:",
        out.groupby(["model", "pooling"]).size().to_string(),
        "",
        f"mean R2 of chosen: {out.r2_mean.mean():.4f} "
        f"(default-only would be {out.default_r2_mean.mean():.4f})",
        f"mean skill of chosen: {out.skill.mean():.4f}",
    ]
    (OUT_DIR / "selection_summary.txt").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))
    print(f"\nWritten: {out_csv}")


if __name__ == "__main__":
    main()
