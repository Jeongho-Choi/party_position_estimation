"""Merge the split Stage-2 runs (Data/Processed/rm/prediction/split/*/) into the final
contract files:

    Data/Processed/rm/prediction/models/model_results_all.csv
    Data/Processed/rm/prediction/models/model_feature_method_summary.csv

Each split job covers a DISJOINT (model x feature_type) cell, so both the
per-candidate results and the grouped summaries can be concatenated directly.
A duplicate-cell guard stops the merge if two parts ever overlap (e.g. a job
was accidentally submitted twice with different OUT_DIRs).

Usage (on Argon, from the project root, after ALL split jobs finish):
    python Code/merge_split_results.py
"""

from pathlib import Path

import pandas as pd
from paths import RM  # Data/Raw, Data/Processed, Data/Processed/rm

ROOT = Path(__file__).resolve().parent.parent
SPLIT_DIR = RM / "prediction" / "split"
OUT_DIR = RM / "prediction" / "models"


def main() -> None:
    part_dirs = sorted(d for d in SPLIT_DIR.iterdir() if d.is_dir())
    if not part_dirs:
        raise SystemExit(f"No part directories under {SPLIT_DIR}")

    results, summaries, missing = [], [], []
    for d in part_dirs:
        res = d / "model_results_all.csv"
        summ = d / "model_feature_method_summary.csv"
        if not res.exists():
            missing.append(d.name)
            continue
        results.append(pd.read_csv(res))
        if summ.exists():
            summaries.append(pd.read_csv(summ))
        print(f"  {d.name}: {len(results[-1]):,} rows")

    if missing:
        print(f"\nWARNING: {len(missing)} part(s) have no results yet "
              f"(job unfinished or failed): {', '.join(missing)}")
        raise SystemExit("Merge aborted — wait for or rerun the missing parts.")

    all_results = pd.concat(results, ignore_index=True)

    # Disjointness guard: every (model, feature_type) cell must come from
    # exactly one part; a duplicated candidate row means overlapping jobs.
    key_cols = [c for c in ["model", "feature_type", "dataset", "method",
                            "chunking_mode", "group_mode", "group", "language",
                            "target_ches"] if c in all_results.columns]
    dup = all_results.duplicated(subset=key_cols, keep=False)
    if dup.any():
        print(all_results.loc[dup, key_cols].drop_duplicates().head(20))
        raise SystemExit(f"Merge aborted — {int(dup.sum())} duplicated candidate "
                         "rows across parts (overlapping job submissions?).")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_results.to_csv(OUT_DIR / "model_results_all.csv", index=False)
    all_summary = pd.concat(summaries, ignore_index=True)
    all_summary.to_csv(OUT_DIR / "model_feature_method_summary.csv", index=False)

    print(f"\nMerged {len(part_dirs)} parts -> {OUT_DIR}")
    print(f"  model_results_all.csv:            {len(all_results):,} rows")
    print(f"  model_feature_method_summary.csv: {len(all_summary):,} rows")
    print("  models:", sorted(all_results['model'].unique()))
    print("  feature_types:", len(all_results['feature_type'].unique()))


if __name__ == "__main__":
    main()
