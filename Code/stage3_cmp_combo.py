"""
CMP category shares + RILE beside ManifestoBERTa embeddings, under
party-grouped CV (Dec 17, for the Asian PolMeth copy).

Question: does adding the manifesto's own CMP coding (56 main-category
shares per\\d{3} + rile) to the ManifestoBERTa mean-pooled embedding improve
out-of-party prediction of CHES positions?

Three feature sets, all ridge (Stage-2 default pipeline), all on the SAME
party-grouped 5x5 folds (seed 42) as stage3_grouped_cv.py, so the
ManifestoBERTa-only row reproduces grouped_cv_results.csv:
  manifestoberta            embedding only (reference)
  manifestoberta+cmp        embedding + 56 category shares + rile
  cmp                       56 category shares + rile only

The embedding+cmp vs embedding contrast is written as a paired row with the
NB-corrected test (contrast "cmp_added_grouped").

Inputs: Data/Processed/rm/embedding/manifestoberta/<dataset>/fixed/<lang>/mean/... (Argon),
        Data/Raw/MPDataset_MPDS2025a.csv, Data/Processed/<dataset>.csv
Outputs (new files, resumable):
  Data/Processed/rm/stage3/cmp_combo_results.csv
  Data/Processed/rm/stage3/cmp_combo_pairs.csv

Run from the project root, next to Code/stage3_grouped_cv.py:
  python Code/stage3_cmp_combo.py --targets all
"""
from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import pandas as pd

import stage3_grouped_cv as gcv
from paths import RAW, RM  # Data/Raw, Data/Processed, Data/Processed/rm

logger = logging.getLogger("cmp_combo")
PROJECT_DIR = Path(__file__).resolve().parent.parent


def stage3_dir(dataset: str) -> Path:
    """Default Stage-3 output dir. match_close keeps the historical Data/Processed/rm/stage3;
    other datasets get Data/Processed/rm/stage3/<dataset> so resume keys (target only) and
    tuned_params.json never mix datasets."""
    base = RM / "stage3"
    return base if dataset == "match_close" else base / dataset


def load_cmp(path: Path) -> pd.DataFrame:
    mp = pd.read_csv(path, low_memory=False)
    mp["doc_id"] = mp["party"].astype(int).astype(str) + "_" + \
        mp["date"].astype(int).astype(str)
    cats = [c for c in mp.columns if re.fullmatch(r"per\d{3}", c)]
    cols = cats + ["rile"]
    if mp.doc_id.duplicated().any():
        raise ValueError("duplicate party_date keys in the CMP dataset")
    out = mp[["doc_id"] + cols].copy()
    out.columns = ["doc_id"] + [f"dim_cmp_{c}" for c in cols]
    logger.info("CMP features: %d category shares + rile", len(cats))
    return out


def with_cmp(df: pd.DataFrame, cmp: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["doc_id"] = d["doc_id"].astype(str)
    merged = d.merge(cmp, on="doc_id", how="left")
    cmp_cols = [c for c in cmp.columns if c != "doc_id"]
    n_miss = int(merged[cmp_cols].isna().any(axis=1).sum())
    if n_miss:
        raise ValueError(f"{n_miss} training docs lack CMP coding")
    return merged


def cmp_only(df_combo: pd.DataFrame) -> pd.DataFrame:
    keep = ["doc_id", "ches_target"] + \
        [c for c in df_combo.columns if c.startswith("dim_cmp_")]
    return df_combo[keep]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="match_close",
                   choices=["match_close", "match_avg"])
    p.add_argument("--targets", default="all")
    p.add_argument("--selection-csv",
                   default=str(RM / "stage3" / "selection.csv"))
    p.add_argument("--cmp-csv", default=str(RAW / "MPDataset_MPDS2025a.csv"))
    p.add_argument("--feature-root", default=str(gcv.FEATURE_ROOT))
    p.add_argument("--out-dir", default=None,
                   help="Default: Data/Processed/rm/stage3 for match_close, Data/Processed/rm/stage3/<dataset> otherwise (keeps resume files per dataset).")
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--log-level", default="INFO")
    a = p.parse_args()
    logging.basicConfig(level=a.log_level,
                        format="%(asctime)s %(levelname)s %(message)s")

    gcv.FEATURE_ROOT = Path(a.feature_root)
    sel = pd.read_csv(a.selection_csv)
    all_t = sorted(sel.target_ches.dropna().unique())
    targets = all_t if a.targets == "all" else \
        [t.strip() for t in a.targets.split(",")]

    party_map = gcv.load_party_map(a.dataset)
    cmp = load_cmp(Path(a.cmp_csv))
    out_dir = Path(a.out_dir) if a.out_dir else stage3_dir(a.dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = gcv.Appender(out_dir / "cmp_combo_results.csv",
                           ["module", "feature", "model", "pooling",
                            "language", "target_ches"])
    pairs = gcv.Appender(out_dir / "cmp_combo_pairs.csv",
                         ["contrast", "target_ches", "language"])

    for t in targets:
        df_mb = gcv.assemble_pooled("manifestoberta", a.dataset, "fixed",
                                    "mean", t)
        if df_mb is None:
            logger.warning("[%s] no manifestoberta features — skipped", t)
            continue
        df_combo = with_cmp(df_mb, cmp)
        if not pairs.has("cmp_added_grouped", t, ""):
            rows, pair = gcv.paired_rows(
                "cmp_added_grouped", ("manifestoberta+cmp", df_combo),
                ("manifestoberta", df_mb), "ridge", "mean", "pooled", "", t,
                a.dataset, party_map, a.n_jobs)
            for r in rows:
                results.write(r)
            if pair:
                pairs.write(pair)
                logger.info("[%s] +cmp %.4f vs mb %.4f (p=%.4g)", t,
                            pair["rmse_treat"], pair["rmse_ctrl"],
                            pair["nb_p"])
        if not results.has("cmp_only", "cmp", "ridge", "mean", "", t):
            row = gcv.single_row("cmp_only", "cmp", "ridge", "mean",
                                 "pooled", "", t, a.dataset,
                                 cmp_only(df_combo), party_map, a.n_jobs)
            if row:
                results.write(row)
    logger.info("Done.")


if __name__ == "__main__":
    main()
