"""
Temporal holdout with per-document predictions, split by whether the test
manifesto's party was already in the training data (review item B4,
2026-12-30).

33_validate.py (module temporal) trains on manifestos with
electionyear <= 2014, tests on >= 2017, and saves only aggregates. About 75%
of the test manifestos belong to parties that also have training manifestos,
so "temporal R² ≈ standard-CV R²" may reflect party familiarity rather than
forward transfer. This script reruns the same fits and keeps every prediction:

  pred_temporal    the original design: one model on all <= train_end docs
                   (reproduces temporal_results.csv; RMSE checked and logged)
  pred_party_out   time AND party held out: test parties are split into 5
                   groups; for each group a model is trained on <= train_end
                   docs EXCLUDING those parties, and predicts that group
  seen_party       test doc's party has >= 1 training doc (party key: CHES id,
                   CMP-prefix fallback, as in 34_grouped_cv)

Same features, labels, model and tuning procedure as 33_validate.py
(the selected model per target, re-tuned at every fit).

Outputs (Data/Processed/rm/stage3/validation/, resumable per target):
  temporal_docs.csv           one row per test doc x target
  temporal_split_summary.csv  RMSE / R² for seen vs unseen parties (original
                              design) and for all docs with party held out

Run on Argon (needs the ManifestoBERTa feature files), CPU only:
  python Code/42_temporal_docs.py [--targets lrgen,galtan] [--n-jobs 8]
"""
from __future__ import annotations

import importlib
import argparse
import csv
import logging
from pathlib import Path

import numpy as np
import pandas as pd

gcv = importlib.import_module("34_grouped_cv")  # numbered module: no plain import
from paths import PROCESSED, RM, stage3_dir
_final = importlib.import_module("32_final")  # numbered module: no plain import
load_feature_matrix = _final.load_feature_matrix
_validate = importlib.import_module("33_validate")  # numbered module: no plain import
ENGINE_FEATURE = _validate.ENGINE_FEATURE
MIN_TRAIN = _validate.MIN_TRAIN
TEST_START = _validate.TEST_START
TRAIN_END = _validate.TRAIN_END
assemble_target = _validate.assemble_target
build_procedure = _validate.build_procedure
load_doc_meta = _validate.load_doc_meta
pooled_r2 = _validate.pooled_r2

logger = logging.getLogger("42_temporal_docs")
N_PARTY_GROUPS = 5
SEED = 42


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def read_old_rmse(path: Path) -> dict:
    """target -> RMSE from temporal_results.csv, for the reproduction check.

    Handles both the fixed 13-column schema and the legacy ragged file (an
    8-column header written by a skip row, evaluated rows with 13 fields:
    rmse is the 8th field).
    """
    if not path.exists():
        return {}
    out = {}
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    header = rows[0]
    for r in rows[1:]:
        if "rmse" in header and len(r) == len(header):
            v = r[header.index("rmse")]
        elif len(r) >= 12:
            v = r[7]
        else:
            continue
        try:
            if v != "":
                out[r[0]] = float(v)
        except ValueError:
            pass
    return out


def summarize(d: pd.DataFrame) -> dict:
    row = {"target_ches": d.target_ches.iloc[0], "n_test": len(d),
           "n_seen": int(d.seen_party.sum()), "n_unseen": int((~d.seen_party).sum()),
           "rmse_all": rmse(d.y, d.pred_temporal), "r2_all": pooled_r2(d.y.values, d.pred_temporal.values),
           "n_party_out": int(d.pred_party_out.notna().sum())}
    po = d[d.pred_party_out.notna()]  # a party group can be skipped (too few training docs left)
    if len(po) >= 5:
        row["rmse_party_out"] = rmse(po.y, po.pred_party_out)
        row["r2_party_out"] = pooled_r2(po.y.values, po.pred_party_out.values)
    for name, m in [("seen", d.seen_party), ("unseen", ~d.seen_party)]:
        s = d[m]
        if len(s) >= 5:
            row[f"rmse_{name}"] = rmse(s.y, s.pred_temporal)
            row[f"r2_{name}"] = pooled_r2(s.y.values, s.pred_temporal.values)
            sp = s[s.pred_party_out.notna()]
            if len(sp) >= 5:
                row[f"rmse_{name}_party_out"] = rmse(sp.y, sp.pred_party_out)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="match_close", choices=["match_close", "match_avg"])
    ap.add_argument("--targets", default="all")
    ap.add_argument("--train-end", type=int, default=TRAIN_END)
    ap.add_argument("--test-start", type=int, default=TEST_START)
    ap.add_argument("--feature-dir", default=str(RM / "embedding" / ENGINE_FEATURE))
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()
    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(message)s")

    s3 = stage3_dir(args.dataset)
    out_dir = s3 / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_csv = out_dir / "temporal_docs.csv"
    summary_csv = out_dir / "temporal_split_summary.csv"

    sel = pd.read_csv(RM / "stage3" / "selection.csv").set_index("target_ches")
    sel = sel[sel.model.notna()]
    targets = list(sel.index)
    if args.targets != "all":
        wanted = {t.strip() for t in args.targets.split(",")}
        targets = [t for t in targets if t in wanted]
    old = read_old_rmse(out_dir / "temporal_results.csv")

    done = set(pd.read_csv(docs_csv, usecols=["target_ches"]).target_ches) \
        if docs_csv.exists() else set()
    base_dir = Path(args.feature_dir)
    meta = load_doc_meta(PROCESSED / f"{args.dataset}.csv")
    party_map = gcv.load_party_map(args.dataset)
    poolings = sorted({sel.loc[t, "pooling"] for t in targets})
    matrices = {p: load_feature_matrix(base_dir, args.dataset, p, targets[0]) for p in poolings}

    for i, target in enumerate(targets, 1):
        if target in done:
            continue
        model_name, pooling = sel.loc[target, "model"], sel.loc[target, "pooling"]
        X, y, doc_meta = assemble_target(base_dir, args.dataset, pooling, target, matrices, meta)
        ids = doc_meta.iloc[:, 0].astype(str).to_numpy()  # reset index (doc id)
        parties = np.array([party_map.get(m, f"cmp_{m.split('_')[0]}") for m in ids])
        years = pd.to_numeric(doc_meta.electionyear, errors="coerce").to_numpy()
        tr, te = years <= args.train_end, years >= args.test_start
        if tr.sum() < MIN_TRAIN or te.sum() == 0:
            logger.info("[%s] skipped (train %d, test %d)", target, tr.sum(), te.sum())
            continue

        # (1) original design
        m = build_procedure(model_name, args.n_jobs).fit(X[tr], y[tr])
        pred = m.predict(X[te])

        # (2) time and party held out: K groups of test parties
        te_idx = np.flatnonzero(te)
        test_parties = np.unique(parties[te_idx])
        perm = np.random.default_rng(SEED).permutation(test_parties)
        pred_po = np.full(len(te_idx), np.nan)
        for part in np.array_split(perm, min(N_PARTY_GROUPS, len(perm))):
            out = np.isin(parties, part)
            tr_k = tr & ~out
            if tr_k.sum() < MIN_TRAIN:
                continue
            mk = build_procedure(model_name, args.n_jobs).fit(X[tr_k], y[tr_k])
            sel_te = np.isin(parties[te_idx], part)
            pred_po[sel_te] = mk.predict(X[te_idx[sel_te]])

        seen = np.isin(parties[te_idx], np.unique(parties[tr]))
        d = pd.DataFrame({"target_ches": target, "manifesto_id": ids[te_idx],
                          "party_group": parties[te_idx], "electionyear": years[te_idx],
                          "y": y[te_idx], "pred_temporal": pred,
                          "pred_party_out": pred_po, "seen_party": seen})
        d.to_csv(docs_csv, mode="a", index=False, header=not docs_csv.exists())

        r_now = rmse(d.y, d.pred_temporal)
        msg = ""
        if target in old:
            r_old = old[target]
            msg = f" (temporal_results.csv {r_old:.4f}{'' if abs(r_old - r_now) < 1e-3 else ' — MISMATCH'})"
        logger.info("[%d/%d] %s: test %d (seen %d), RMSE %.4f%s, party-out RMSE %.4f",
                    i, len(targets), target, len(d), int(seen.sum()), r_now, msg,
                    rmse(d.y[d.pred_party_out.notna()], d.pred_party_out.dropna()))

    if docs_csv.exists():
        all_docs = pd.read_csv(docs_csv)
        pd.DataFrame([summarize(g) for _, g in all_docs.groupby("target_ches")]) \
          .to_csv(summary_csv, index=False)
        logger.info("wrote %s and %s", docs_csv, summary_csv)


if __name__ == "__main__":
    main()
