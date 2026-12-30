"""
External benchmark correlations with party-held-out predictions and
party-cluster bootstrap CIs (review items B4/B5, 2026-12-30).

The earlier table (validation/external_correlations_oof.csv) used the
STANDARD-CV OOF prediction for labeled manifestos and the full-fit prediction
for the rest. Both can be party-leaky: a labeled manifesto's standard-CV fold
usually contains other manifestos of the same party, and an unlabeled
manifesto of a party with labeled manifestos was predicted by a model trained
on that party.

Here each benchmark row is classed by how its prediction was produced:
  grouped_oof   labeled manifesto -> party-grouped OOF prediction
                (grouped_oof_manifestoberta.csv): party held out
  unseen_party  unlabeled manifesto whose party has NO labeled manifesto for
                that target -> full-fit prediction: party held out
  seen_party    unlabeled manifesto whose party has labeled manifestos ->
                full-fit prediction: NOT party held out (reported separately)
CHES-LA and never-surveyed countries are all unseen_party by construction.

Correlations: "held_out" = grouped_oof + unseen_party (the honest number);
"old" = the previous construction, for comparison. 95% CIs: 2,000 bootstrap
resamples of parties (CMP party code), percentile.

Output: Data/Processed/rm/stage3/validation/external_correlations_grouped.csv
Usage:  python Code/stage3_external_grouped.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from paths import PROCESSED, RAW, RM

S3 = RM / "stage3"
N_BOOT = 2000
SEED = 42


def cmp_party(mid: pd.Series) -> pd.Series:
    return mid.astype(str).str.split("_").str[0]


def cmp_to_ches() -> dict:
    """CMP party code -> set of CHES ids, from the Party Facts crosswalk the
    pipeline links with. Unlabeled manifestos carry no id_ches, so without
    this a party seen under another CMP code counted as unseen (pipeline
    review 2026-12-30)."""
    import pyreadr
    link = list(pyreadr.read_r(str(RAW / "master_party_link.rds")).values())[0]
    link = link[["id_manifesto", "id_ches"]].dropna().astype(str)
    out: dict = {}
    for _, r in link.iterrows():
        ches = {float(c) for c in r.id_ches.split("|") if c.strip()}
        for m in r.id_manifesto.split("|"):
            m = m.strip()
            if m:
                out.setdefault(m.split(".")[0], set()).update(ches)
    return out


def boot_ci(x, y, cluster, rng):
    x, y, cluster = np.asarray(x, float), np.asarray(y, float), np.asarray(cluster)
    uniq, inv = np.unique(cluster, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    rs = []
    for _ in range(N_BOOT):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])
        a, b = x[idx], y[idx]
        if a.std() > 0 and b.std() > 0:
            rs.append(np.corrcoef(a, b)[0, 1])
    return (np.percentile(rs, 2.5), np.percentile(rs, 97.5)) if rs else (np.nan, np.nan)


def main() -> None:
    links = pd.read_csv(PROCESSED / "benchmark_links.csv")
    pl = pd.read_csv(S3 / "predictions_long.csv",
                     usecols=["manifesto_id", "target_ches", "prediction",
                              "is_labeled", "oof_pred"])
    g = pd.read_csv(S3 / "grouped_oof_manifestoberta.csv",
                    usecols=["manifesto_id", "target_ches", "oof_pred"]) \
        .rename(columns={"oof_pred": "grouped_oof"})
    meta = pd.read_csv(S3 / "predictions_wide.csv",
                       usecols=["manifesto_id", "id_ches"])

    d = (links.merge(pl, on=["manifesto_id", "target_ches"], how="left")
              .merge(g, on=["manifesto_id", "target_ches"], how="left")
              .merge(meta, on="manifesto_id", how="left"))
    if d.prediction.isna().any():
        raise SystemExit(f"{int(d.prediction.isna().sum())} benchmark rows without a prediction")
    d["party"] = cmp_party(d.manifesto_id)

    # which parties have labeled manifestos, per target (by CMP code or CHES id)
    lab = g[["manifesto_id", "target_ches"]].merge(meta, on="manifesto_id", how="left")
    lab["party"] = cmp_party(lab.manifesto_id)
    seen_cmp = lab.groupby("target_ches").party.apply(set).to_dict()
    seen_ches = lab.dropna(subset=["id_ches"]).groupby("target_ches").id_ches.apply(set).to_dict()

    xwalk = cmp_to_ches()

    def kind(r):
        if r.is_labeled:  # full-fit prediction saw this doc: held out only via grouped OOF
            return "grouped_oof" if pd.notna(r.grouped_oof) else "labeled_no_oof"
        ches_ids = set(xwalk.get(r.party, set()))
        if pd.notna(r.id_ches):
            ches_ids.add(float(r.id_ches))
        seen = (r.party in seen_cmp.get(r.target_ches, set())
                or bool(ches_ids & seen_ches.get(r.target_ches, set())))
        return "seen_party" if seen else "unseen_party"

    d["kind"] = d.apply(kind, axis=1)
    d["pred_held_out"] = np.where(d.kind == "grouped_oof", d.grouped_oof, d.prediction)
    d["pred_old"] = np.where(d.is_labeled & d.oof_pred.notna(), d.oof_pred, d.prediction)

    rng = np.random.default_rng(SEED)
    rows = []
    for (bench, target, group), s in d.groupby(["benchmark_name", "target_ches", "group"]):
        ho = s[s.kind.isin(["grouped_oof", "unseen_party"])]
        row = {"benchmark": bench, "target": target, "group": group,
               "n_all": len(s), "n_grouped_oof": int((s.kind == "grouped_oof").sum()),
               "n_unseen_party": int((s.kind == "unseen_party").sum()),
               "n_seen_party": int((s.kind == "seen_party").sum()),
               "r_old": s.pred_old.corr(s.benchmark_value)}
        if len(ho) >= 5:
            lo, hi = boot_ci(ho.pred_held_out, ho.benchmark_value, ho.party, rng)
            row.update({"n_held_out": len(ho),
                        "r_held_out": ho.pred_held_out.corr(ho.benchmark_value),
                        "rho_held_out": ho.pred_held_out.corr(ho.benchmark_value, method="spearman"),
                        "ci_lo": lo, "ci_hi": hi})
        sp = s[s.kind == "seen_party"]
        if len(sp) >= 5:
            row["r_seen_party_only"] = sp.prediction.corr(sp.benchmark_value)
        rows.append(row)
    out = pd.DataFrame(rows)
    path = S3 / "validation" / "external_correlations_grouped.csv"
    out.to_csv(path, index=False)
    print(f"wrote {path} ({len(out)} rows)")


if __name__ == "__main__":
    main()
