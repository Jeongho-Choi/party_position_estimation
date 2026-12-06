#!/usr/bin/env python3
"""Build source_data/external/benchmark_links.csv for stage3_validate's
external module from the PartyFacts crosswalk + benchmark raw files.

Inputs (source_data/external/raw/):
  partyfacts-external-parties.csv  (public download, partyfacts.herokuapp.com)
  gps_party.tab                    (Global Party Survey, party-level V2.1,
                                    Harvard Dataverse doi:10.7910/DVN/WMGTNS)
  V-Party country-party-date file  (any of vparty*.csv / V-Dem-CPD-Party-V2.rds
                                    placed in raw/; from v-dem.net, form-gated)

Matching logic:
  CMP party code (manifesto_id prefix) -> partyfacts_id -> benchmark id.
  Ambiguous links (one id -> several partyfacts_ids, or vice versa) are
  DROPPED and reported, not guessed.
  GPS is a late-2019 cross-section: each GPS party is attached to the one
  manifesto nearest ANCHOR_YEAR within +/-YEAR_WINDOW years.
  V-Party is election-level: each manifesto matches the V-Party observation
  of the same party in the nearest election year within +/-YEAR_WINDOW.

Variable pairs (direction pre-aligned so expected correlation is POSITIVE;
GPS question wording verified against the Feb-2020 codebook):
  GPS V4_Scale  (0 econ-left .. 10 econ-right)        -> lrecon
  GPS V6_Scale  (0 liberal   .. 10 conservative)      -> galtan
  GPS V10       (0 liberal   .. 10 restrictive immig) -> immigrate_policy
  GPS V11       (0 spending  .. 10 reduce taxation)   -> spendvtax
  GPS V12       (0 pro-env   .. 10 anti-env)          -> environment
  GPS V13       (0 NATIONALISM .. 10 multilateralism) -> nationalism (REVERSED)
  GPS V14       (0 pro-womens-rights .. 10 opposed)   -> womens_rights
  GPS V15       (0 pro-minority-rights .. 10 opposed) -> ethnic_minorities
  V-Party v2pariglef (left .. right, OSP)             -> lrecon
  (further V-Party pairs: verify in its codebook before adding)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "source_data" / "external" / "raw"
OUT = ROOT / "source_data" / "external" / "benchmark_links.csv"

ANCHOR_YEAR = 2019          # GPS fieldwork Nov-Dec 2019
YEAR_WINDOW = 6             # max |electionyear - anchor| for a match

GPS_PAIRS = [  # (gps_column, ches_target, reverse)
    ("V4_Scale", "lrecon", False),
    ("V6_Scale", "galtan", False),
    ("V10", "immigrate_policy", False),
    ("V11", "spendvtax", False),
    ("V12", "environment", False),
    ("V13", "nationalism", True),
    ("V14", "womens_rights", False),
    ("V15", "ethnic_minorities", False),
]


def unique_map(df: pd.DataFrame, key: str, val: str, label: str) -> pd.Series:
    """key -> val mapping, dropping keys that map to >1 distinct val."""
    m = df.dropna(subset=[key, val]).drop_duplicates([key, val])
    counts = m.groupby(key)[val].nunique()
    bad = counts[counts > 1].index
    if len(bad):
        print(f"  [{label}] dropped {len(bad)} ambiguous keys "
              f"(map to >1 {val}): {list(bad[:5])}...")
    m = m[~m[key].isin(bad)]
    return m.set_index(key)[val]


def main() -> None:
    pf = pd.read_csv(RAW / "partyfacts-external-parties.csv", low_memory=False)
    pw = pd.read_csv(ROOT / "rm/stage3/predictions_wide.csv",
                     usecols=["manifesto_id", "countryname", "electionyear"])
    pw["cmp_party"] = pd.to_numeric(
        pw.manifesto_id.str.split("_").str[0], errors="coerce")
    oof = pd.read_csv(ROOT / "rm/stage3/oof_predictions.csv",
                      usecols=["manifesto_id", "countryname"])
    ches_countries = set(oof.countryname)
    pw["group"] = np.where(pw.countryname.isin(ches_countries),
                           "ches_country", "non_ches_country")

    mf = pf[pf.dataset_key == "manifesto"].copy()
    mf["cmp_party"] = pd.to_numeric(mf.dataset_party_id, errors="coerce")
    cmp2pf = unique_map(mf, "cmp_party", "partyfacts_id", "manifesto->pf")

    pw["partyfacts_id"] = pw.cmp_party.map(cmp2pf)
    rows = []

    # ---- GPS (cross-section ~2019): one manifesto per GPS party ----------
    gps_path = RAW / "gps_party.tab"
    if gps_path.exists():
        gps = pd.read_csv(gps_path, sep="\t", low_memory=False)
        gpf = pf[pf.dataset_key == "gps"].copy()
        gpf["gps_id"] = pd.to_numeric(gpf.dataset_party_id, errors="coerce")
        pf2gps = unique_map(gpf, "partyfacts_id", "gps_id", "pf->gps")

        cand = pw.dropna(subset=["partyfacts_id"]).copy()
        cand["gps_id"] = cand.partyfacts_id.map(pf2gps)
        cand = cand.dropna(subset=["gps_id"])
        cand["ydist"] = (pd.to_numeric(cand.electionyear, errors="coerce")
                         - ANCHOR_YEAR).abs()
        cand = cand[cand.ydist <= YEAR_WINDOW]
        cand = (cand.sort_values("ydist")
                    .drop_duplicates("gps_id", keep="first"))
        cand = cand.merge(gps, left_on="gps_id", right_on="ID_GPS",
                          how="left")
        print(f"GPS: {len(cand)} manifesto<->party matches "
              f"({(cand.group == 'non_ches_country').sum()} in non-CHES "
              f"countries, {cand.countryname.nunique()} countries)")
        for col, target, reverse in GPS_PAIRS:
            v = pd.to_numeric(cand[col], errors="coerce")
            v = v.where(v <= 10)          # 99 = DK/missing
            if reverse:
                v = 10.0 - v
            ok = v.notna()
            rows.append(pd.DataFrame({
                "manifesto_id": cand.manifesto_id[ok],
                "target_ches": target,
                "benchmark_name": f"gps_{col}",
                "benchmark_value": v[ok],
                "group": cand.group[ok],
            }))
    else:
        print("GPS raw file missing — skipped.")

    # ---- V-Party (election-level) ----------------------------------------
    vp_path = next(iter(sorted(RAW.glob("vparty*.csv")) +
                        sorted(RAW.glob("V-Dem*.csv"))), None)
    if vp_path is not None:
        vp = pd.read_csv(vp_path, low_memory=False,
                         usecols=lambda c: c in {
                             "v2paid", "year", "v2pariglef", "v2pariglef_osp"})
        vpf = pf[pf.dataset_key == "vparty"].copy()
        vpf["vparty_id"] = pd.to_numeric(vpf.dataset_party_id, errors="coerce")
        pf2vp = unique_map(vpf, "partyfacts_id", "vparty_id", "pf->vparty")

        cand = pw.dropna(subset=["partyfacts_id"]).copy()
        cand["vparty_id"] = cand.partyfacts_id.map(pf2vp)
        cand = cand.dropna(subset=["vparty_id"])
        cand["electionyear"] = pd.to_numeric(cand.electionyear,
                                             errors="coerce")
        merged = cand.merge(vp, left_on="vparty_id", right_on="v2paid")
        merged["ydist"] = (merged.electionyear - merged.year).abs()
        merged = merged[merged.ydist <= YEAR_WINDOW]
        merged = (merged.sort_values("ydist")
                        .drop_duplicates("manifesto_id", keep="first"))
        col = ("v2pariglef_osp" if "v2pariglef_osp" in merged.columns
               else "v2pariglef")
        v = pd.to_numeric(merged[col], errors="coerce")
        ok = v.notna()
        print(f"V-Party: {ok.sum()} manifesto<->election matches "
              f"({(merged.group[ok] == 'non_ches_country').sum()} non-CHES)")
        rows.append(pd.DataFrame({
            "manifesto_id": merged.manifesto_id[ok],
            "target_ches": "lrecon",
            "benchmark_name": f"vparty_{col}",
            "benchmark_value": v[ok],
            "group": merged.group[ok],
        }))
    else:
        print("V-Party raw file missing — GPS-only links written. "
              "Download the country-party-date CSV from "
              "https://v-dem.net/data/v-party-dataset/ into "
              "source_data/external/raw/ and rerun.")

    out = pd.concat(rows, ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"\nWrote {OUT} ({len(out)} rows, "
          f"{out.benchmark_name.nunique()} benchmarks, "
          f"{(out.group == 'non_ches_country').sum()} non-CHES rows)")


if __name__ == "__main__":
    main()
