#!/usr/bin/env python3
"""Build Data/Processed/benchmark_links.csv for stage3_validate's
external module from the PartyFacts crosswalk + benchmark raw files.

Inputs (Data/Raw/external/):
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
  V-Party (country-party-date v2, *_osp; anchors from the V2 codebook):
  v2pariglef (0 far-left .. 6 far-right)              -> lrecon
  v2paimmig  (0 opposes .. 4 supports immigration)    -> immigrate_policy (REV)
  v2palgbt   (0 opposes .. 4 supports LGBT equality)  -> lgbtq_rights (REV)
  v2parelig  (0 always invokes religion .. 4 never)   -> religious_principles (REV)
  (v2pagender measures women in party leadership, not a position: excluded.
  Reversal is implemented as negation; correlations are scale-invariant.)

  CHES Latin America 2020 (ches_la_2020_aggregate_level_v01.csv, chesdata.eu):
  the SAME instrument family on 0-10 scales — every column shared with the
  73-target contract is linked 1:1, no reversals. Party matching is
  name/abbreviation-based (no PartyFacts key for CHES-LA): only
  high-confidence matches (normalized abbreviation equality or name
  similarity >= .85) are kept, each matched to the manifesto nearest the
  2020 fieldwork within +/-YEAR_WINDOW. group = "ches_la".
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from paths import RAW, PROCESSED, RM  # Data/Raw, Data/Processed, Data/Processed/rm

ROOT = Path(__file__).resolve().parents[1]
EXT_RAW = RAW / "external"
OUT = PROCESSED / "benchmark_links.csv"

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
    pf = pd.read_csv(EXT_RAW / "partyfacts-external-parties.csv", low_memory=False)
    pw = pd.read_csv(RM / "stage3/predictions_wide.csv",
                     usecols=["manifesto_id", "countryname", "electionyear"])
    pw["cmp_party"] = pd.to_numeric(
        pw.manifesto_id.str.split("_").str[0], errors="coerce")
    oof = pd.read_csv(RM / "stage3/oof_predictions.csv",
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
    gps_path = EXT_RAW / "gps_party.tab"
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
    VP_PAIRS = [  # (vparty_osp_column, ches_target, reverse)
        ("v2pariglef_osp", "lrecon", False),
        ("v2paimmig_osp", "immigrate_policy", True),
        ("v2palgbt_osp", "lgbtq_rights", True),
        ("v2parelig_osp", "religious_principles", True),
    ]
    vp_cols = {"v2paid", "year"} | {c for c, _, _ in VP_PAIRS}
    vp = None
    rds = sorted(EXT_RAW.glob("**/V-Dem-CPD-Party*.rds"))
    csvs = sorted(EXT_RAW.glob("vparty*.csv")) + sorted(EXT_RAW.glob("V-Dem*.csv"))
    if rds:
        import pyreadr
        vp = list(pyreadr.read_r(str(rds[0])).values())[0]
        vp = vp[[c for c in vp.columns if c in vp_cols]]
    elif csvs:
        vp = pd.read_csv(csvs[0], low_memory=False,
                         usecols=lambda c: c in vp_cols)
    if vp is not None:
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
        print(f"V-Party: {len(merged)} manifesto<->election matches "
              f"({(merged.group == 'non_ches_country').sum()} non-CHES, "
              f"median |year gap| "
              f"{merged.ydist.median():.0f})")
        for col, target, reverse in VP_PAIRS:
            v = pd.to_numeric(merged[col], errors="coerce")
            if reverse:
                v = -v
            ok = v.notna()
            rows.append(pd.DataFrame({
                "manifesto_id": merged.manifesto_id[ok],
                "target_ches": target,
                "benchmark_name": f"vparty_{col}",
                "benchmark_value": v[ok],
                "group": merged.group[ok],
            }))
    else:
        print("V-Party raw file missing — GPS-only links written. "
              "Download the country-party-date file (R .rds or CSV) from "
              "https://v-dem.net/data/v-party-dataset/ into "
              "Data/Raw/external/ and rerun.")

    # ---- CHES Latin America 2020 (same instrument, held-out region) -------
    la_path = EXT_RAW / "ches_la_2020_aggregate.csv"
    if la_path.exists():
        import re
        import unicodedata
        from difflib import SequenceMatcher

        def nrm(s):
            if not isinstance(s, str):
                return ""
            s = unicodedata.normalize("NFKD", s).encode(
                "ascii", "ignore").decode()
            return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()

        la = pd.read_csv(la_path, encoding="latin-1")
        mp = pd.read_csv(RAW / "MPDataset_MPDS2025a.csv",
                         low_memory=False,
                         usecols=["countryname", "partyname",
                                  "partyabbrev", "party"])
        la_docs = pw[pw.countryname.isin(la.country_en.unique())]
        cmp_la = (mp[mp.countryname.isin(la.country_en.unique())]
                  .drop_duplicates("party"))
        cmp_la = cmp_la[cmp_la.party.isin(set(la_docs.cmp_party))]

        scored = []
        for _, r in la.iterrows():
            for _, c in cmp_la[cmp_la.countryname == r.country_en].iterrows():
                s_ab = 1.0 if (nrm(r.party_abb)
                               and nrm(r.party_abb) == nrm(c.partyabbrev)) \
                    else 0.0
                s_nm = max(
                    SequenceMatcher(None, nrm(r.party),
                                    nrm(c.partyname)).ratio(),
                    SequenceMatcher(None, nrm(r.party_en),
                                    nrm(c.partyname)).ratio())
                scored.append((r.party_id, max(s_ab, s_nm), c.party))
        sc = pd.DataFrame(scored, columns=["la_id", "score", "cmp"])
        best = sc.sort_values("score").drop_duplicates("la_id", keep="last")
        hi = best[best.score >= 0.85]
        hi = hi.sort_values("score").drop_duplicates("cmp", keep="last")

        d = la_docs.merge(hi[["la_id", "cmp"]],
                          left_on="cmp_party", right_on="cmp")
        d["ydist"] = (pd.to_numeric(d.electionyear, errors="coerce")
                      - ANCHOR_YEAR - 1).abs()   # CHES-LA fieldwork 2020
        d = d[d.ydist <= YEAR_WINDOW]
        d = d.sort_values("ydist").drop_duplicates("la_id", keep="first")
        laz = la.set_index("party_id")
        targets73 = set(pd.read_csv(
            RM / "stage3/selection.csv").target_ches)
        shared = [c for c in la.columns if c in targets73]
        print(f"CHES-LA: {len(hi)} high-confidence party matches, "
              f"{len(d)} manifesto pairs, {len(shared)} shared targets")
        for t in shared:
            v = d.la_id.map(pd.to_numeric(laz[t], errors="coerce"))
            ok = v.notna()
            rows.append(pd.DataFrame({
                "manifesto_id": d.manifesto_id[ok],
                "target_ches": t,
                "benchmark_name": f"chesla_{t}",
                "benchmark_value": v[ok],
                "group": "ches_la",
            }))
    else:
        print("CHES-LA raw file missing — skipped.")

    out = pd.concat(rows, ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"\nWrote {OUT} ({len(out)} rows, "
          f"{out.benchmark_name.nunique()} benchmarks, "
          f"{(out.group == 'non_ches_country').sum()} non-CHES rows)")


if __name__ == "__main__":
    main()
