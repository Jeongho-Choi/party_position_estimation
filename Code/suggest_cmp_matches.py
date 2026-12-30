"""
Suggest candidate CMP codes for unmatched CHES parties.

Reads Data/Processed/cmp_unmatched_ches_parties.csv (written by mk_root_data.R)
and, for every missing (party, election year), proposes CMP parties from the
same country that actually have a manifesto in that year, ranked by name
similarity. Names come from the CHES abbreviation plus the party's fuller
names (name / name_english / name_short) in the Party Facts crosswalk.

Output: Data/Processed/cmp_match_suggestions.csv — a starting point for the hand
review that feeds cmp_unmatched_fix_direct.xlsx (same-code-all-years cases) or
the year-conditioned case_when block in mk_root_data.R section 4c
(era-dependent code changes). Suggestions are candidates, NOT decisions.

REVIEW POLICY (external review 2026-07-11): name similarity alone is NEVER
sufficient. CHES assigns each evaluation to the country's most recent national
election, so a party founded BETWEEN elections carries a pre-founding
electionyear (e.g., Swiss BDP founded 2008 -> evaluated against the 2007
election; Italian MDP founded 2017-02 -> electionyear 2013). Such evaluations
are fundamentally unmatchable and must STAY unmatched — a high name_score
there is a different party (BDP->CVP) or a coincidence (MDP->"3L Labour and
Freedom List"). Decide per row:
  accept_direct   same party, same code — the manifesto is genuinely theirs
  accept_lineage  predecessor/successor code (NEOS<-LIF pattern): substantive
                  author decision — the text is the lineage's, not the party's
  reject          party did not exist / did not contest that election, or the
                  match is a name coincidence
Temporal sanity columns: candidate_manifesto_years (when the candidate code
has manifestos) and ches_party_waves (when CHES actually surveyed this party)
— a missing_year far before the party's first wave is a founding-date red flag.
"""

from __future__ import annotations

import difflib
import re

import numpy as np
import pandas as pd
from paths import RAW, PROCESSED  # Data/Raw, Data/Processed, Data/Processed/rm

SOURCE = PROCESSED

TOP_N = 3          # candidates kept per (party, year)
MIN_SCORE = 0.45   # below this, candidates are dropped entirely


def norm(s) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def name_score(ches_names: list[str], cand_abbrev: str, cand_name: str):
    """Best similarity between any CHES-side name and the CMP candidate."""
    best, basis = 0.0, ""
    cands = [(norm(cand_abbrev), "abbrev"), (norm(cand_name), "name")]
    for a_raw in ches_names:
        a = norm(a_raw)
        if not a:
            continue
        for c, b in cands:
            if not c:
                continue
            if a == c and len(a) >= 2:
                s = 1.0
            elif (a in c or c in a) and min(len(a), len(c)) >= 4:
                # containment only counts for reasonably long strings; short
                # abbreviations are substrings of almost anything
                s = 0.85
            else:
                s = difflib.SequenceMatcher(None, a, c).ratio()
            if s > best:
                best, basis = s, f"{b}~{a_raw}"
    return best, basis


def main() -> None:
    unmatched = pd.read_csv(SOURCE / "cmp_unmatched_ches_parties.csv")

    cmp = pd.read_csv(
        RAW / "MPDataset_MPDS2025a.csv",
        usecols=["countryname", "party", "partyname", "partyabbrev", "edate"],
    )
    cmp["electionyear"] = pd.to_datetime(
        cmp["edate"], format="%d/%m/%Y", errors="coerce"
    ).dt.year
    cmp = cmp.dropna(subset=["electionyear"])

    # Temporal-sanity lookups: all manifesto years per CMP code, and all CHES
    # survey waves per CHES party (a missing_year long before the party's
    # first wave suggests the party did not exist at that election).
    cand_years_map = {
        p: "|".join(str(int(y)) for y in sorted(set(g)))
        for p, g in cmp.groupby("party")["electionyear"]
    }
    import pyreadr

    ches_stack = pyreadr.read_r(str(SOURCE / "ches_stack.rds"))[None]
    waves_map = {
        p: "|".join(str(int(y)) for y in sorted(set(g.dropna())))
        for p, g in ches_stack.groupby("party_id")["year"]
    }

    # Which manifestos have usable text (labels without text are useless)?
    mc = pd.read_csv(
        SOURCE / "match_close.csv",
        usecols=["id_manifesto", "electionyear", "id_ches", "text"],
    )
    mc["has_text"] = mc["text"].notna()
    text_map = mc.set_index(["id_manifesto", "electionyear"])["has_text"].to_dict()
    # CMP ids already carrying a CHES label in a given year (potential conflicts)
    linked = (
        mc[mc["id_ches"].notna()]
        .groupby(["id_manifesto", "electionyear"])["id_ches"]
        .first()
        .to_dict()
    )

    # Fuller party names per CHES id from the Party Facts crosswalk
    # The project copy of the crosswalk, the same file mk_root_data.R links
    # with (was a hard-coded path into another project; pipeline review
    # 2026-12-30).
    import pyreadr
    link = list(pyreadr.read_r(str(RAW / "master_party_link.rds")).values())[0]
    link = (link[["id_ches", "name", "name_english", "name_short"]]
            .astype("string").dropna(subset=["id_ches"]))
    link = link.assign(id_ches=link["id_ches"].str.split("|")).explode("id_ches")
    link["id_ches"] = pd.to_numeric(link["id_ches"], errors="coerce")
    # Crosswalk name fields are pipe-collapsed variant lists; split them so
    # each variant scores (and reports in match_basis) individually.
    names_by_ches: dict[float, list[str]] = {}
    for _, r in link.iterrows():
        variants = []
        for v in [r["name"], r["name_english"], r["name_short"]]:
            if pd.notna(v):
                variants.extend(p.strip() for p in str(v).split("|") if p.strip())
        names_by_ches.setdefault(r["id_ches"], []).extend(variants)

    rows = []
    for _, u in unmatched.iterrows():
        years = [int(float(y)) for y in str(u["electionyears"]).split("|")
                 if y.strip() not in ("", "nan", "NA")]
        if not years:  # no known election year (e.g. underivable wave supplement row)
            continue
        ches_names = [u["party"]] + names_by_ches.get(u["id_ches"], [])
        current_ids = set()
        if pd.notna(u.get("id_manifesto")):
            current_ids = {
                float(x) for x in str(u["id_manifesto"]).split("|") if x not in ("", "nan")
            }

        for yr in years:
            cands = cmp[(cmp["countryname"] == u["country_std"]) & (cmp["electionyear"] == yr)]
            scored = []
            for _, c in cands.iterrows():
                if c["party"] in current_ids:
                    continue  # this exact link already failed only if year absent; skip self
                s, basis = name_score(ches_names, c["partyabbrev"], c["partyname"])
                if s < MIN_SCORE:
                    continue
                scored.append((s, basis, c))
            scored.sort(key=lambda t: -t[0])
            for rank, (s, basis, c) in enumerate(scored[:TOP_N], start=1):
                key = (c["party"], yr)
                rows.append({
                    "reason": u["reason"],
                    "id_ches": u["id_ches"],
                    "country": u["country_std"],
                    "ches_party": u["party"],
                    "missing_year": yr,
                    "current_id_manifesto": u.get("id_manifesto"),
                    "rank": rank,
                    "candidate_cmp_id": int(c["party"]),
                    "candidate_abbrev": c["partyabbrev"],
                    "candidate_name": c["partyname"],
                    "name_score": round(s, 3),
                    "match_basis": basis,
                    "candidate_has_text": bool(text_map.get(key, False)),
                    "candidate_linked_to_other_ches": linked.get(key, ""),
                    "candidate_manifesto_years": cand_years_map.get(c["party"], ""),
                    "ches_party_waves": waves_map.get(u["id_ches"], ""),
                })

    if not rows:
        print("No candidates found; cmp_match_suggestions.csv not written.")
        return
    out = pd.DataFrame(rows).sort_values(
        ["reason", "country", "ches_party", "missing_year", "rank"]
    )
    out_path = SOURCE / "cmp_match_suggestions.csv"
    out.to_csv(out_path, index=False, encoding="utf-8-sig")

    n_covered = out.groupby(["id_ches", "missing_year"]).ngroups
    n_total = sum(len([y for y in str(u["electionyears"]).split("|")
                       if y.strip() not in ("", "nan", "NA")])
                  for _, u in unmatched.iterrows())
    print(f"Suggestions written to {out_path}")
    print(f"party-years with >=1 candidate: {n_covered} / {n_total}")
    print(f"high-confidence rows (score >= 0.85): {(out['name_score'] >= 0.85).sum()}")


if __name__ == "__main__":
    main()
