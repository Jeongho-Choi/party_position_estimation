#!/usr/bin/env python3
"""Generate the paper's tables (markdown fragments) and figures (PDF)
into Manuscript/assets/, from the merged Stage-2 grid and the Stage-3 outputs.

Outputs (all regenerable; included from Manuscript/draft_v1.qmd):
  tbl_grid.md       mean skill by representation x training unit (ridge)
  tbl_flagship.md   flagship per-target results (verified numbers)
  tbl_all73.md      Appendix B: all 73 targets on the final engine
  tbl_tuning.md     Appendix D: tuning null summary
  tbl_loco.md       Appendix D: LOCO flagship + distribution
  tbl_temporal.md   Appendix D: temporal holdout flagship
  tbl_external.md   Appendix D: external benchmark correlations
  fig_paired.pdf    paired RMSE deltas: fine-tuning vs contextualization
  fig_boundary.pdf  per-target skill, position vs salience/dissent/blur
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from paths import RM  # Data/Raw, Data/Processed, Data/Processed/rm

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "Manuscript" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

PAPER_NAME = {
    "bow_language_count": "BoW count (language vocab.)",
    "bow_language_relfreq": "BoW relfreq (language vocab.)",
    "bow_language_tfidf": "BoW tf-idf (language vocab.)",
    "bow_country_count": "BoW count (country vocab.)",
    "bow_country_relfreq": "BoW relfreq (country vocab.)",
    "bow_country_tfidf": "BoW tf-idf (country vocab.)",
    "fasttext": "fastText-CC+Wiki",
    "wiki_fasttext": "fastText-Wiki",
    "wiki_glove": "GloVe-Wiki",
    "aligned_fasttext": "aligned-fastText",
    "alc_fasttext": "ALC-fastText",
    "alc_glove": "ALC-GloVe",
    "xlm_roberta": "XLM-R-large (frozen)",
    "manifestoberta": "ManifestoBERTa",
}
ROW_ORDER = list(PAPER_NAME)

INK = "#30302e"       # text/mark ink
ACCENT = "#6c5ef7"    # single accent hue
GRID = "#e8e8e4"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK, "axes.linewidth": 0.6,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "figure.dpi": 150,
})


def md_table(df: pd.DataFrame, caption: str, label: str, path: Path,
             floatfmt: str = "%.3f") -> None:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = [(floatfmt % v) if isinstance(v, (float, np.floating))
                 and pd.notna(v) else ("" if pd.isna(v) else str(v))
                 for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", f": {caption} {{#{label}}}", ""]
    path.write_text("\n".join(lines))
    print("wrote", path.name, f"({len(df)} rows)")


# ---------------------------------------------------------------------------
# Stage-2 grid: load once
# ---------------------------------------------------------------------------
USECOLS = ["model", "feature_type", "dataset", "method", "chunking_mode",
           "group_mode", "group", "language", "target_ches", "rmse_mean",
           "eligible_for_cv"]
print("loading merged Stage-2 grid ...")
g = pd.read_csv(RM / "prediction/models/model_results_all.csv",
                usecols=USECOLS, low_memory=False)
g = g[(g.eligible_for_cv == True) & g.rmse_mean.notna()]  # noqa: E712
for c in ("method", "chunking_mode", "group", "language"):
    g[c] = g[c].fillna("")
KEY = ["dataset", "method", "chunking_mode", "group_mode", "group",
       "language", "target_ches"]

dummy = (g[g.model == "dummy_mean"]
         .set_index(["feature_type"] + KEY).rmse_mean)

# ---- Table 2: mean skill by representation x unit (ridge) -----------------
r = g[(g.model == "ridge") & (g.dataset == "match_close")].copy()
r = r[(r.method == "mean") | r.feature_type.str.startswith("bow_")]
r["dummy"] = dummy.reindex(
    pd.MultiIndex.from_frame(r[["feature_type"] + KEY])).to_numpy()
r = r[r.dummy > 0]
r["skill"] = 1 - r.rmse_mean / r.dummy
# Average within target first, then over a COMMON target set (pipeline
# review 2026-12-30): the old cell-level mean let targets with many
# language/country cells dominate, and the columns covered different targets
# (language 59, country 58, pooled 73).
per_t = (r.groupby(["feature_type", "group_mode", "target_ches"]).skill.mean()
          .reset_index())
cells = per_t.groupby(["feature_type", "group_mode"]).target_ches.apply(set)
common_targets = set.intersection(*cells.tolist())
per_t = per_t[per_t.target_ches.isin(common_targets)]
tab = (per_t.groupby(["feature_type", "group_mode"]).skill.mean()
        .unstack("group_mode"))
print(f"tbl_grid: {len(common_targets)} targets common to every cell")
tab = tab.reindex(ROW_ORDER)
t2 = pd.DataFrame({
    "Representation": [PAPER_NAME[i] for i in tab.index],
    "Language": tab.get("language"),
    "Country-language": tab.get("country"),
    "Pooled": tab.get("pooled"),
})
md_table(t2, (f"Mean skill (1 − RMSE/RMSE~dummy~) by representation and "
              f"training unit: averaged within each target first, then over "
              f"the {len(common_targets)} targets evaluable in every cell; "
              f"ridge with mean pooling (BoW: its own weighting), "
              f"match~close~ labels, transformer rows averaged over both "
              f"chunkings. Each unit's skill is relative to that unit's own "
              f"mean baseline (per-language means are a stronger baseline "
              f"than the pooled mean), so compare rows within a column. "
              f"Empty cells are units a representation cannot form."),
         "tbl-grid", ASSETS / "tbl_grid.md")

# ---- Figure 1: paired deltas ----------------------------------------------
_cc = g[g.group_mode == "country"].groupby(["dataset", "language"]).group.nunique()
SINGLE_COUNTRY_LANGS = set(_cc[_cc == 1].index.get_level_values("language"))
print(f"single-country languages (country cell = language cell): "
      f"{sorted(SINGLE_COUNTRY_LANGS)}")
def paired(f_treat: str, f_ctrl: str) -> pd.Series:
    # dummy_mean excluded: its predictions ignore the features, so its RMSE
    # is identical across representations and every dummy pair is an exact
    # zero that deflates the win rate (external review 2026-12-06).
    nd = g[g.model != "dummy_mean"]
    # A language spoken in one country only has a country cell that is a
    # byte-identical copy of its language cell; count it once (pipeline
    # review 2026-12-30).
    nd = nd[~((nd.group_mode == "country") & nd.language.isin(SINGLE_COUNTRY_LANGS))]
    a = nd[nd.feature_type == f_treat].set_index(["model"] + KEY).rmse_mean
    b = nd[nd.feature_type == f_ctrl].set_index(["model"] + KEY).rmse_mean
    j = pd.concat([a.rename("t"), b.rename("c")], axis=1, join="inner")
    return (j.c - j.t).dropna()   # >0: treatment better (lower RMSE)

d_ft = paired("manifestoberta", "xlm_roberta")
d_alc = paired("alc_fasttext", "wiki_fasttext")
print(f"pairs: fine-tuning {len(d_ft)} (win {(d_ft>0).mean():.1%}, "
      f"median {d_ft.median():+.4f}); contextualization {len(d_alc)} "
      f"(win {(d_alc>0).mean():.1%}, median {d_alc.median():+.4f})")

fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
for ax, d, title in [
        (axes[0], d_ft, "Fine-tuning effect\nManifestoBERTa vs frozen XLM-R-large"),
        (axes[1], d_alc, "Contextualization effect\nALC-fastText vs fastText-Wiki")]:
    lo, hi = -0.75, 0.75
    inside = d[(d >= lo) & (d <= hi)]
    beyond = 1 - len(inside) / len(d)
    ax.hist(inside, bins=60, range=(lo, hi), color=ACCENT,
            edgecolor="none", alpha=.85, density=True)
    ax.axvline(0, color=INK, lw=0.8)
    ax.axvline(d.median(), color=INK, lw=1.2, ls="--")
    ax.set_title(title, fontsize=8.5)
    note = (f"n = {len(d):,}\nwin {(d>0).mean():.1%}\n"
            f"median {d.median():+.3f}")
    if beyond >= 0.005:
        note += f"\n{beyond:.1%} beyond ±0.75"
    ax.text(.97, .95, note, transform=ax.transAxes,
            ha="right", va="top", fontsize=8)
    ax.set_xlabel("ΔRMSE (positive = first model better)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
axes[0].set_ylabel("Density")
fig.tight_layout()
fig.savefig(ASSETS / "fig_paired.pdf", bbox_inches="tight")
plt.close(fig)
print("wrote fig_paired.pdf")

# ---- Table 3: flagship (plain-CV numbers verified in Manuscript/numbers_stage2.md;
# grouped-CV numbers merged from Data/Processed/rm/stage3/grouped_cv_results.csv) ----------
FLAG = [  # label, code, ridge R2 (plain), ridge RMSE (plain), dummy RMSE, n
    ("General left–right (lrgen)", "lrgen", .726, 1.173, 2.252, 924),
    ("Economic left–right (lrecon)", "lrecon", .712, 1.154, 2.163, 924),
    ("GAL/TAN (galtan)", "galtan", .623, 1.540, 2.521, 924),
    ("EU position", "eu_position", .624, 1.038, 1.700, 924),
    ("Immigration policy", "immigrate_policy", .639, 1.439, 2.412, 757),
    ("Redistribution", "redistribution", .651, 1.211, 2.067, 680),
    ("Social lifestyle", "sociallifestyle", .638, 1.608, 2.688, 629),
    ("Civil liberties vs order", "civlib_laworder", .632, 1.399, 2.320, 678),
    ("EU dissent", "eu_dissent", .130, 1.309, 1.410, 923),
    ("EU salience", "eu_salience", .242, 1.432, 1.654, 923),
    ("Economic blurring", "lrecon_blur", .211, 1.400, 1.624, 221),
    ("GAL/TAN blurring", "galtan_blur", .081, 1.442, 1.542, 221),
]
grp = pd.read_csv(RM / "stage3/grouped_cv_results.csv")
grp_mb = (grp[(grp.module == "pair:finetune_grouped")
              & (grp.feature == "manifestoberta")]
          .set_index("target_ches"))
t3 = pd.DataFrame(FLAG, columns=["Target", "code", "R² (standard CV)",
                                 "RMSE (standard CV)", "RMSE (dummy)", "n"])
t3["R² (grouped CV)"] = t3.code.map(grp_mb.r2_mean)
t3["RMSE (grouped CV)"] = t3.code.map(grp_mb.rmse_mean)
t3["Skill (grouped)"] = t3.code.map(grp_mb.skill)
t3 = t3[["Target", "R² (grouped CV)", "RMSE (grouped CV)",
         "R² (standard CV)", "RMSE (standard CV)", "RMSE (dummy)",
         "Skill (grouped)", "n"]]
md_table(t3, ("Flagship engine (ManifestoBERTa × pooled × fixed chunking, "
              "ridge × mean, match~close~): party-grouped (primary) and "
              "standard repeated-CV performance on core position targets "
              "(top) and boundary targets (bottom). "
              "Skill = 1 − RMSE/RMSE~dummy~."),
         "tbl-flagship", ASSETS / "tbl_flagship.md")

# ---- Leakage audit table (party-reshuffle, plain vs grouped CV) ------------
rs = pd.read_csv(RM / "stage3/grouped_reshuffle.csv")
t_rs = (rs.groupby("cv_type").mean_skill
        .agg(**{"Mean skill": "mean", "Max skill": "max"})
        .reset_index().rename(columns={"cv_type": "CV protocol"}))
t_rs["CV protocol"] = t_rs["CV protocol"].map(
    {"plain": "Standard repeated 5×5", "grouped": "Party-grouped 5×5"})
t_rs["Targets with skill > 0"] = [
    int((rs[rs.cv_type == c].mean_skill > 0).sum()) for c in ("grouped", "plain")]
# The no-leak reference is the party-grouped skill on the SAME reshuffled
# data (negative: ridge noise vs the mean), not zero (pipeline review
# 2026-12-30). Leakage = standard minus grouped, per target.
_w = rs.pivot(index="target_ches", columns="cv_type", values="mean_skill")
leak = (_w["plain"] - _w["grouped"]).dropna()
_core = ["lrgen", "lrecon", "galtan", "eu_position", "immigrate_policy"]
t_rs = pd.concat([t_rs, pd.DataFrame([{
    "CV protocol": "Leakage = standard − party-grouped",
    "Mean skill": leak.mean(), "Max skill": leak.max(),
    "Targets with skill > 0": int((leak > 0).sum())}])], ignore_index=True)
md_table(t_rs, ("Leakage audit: skill of the flagship engine on party-level "
                "label-reshuffled data (10 permutations per target, "
                f"{len(leak)} targets). Under reshuffling no protocol can "
                "learn positions, so party-grouped skill (negative: fitting "
                "noise) is the no-leak reference; the standard protocol's "
                "excess over it measures party-identity leakage: mean "
                f"{leak.mean():+.3f}, {leak.reindex(_core).min():+.3f} to "
                f"{leak.reindex(_core).max():+.3f} on the five core axes."),
         "tbl-audit", ASSETS / "tbl_audit.md")

# ---- Figure 2: the boundary (per-target skill dot plot) --------------------
cb = pd.read_csv(RM / "stage3/target_codebook.csv")
# Skill must come from the displayed OOF RMSE, not the tuning-CV RMSE
# (external review 2026-12-06); flags follow the recomputed skill.
# Prefer the single-fit OOF RMSE once stage3_final has been rerun (the
# repeat-mean RMSE scores a bagged ensemble; pipeline review 2026-12-30).
if "oof_rmse_single" in cb.columns:
    cb["oof_rmse"] = cb["oof_rmse_single"]
cb["skill"] = 1 - cb.oof_rmse / cb.dummy_rmse
cb["reliability"] = np.where(cb.skill >= .25, "high",
                             np.where(cb.skill >= .10, "moderate", "low"))
print("reliability flags:", cb.reliability.value_counts().to_dict())
BOUND = ("salience", "dissent", "blur")
cb["kind"] = np.where(cb.target_ches.str.contains("|".join(BOUND)),
                      "salience / dissent / blurring", "position")
cb = cb.sort_values("skill")
fig, ax = plt.subplots(figsize=(5.2, 7.2))
colors = {"position": ACCENT, "salience / dissent / blurring": "#b0b0ab"}
for kind, sub in cb.groupby("kind"):
    ax.scatter(sub.skill, sub.target_ches, s=14, color=colors[kind],
               label=kind, zorder=3)
ax.axvline(0, color=INK, lw=0.8)
ax.axvline(.25, color=GRID, lw=0.8, ls="--")
ax.axvline(.10, color=GRID, lw=0.8, ls="--")
ax.text(.25, 72.6, "high ≥ .25", fontsize=7, color=INK, ha="center")
ax.text(.10, 72.6, "mod. ≥ .10", fontsize=7, color=INK, ha="center")
ax.set_xlabel("Skill (1 − RMSE/RMSE$_{dummy}$), out-of-fold")
ax.tick_params(axis="y", labelsize=6)
ax.legend(loc="lower right", fontsize=8, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", color=GRID, lw=0.5)
ax.set_axisbelow(True)
ax.margins(y=0.01)
fig.tight_layout()
fig.savefig(ASSETS / "fig_boundary.pdf", bbox_inches="tight")
plt.close(fig)
print("wrote fig_boundary.pdf")

# ---- Appendix B: all 73 targets -------------------------------------------
tb = cb.sort_values("skill", ascending=False)[[
    "target_ches", "model", "pooling", "n_train", "oof_rmse", "dummy_rmse",
    "skill", "reliability", "conformal_halfwidth"]].rename(columns={
        "target_ches": "Target", "model": "Model", "pooling": "Pooling",
        "n_train": "n", "oof_rmse": "OOF RMSE", "dummy_rmse": "Dummy RMSE",
        "skill": "Skill", "reliability": "Flag",
        "conformal_halfwidth": "90% half-width"})
md_table(tb, ("All 73 CHES targets on the final per-target engine "
              "(selection of @sec-selection): out-of-fold RMSE, skill, "
              "reliability flag, and conformal interval half-width."),
         "tbl-all73", ASSETS / "tbl_all73.md")

# ---- Appendix D: tuning, LOCO, temporal, external --------------------------
tu = pd.read_csv(RM / "stage3/tuning_results.csv")
t_tu = pd.DataFrame({
    "Quantity": ["Mean CV R² (CV-default baseline)", "Mean CV R² (tuned)",
                 "Median RMSE improvement", "Targets improved at α = .05",
                 "Largest gain (RMSE)", "Largest loss (RMSE)"],
    "Value": [f"{tu.baseline_r2_mean.mean():.4f}",
              f"{tu.tuned_r2_mean.mean():.4f}",
              f"{tu.rmse_improvement.median():+.4f}",
              f"{int(((tu.nb_p < .05) & (tu.rmse_improvement > 0)).sum())} of 73 "
              f"(≈ {73*.05:.1f} expected false positives)",
              f"{tu.rmse_improvement.max():+.4f} "
              f"({tu.loc[tu.rmse_improvement.idxmax(), 'target_ches']})",
              f"{tu.rmse_improvement.min():+.4f} "
              f"({tu.loc[tu.rmse_improvement.idxmin(), 'target_ches']})"],
})
md_table(t_tu, ("Nested-CV hyperparameter tuning vs the benchmark's "
                "CV-selected defaults (Nadeau–Bengio corrected paired "
                "tests over the shared 25-fold record)."),
         "tbl-tuning", ASSETS / "tbl_tuning.md")

ls_ = pd.read_csv(RM / "stage3/validation/loco_summary.csv")
fl = ["lrgen", "lrecon", "galtan", "eu_position", "immigrate_policy"]
t_lo = ls_[ls_.target_ches.isin(fl)][[
    "target_ches", "n_countries", "n_held_out_docs", "loco_rmse", "cv_rmse",
    "loco_vs_cv_rmse_ratio", "loco_r2"]].rename(columns={
        "target_ches": "Target", "n_countries": "Countries",
        "n_held_out_docs": "Held-out docs", "loco_rmse": "LOCO RMSE",
        "cv_rmse": "CV RMSE", "loco_vs_cv_rmse_ratio": "Ratio",
        "loco_r2": "LOCO R²"})
summary_row = pd.DataFrame([{
    "Target": "All 73 targets (median)", "Countries": "",
    "Held-out docs": "", "LOCO RMSE": np.nan, "CV RMSE": np.nan,
    "Ratio": ls_.loco_vs_cv_rmse_ratio.median(),
    "LOCO R²": np.nan}])
md_table(pd.concat([t_lo, summary_row], ignore_index=True),
         ("Leave-one-country-out transfer on the flagship axes "
          "(1,952 country-folds in total; ratio = held-out RMSE over "
          "within-CV RMSE)."),
         "tbl-loco", ASSETS / "tbl_loco.md")

import csv
rows = []
with open(RM / "stage3/validation/temporal_results.csv") as f:
    rd = csv.reader(f); header = next(rd)
    # Two layouts: the current fixed 13-column schema (header has "rmse"),
    # and the legacy ragged file (8-column header; skip rows have 8 fields,
    # evaluated rows 13 fields in the fixed-schema order).
    fixed = "rmse" in header
    cols = (header if fixed else
            ["target_ches", "model", "pooling", "train_end", "test_start",
             "n_train", "n_test", "rmse", "mae", "mean_error", "r2",
             "y_test_std", "skip_reason"])
    for row in rd:
        r = dict(zip(cols, row))
        if r.get("skip_reason") or len(row) == 8:
            continue
        rows.append(dict(target=r["target_ches"], n_train=int(r["n_train"]),
                         n_test=int(r["n_test"]), rmse=float(r["rmse"]),
                         mean_error=float(r["mean_error"]), r2=float(r["r2"])))
te = pd.DataFrame(rows)
te["cv_rmse"] = te.target.map(tu.set_index("target_ches").tuned_rmse_mean)
te["ratio"] = te.rmse / te.cv_rmse
t_te = te[te.target.isin(fl)][["target", "n_train", "n_test", "rmse",
                               "cv_rmse", "ratio", "r2", "mean_error"]]
t_te.columns = ["Target", "n train (≤2014)", "n test (2017+)", "RMSE",
                "CV RMSE", "Ratio", "R²", "Mean error (y − ŷ)"]
med = pd.DataFrame([{"Target": f"All {len(te)} evaluable targets (median)",
                     "n train (≤2014)": "", "n test (2017+)": "",
                     "RMSE": np.nan, "CV RMSE": np.nan,
                     "Ratio": te.ratio.median(), "R²": np.nan,
                     "Mean error (y − ŷ)": np.nan}])
md_table(pd.concat([t_te, med], ignore_index=True),
         ("Temporal holdout (train ≤ 2014, test ≥ 2017). Positive mean "
          "error: observed positions sit to the right of / above the "
          "frozen model's predictions."),
         "tbl-temporal", ASSETS / "tbl_temporal.md")

ex = pd.read_csv(RM / "stage3/validation/external_correlations_oof.csv")
label = {"ches_country": "CHES countries", "non_ches_country":
         "never-surveyed", "ches_la": "Latin America (CHES-LA)"}
ex["Group"] = ex.group.map(label)
ex["Benchmark"] = (ex.benchmark.str.replace("gps_", "GPS ")
                   .str.replace("vparty_", "V-Party ")
                   .str.replace("chesla_.*", "CHES-LA", regex=True))
keep = ex[~ex.benchmark.str.startswith("chesla") |
          ex.target.isin(["lrgen", "lrecon", "galtan", "immigrate_policy",
                          "spendvtax", "religious_principles"])]
t_ex = keep[["Benchmark", "target", "Group", "n", "pearson", "spearman"]]
t_ex.columns = ["Benchmark", "CHES target", "Group", "n", "Pearson",
                "Spearman"]
md_table(t_ex.sort_values(["Benchmark", "CHES target", "Group"]),
         ("External benchmark correlations (out-of-fold predictions for "
          "labeled documents; CHES-LA shown for six core targets, full "
          "set in the replication files)."),
         "tbl-external", ASSETS / "tbl_external.md")

print("done.")
