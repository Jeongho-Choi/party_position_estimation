# Cross-strand synthesis (Stage-1 deliverable, 2026-12-06)

Five strands, 80 verified entries: strand1_classic_scaling.md (15),
strand2_embeddings.md (14), strand3_transformers.md (17),
strand4_expert_surveys.md (16), strand5_supervised_measurement.md (18).

## The argument the literature assembles

1. WHY SUPERVISED, WHY EXPERT TARGETS (strands 1 + 4).
   Unsupervised scaling recovers whatever dominates lexical variation,
   not necessarily ideology (Proksch & Slapin 2010; Grimmer & Stewart
   2013); Wordscores fails multilingual expert validation (Bruinsma &
   Gemenis 2019); the comparative evidence favors external anchoring
   (Hjorth et al. 2015; Goet 2019). On the target side, expert surveys
   beat manifesto-derived scores in every cross-validation (Marks et al.
   2007; Benoit & Laver 2007; Ecker et al. 2022), CHES is the best-
   validated instrument (Steenbergen & Marks 2007; Hooghe et al. 2010),
   and CMP hand-coding carries quasi-sentence misclassification
   (Mikhaylov et al. 2012) — so: learn CHES from raw text; CMP scales are
   neither target nor feature.

2. WHAT TO LEARN WITH (strands 2 + 3). The representation supply side
   runs word2vec/GloVe/fastText → cross-lingual alignment (RCSLS) → ALC →
   multilingual transformers → domain fine-tuning (ManifestoBERTa = Burst
   et al. 2024 versioned DOI, from XLM-R-large). Political science
   validated pieces in isolation: embeddings correlate with ideology
   (Rheault & Cochrane 2020), pretrained suffices (Rodriguez & Spirling
   2022), ALC institutionalized (Rodriguez et al. 2023; Wirsching et al.
   2025 — intrinsic validation only), frozen multilingual encoders enable
   cross-lingual supervision (Licht 2023), in-domain fine-tuning beats
   transfer-without-adaptation in scattered classification results (Wang
   2023; Laurer et al. 2024; Timoneda & Vallejo Vera 2025). Nobody has
   crossed the ladder against a continuous expert criterion.

3. HOW TO COMPARE FAIRLY (strand 5). The Di Cocco–Monechi / Jankowski–
   Huber exchange defines the validation bar (no circular labels, leakage
   control, informative baselines); Dietterich → Nadeau-Bengio →
   Bouckaert-Frank supplies the inference protocol (corrected paired t on
   repeated k-fold); conformal prediction (Vovk; Lei et al. 2018;
   Randahl et al. 2026 as the polisci precedent) and the downstream-use
   literature (Fong & Tyler 2021; Egami et al. 2023; Knox et al. 2022)
   close the loop from benchmark to usable scores.

4. THE LLM FLANK (strand 3). Prompting-as-measurement works on
   correlational benchmarks (Gilardi 2023; Ornstein et al. 2025; Le Mens
   & Gallego 2025; Törnberg 2024) but is shadowed by reproducibility and
   contamination objections (Palmer et al. 2024); Halterman & Keith
   (2026) explicitly flag the Manifesto corpus as contamination-exposed,
   and no dedicated audit of LLM party-position scores exists — our
   masked appendix's novelty claim.

## Gap statements (verified by the agents as unfilled)
- No systematic benchmark of representation × training-unit × model
  against expert-survey ground truth under one fair CV protocol at scale.
- ALC never tested at the document-aggregation level.
- Shared-space vs larger-n never isolated as the source of pooled gains
  (our aligned-vs-unaligned negative-control design appears first).
- RCSLS aligned vectors essentially unused in polisci position scaling.
- Same-checkpoint isolation of domain fine-tuning (mb vs frozen XLM-R)
  is new for continuous position measurement.
- No contamination audit of LLM party-position scoring.

## Citation rules locked for the draft
- ManifestoBERTa → Burst et al. (2024), versioned model DOI (NOT Laurer).
- Manifesto dataset → cite the 2025a version actually used (author list
  to confirm via mp_cite()).
- Widmann & Wich → 2023. Nguyen → PSRM 2026 First View. Le Mens & Gallego
  → PA advance online 2025. Ornstein et al. → PSRM 2025 13(2).
- CHES → Jolly et al. (2022) + chesdata.eu 2024-wave release notes.
- Nadeau & Bengio → journal version (Machine Learning 2003).
