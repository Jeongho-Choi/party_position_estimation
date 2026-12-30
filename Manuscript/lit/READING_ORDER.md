# Reading order — from scratch to lit review (2026-12-30)

Seven blocks, each building on the one before. ★ = core (read in full);
others = skim for the one point noted. Full references: strand1–5 files in
this folder; [new] = found 2026-12-30, not yet in references.bib.

Each block ends with the lit-review question it should let you answer.

## Block 1 — How party positions have been measured from text (week 1)
1. ★ Laver, Benoit & Garry (2003) — Wordscores: supervised scaling with reference texts. The ancestor of this project's design.
2. ★ Slapin & Proksch (2008) — Wordfish: the unsupervised alternative.
3. ★ Grimmer & Stewart (2013) — "validate, validate, validate"; why unsupervised scales may not measure ideology.
4. Proksch & Slapin (2010) — what Wordfish actually picks up in EP speeches.
5. Bruinsma & Gemenis (2019) — Wordscores fails multilingual expert validation.
6. Le Mens & Gallego (2025) — the LLM version of positioning texts (preview of block 6).

Question answered: why learn positions from text with external labels, rather than scale them unsupervised?

## Block 2 — What we are predicting: expert surveys and the CMP (week 1–2)
7. ★ Benoit & Laver (2007) — expert surveys vs. manifesto measures.
8. ★ Marks, Hooghe, Steenbergen & Bakker (2007) — cross-validating CHES against other measures.
9. ★ Mikhaylov, Laver & Benoit (2012) — CMP coder reliability: why CMP codes are neither target nor feature.
10. Steenbergen & Marks (2007) — evaluating expert judgments.
11. Jolly et al. (2022) — the CHES trend file you actually use.
12. Lindstädt, Proksch & Slapin (2020) — when experts disagree.
13. Curini (2010) [new] — experts' own ideology biases placements.
14. de la Cerda et al. (2026) [new] — are expert placements comparable across countries? (check details before citing)

Question answered: why CHES is the target, and how much of the error is in the target itself.

## Block 3 — Supervised learning as measurement and fair evaluation (week 2)
15. ★ Grimmer, Roberts & Stewart (2022), *Text as Data* — supervised-learning and validation chapters only.
16. ★ Di Cocco & Monechi (2022) + ★ Jankowski & Huber (2023) — read as a pair: the exchange that sets the validation bar (circular labels, leakage, baselines).
17. ★ Kapoor & Narayanan (2023) [new] — leakage taxonomy; justifies party-grouped CV.
18. Peterson & Spirling (2018) — classification accuracy as a measure.
19. Seimel (2026) [new] — random vs. party-blocked held-out validation in practice.

Question answered: what a fair comparison looks like, and why party-grouped CV is the primary protocol.

## Block 4 — Representations I: word embeddings (week 3)
20. ★ Rheault & Cochrane (2020) — embeddings capture party ideology.
21. ★ Rodriguez & Spirling (2022) — pretrained embeddings are usually enough.
22. ★ Rodriguez, Spirling & Stewart (2023) — "Embedding Regression", built on à la carte (ALC) embeddings; then skim Khodak et al. (2018) for the method and Wirsching et al. (2025) for the vectors you use.
23. Bojanowski et al. (2017) / Grave et al. (2018) — fastText (skim: subwords, 157 languages).
24. Joulin et al. (2018) — RCSLS aligned vectors (skim: one shared cross-lingual space).
25. Licht (2023) — cross-lingual supervision with multilingual encoders (bridges to block 5).

Question answered: what each step of the ladder adds, and which comparisons are clean single-factor ones.

## Block 5 — Representations II: transformers (week 3–4)
26. Devlin et al. (2019), Conneau et al. (2020) — BERT / XLM-R (skim intro + model section only).
27. ★ Burst et al. (2024) — ManifestoBERTa (model card + paper): what CMP fine-tuning did.
28. ★ Nikolaev, Ceron & Padó (2023) [new] — multilingual positioning: label aggregation vs. long-input transformers.
29. ★ Golub & Padó (2026) [new] — newest supervised competitor (temporal split, RILE/GAL-TAN).
30. Laurer et al. (2024) — less annotating, more classifying (fine-tuning effect).
31. Aßenmacher, Sauter & Heumann (2023) [new] — transfer across country/time on manifestos.

Question answered: where this project sits relative to the closest competitors (the paper's gap statement).

## Block 6 — LLMs as measurement instruments (week 4)
32. ★ Gilardi, Alizadeh & Kubli (2023) — the "ChatGPT beats coders" starting point.
33. ★ Benoit et al. (2026, AJPS) [new] — closest competitor to the LLM arm; includes a leakage test.
34. ★ Di Leo et al. (2025) [new] — CHES order from party names alone → need a names-only condition.
35. ★ Palmer, Smith & Spirling (2024) — reproducibility/contamination critique.
36. Halterman & Keith (2026) — Manifesto corpus flagged as contamination-exposed.
37. Bol & Bono (2025) [new] — ChatGPT answers CHES items; where it fails.
38. Caliskan et al. (2025) [new] — LLMs compress extremity (~74%).
39. Törnberg (2024), Ornstein et al. (2025) — skim for best practice in prompting.

Question answered: what the LLM arm must show that existing work hasn't (the contamination design).

## Block 7 — Tools for the methods section (read when writing, not before)
40. Nadeau & Bengio (2003), Bouckaert & Frank (2004) — corrected paired t-test on repeated k-fold.
41. Angelopoulos & Bates (2023) — conformal prediction primer (then Lei et al. 2018).
42. Fong & Tyler (2021), Egami et al. (2023) — using predicted measures downstream.

## Suggested lit-review structure (maps onto the blocks)
1. Measuring party positions: text scaling and its validity problem (B1)
2. Expert surveys as the criterion — and their limits (B2)
3. Supervised measurement and fair evaluation (B3)
4. The representation ladder: embeddings → transformers (B4–B5)
5. LLMs and contamination (B6)
→ Gap: no benchmark crossing representation × training unit × model against CHES under party-grouped CV.

Not yet checked by hand: ECPR paper 82992 (Manifesto + CHES neural net) — possible close competitor.
