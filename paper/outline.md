# Outline — methods/benchmark paper (Political Analysis / PSRM)

Working title: "What Works for Measuring Party Positions from Text? A
Multilingual Benchmark of Representations, Training Units, and Models
against Expert Surveys"

RQ: Which combination of (text representation) x (training unit) x
(supervised model) best recovers expert-survey party positions from
manifestos, and which design choices actually matter?

Contributions (in order of emphasis):
1. The first systematic, leakage-controlled benchmark of the full
   text-to-position pipeline against expert surveys: 23 representations x
   3 training units x 10 models x 73 CHES targets x 28 languages
   (1.82M candidate evaluations; paired fold-level inference throughout).
2. Two clean single-factor attributions: domain fine-tuning (ManifestoBERTa
   vs frozen XLM-R-large, same checkpoint) is decisive; lightweight
   contextualization (ALC vs own base vectors) contributes ~nothing.
3. Shared-space pooling: one multilingual model suffices — with unaligned
   pooled runs as pre-registered-style negative controls proving the
   mechanism.
4. Boundary result: dissent/blur/salience targets are near-unpredictable
   from manifestos — manifestos state positions, not internal politics.
5. (Product, previewed; full release = companion paper) CHES-calibrated
   scores with conformal intervals, 2.4-3.6x CHES coverage.

## Section plan (~10,000 words)

1. Introduction (~1,200 w)
   - Hook: 20 years of text scaling, still no answer to "what should an
     applied researcher actually use?"
   - Supervised anchoring vs unsupervised scaling (conflict-driven
     assumption critique, Nguyen 2026)
   - Preview design + findings + product

2. Measuring party positions from text (~1,800 w; lit review)
   2.1 Unsupervised scaling and its assumptions (Wordscores, Wordfish,
       Wordshoal; Lowe; conflict-driven critique)
   2.2 From counts to embeddings to transformers (R&C 2020,
       Rodriguez-Spirling 2022, ALC, ManifestoBERTa, Licht, LLM scoring +
       contamination worry)
   2.3 Expert surveys as the calibration target (CHES; reliability;
       di Cocco-Monechi cautionary tale -> leakage discipline)
   2.4 The gap: no systematic pipeline benchmark vs expert surveys

3. Design (~2,200 w)
   3.1 Data: CMP manifestos x CHES 1999-2024 (stack + PartyFacts matching;
       924 labeled training docs, 73 targets, 28 languages)
   3.2 Axis A: 23 representations (taxonomy table; cumulative BoW ladder;
       static tier = families-in-use framing, confounds acknowledged;
       clean pairs by construction)
   3.3 Axis B: training units (language / country-language / pooled;
       shared-space eligibility; negative controls)
   3.4 Axis C: 10 models (simple->flexible ladder; dummy floor; OLS
       expected failure)
   3.5 Protocol: RepeatedKFold 5x5, min-n screen, train-only vocabulary/
       TF-IDF (leakage), skill scores, Nadeau-Bengio paired tests
       (identical fold partitions by fixed seed)

4. Results (~2,500 w)
   4.1 The grid at a glance (representation main effects; model main
       effects; Table: top combos)
   4.2 Fine-tuning vs contextualization (matched pairs + flagship NB tests;
       Figure)
   4.3 Training units: pooled wins only in shared space (negative controls)
   4.4 What manifestos can and cannot reveal (position vs dissent/blur/
       salience)
   4.5 Flagship profile + expert-reliability ceiling (65-74% of attainable)

5. From benchmark to measurement (~1,200 w)
   5.1 Per-target selection rule (paired-test, fallback ridge) [done]
   5.2 Tuning [PLACEHOLDER S3-TUNE]
   5.3 Validation: LOCO [PLACEHOLDER S3-LOCO], temporal [PLACEHOLDER
       S3-TEMP], external benchmarks [PLACEHOLDER S3-EXT]
   5.4 Conformal intervals + coverage extension (2,255 / 3,290 party-years)
       [PLACEHOLDER S3-FINAL where numbers pending]

6. Discussion & guidance (~900 w)
   - Practical recipe for applied researchers
   - Scope conditions; what remains with experts
   - Appendix roadmap (end-to-end fine-tuning; masked LLM scoring)

7. Conclusion (~400 w)

Appendices (paper): A detailed data construction; B full grid tables;
C robustness (match_avg; cls pooling; per-language); D placeholders for
Stage-3 detail.
