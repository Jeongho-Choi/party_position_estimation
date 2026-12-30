# Strand 3 — Transformers and LLMs for political text analysis
(verified by search agent, 2026-12-06; 17 entries; citation corrections at
bottom — most importantly ManifestoBERTa = Burst et al. 2024 versioned DOI)

## A. Foundations (NLP)

1. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT:
   Pre-training of deep bidirectional transformers for language
   understanding. *NAACL-HLT 2019*, 4171-4186.
   https://doi.org/10.18653/v1/N19-1423
   Masked-LM pretrain-then-fine-tune paradigm; feature-based BERT trails
   fine-tuned BERT only slightly on NER (gap is task-dependent). — Origin
   of the two usage modes our design compares: frozen extraction vs
   fine-tuning.

2. Conneau, A., Khandelwal, K., Goyal, N., Chaudhary, V., Wenzek, G.,
   Guzmán, F., Grave, E., Ott, M., Zettlemoyer, L., & Stoyanov, V. (2020).
   Unsupervised cross-lingual representation learning at scale. *ACL 2020*,
   8440-8451. https://doi.org/10.18653/v1/2020.acl-main.747
   XLM-R (base/large), 2.5TB CommonCrawl, 100 languages; one multilingual
   encoder matches monolingual models. — Our frozen baseline AND
   ManifestoBERTa's exact source checkpoint; makes the pooled unit possible.

3. Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings
   using Siamese BERT-networks. *EMNLP-IJCNLP 2019*, 3982-3992.
   https://doi.org/10.18653/v1/D19-1410
   Naive pooling of vanilla BERT yields poor sentence embeddings. —
   Motivates our pooling axis (mean/cls); standard caveat for
   frozen-encoder document vectors.

## B. Domain-adapted / fine-tuned transformers in political science

4. Burst, T., Lehmann, P., Franzmann, S., Al-Gaddooa, D., Ivanusch, C.,
   Regel, S., Riethmüller, F., Weßels, B., & Zehnter, L. (2024).
   manifestoberta (Version 56topics.sentence.2024.1.1) [Computer software].
   WZB / Göttinger Institut für Demokratieforschung.
   https://doi.org/10.25522/manifesto.manifestoberta.56topics.sentence.2024.1.1
   THE exact model our pipeline uses (verified vs HF model card:
   xlm-roberta-large fine-tuned on ~1.7M Manifesto Corpus statements,
   56-topic Handbook-4 scheme). NO peer-reviewed companion paper exists —
   the versioned DOI IS the citation; "Laurer et al." is a WRONG
   attribution (that is the separate BERT-NLI paper, entry 5). — The
   fine-tuned arm of our headline comparison.

5. Laurer, M., van Atteveldt, W., Casas, A., & Welbers, K. (2024). Less
   annotating, more classifying: Addressing the data scarcity issue of
   supervised machine learning with deep transfer learning and BERT-NLI.
   *Political Analysis, 32*(1), 84-100. https://doi.org/10.1017/pan.2023.20
   NLI reformulation lets pre-fine-tuned BERT reach supervised performance
   with few annotations. — Canonizes "reuse someone else's fine-tuning";
   we quantify what inherited domain fine-tuning is worth.

6. Timoneda, J. C., & Vallejo Vera, S. (2025). BERT, RoBERTa, or DeBERTa?
   Comparing performance across transformer models in political science
   text. *The Journal of Politics, 87*(1). https://doi.org/10.1086/730737
   [pages UNVERIFIED]
   Encoder-variant benchmark on political classification; domain-adaptive
   pretraining helps; XLM-R dominates cross-lingually. — Closest existing
   polisci benchmark, but compares ARCHITECTURES on classification; we
   hold the checkpoint fixed and isolate domain fine-tuning on a
   continuous expert-survey target.

7. Widmann, T., & Wich, M. (2023). Creating and comparing dictionary, word
   embedding, and transformer-based models to measure discrete emotions in
   German political text. *Political Analysis, 31*(4), 626-641.
   https://doi.org/10.1017/pan.2022.15 (issue year 2023, NOT 2022)
   Three representation generations benchmarked; transformers win. — The
   template for our representation-ladder design, but single-language,
   single-construct, classification; we generalize to 73 continuous
   targets, 28 languages, full model grid.

## C. Cross-lingual / cross-domain transfer in political science

8. Licht, H. (2023). Cross-lingual classification of political texts using
   multilingual sentence embeddings. *Political Analysis, 31*(3), 366-379.
   https://doi.org/10.1017/pan.2022.29
   Frozen multilingual sentence embeddings rival MT+BoW pipelines, incl.
   transfer to unseen languages. — Polisci warrant for the pooled unit and
   frozen-encoder-as-feature practice; our results stress-test what it
   leaves on the table.

9. Osnabrügge, M., Ash, E., & Morelli, M. (2023). Cross-domain topic
   classification for political texts. *Political Analysis, 31*(1), 59-80.
   https://doi.org/10.1017/pan.2021.37
   Train on CMP-coded manifestos, transfer to parliamentary speeches. —
   Establishes CMP annotations as a transferable supervision source: the
   logic by which ManifestoBERTa's fine-tuning transfers to CHES
   prediction.

10. Wang, Y. (2023). Topic classification for political texts with
    pretrained language models. *Political Analysis, 31*(4), 662-668.
    https://doi.org/10.1017/pan.2023.3
    Small in-domain fine-tuning beats large cross-domain training (~27%).
    — Clearest prior polisci evidence that fine-tuning dominates
    transfer-without-adaptation; we give that claim its cleanest causal
    form (same checkpoint) and extend it to continuous scaling.

## D. Transformer-based party position measurement (closest competitors)

11. Nguyen, H. H. V. (2026). A sentiment-based approach to measuring
    multidimensional party positions using transformer. *PSRM*. First
    View, 1-17 (online 2026-11-19). https://doi.org/10.1017/psrm.2026.10145
    ContextScale: ensemble of fine-tuned XLM-R models + supervised
    dimension reduction; positions from sentiment toward policy topics;
    data for 17 Western democracies. — Nearest neighbor (XLM-R on
    manifestos -> positions) but a bespoke end-to-end architecture; our
    contribution is orthogonal: the systematic benchmark such methods can
    be evaluated against.

12. Le Mens, G., & Gallego, A. (2025). Positioning political texts with
    large language models by asking and averaging. *Political Analysis*.
    Advance online (2025-01-27). https://doi.org/10.1017/pan.2024.29
    [vol/pages UNVERIFIED]
    LLM chunk scoring + averaging; r > .90 vs expert/crowd/roll-call
    benchmarks. — Headline LLM alternative; Appendix B comparator; also
    the method our contamination-controlled appendix audits (LLM may have
    seen CHES + manifestos in pretraining).

## E. LLM annotation and its validity problems

13. Gilardi, F., Alizadeh, M., & Kubli, M. (2023). ChatGPT outperforms
    crowd workers for text-annotation tasks. *PNAS, 120*(30), e2305016120.
    https://doi.org/10.1073/pnas.2305016120
    Zero-shot ChatGPT beats MTurk (~25 pp) at ~1/30 cost. — Mainstreamed
    LLM annotation; motivates Appendix B; its benchmark-accuracy framing
    is what contamination critiques complicate.

14. Ornstein, J. T., Blasingame, E. N., & Truscott, J. S. (2025). How to
    train your stochastic parrot: Large language models for political
    texts. *PSRM, 13*(2), 264-281. https://doi.org/10.1017/psrm.2024.64
    Few-shot prompting ~ expert/crowd coding for sentiment, scaling,
    topics. — With entry 12, defines the prompting paradigm we benchmark
    against; neither compares systematically vs tuned supervised
    representations — our gap.

15. Törnberg, P. (2024). Large language models outperform expert coders
    and supervised classifiers at annotating political social media
    messages. *Social Science Computer Review*. Advance online.
    https://doi.org/10.1177/08944393241286471 [print listed 43(6) 2025;
    year of record ambiguous]
    GPT-4 beats BERT/crowd/experts at inferring political affiliation of
    tweets. — Strongest "LLMs win" claim, but affiliation of known
    politicians is exactly where memorized world knowledge can drive
    accuracy; sharpens the need for our masked obscure-party design.

## F. Contamination / memorization critiques (motivating the masked appendix)

16. Palmer, A., Smith, N. A., & Spirling, A. (2024). Using proprietary
    language models in academic research requires explicit justification.
    *Nature Computational Science, 4*(1), 2-3.
    https://doi.org/10.1038/s43588-023-00585-1
    Closed models: irreproducibility, unfalsifiable contamination,
    instability. — Grounds the appendix's open-model arm (Llama on Argon)
    and treating training-data opacity as a first-order threat.

17. Halterman, A., & Keith, K. A. (2026). Codebook LLMs: Evaluating LLMs
    as measurement tools for political science concepts. *Political
    Analysis, 34*, 188-204. https://doi.org/10.1017/pan.2025.10017
    LLMs fail substantially at applying real codebooks zero-shot;
    explicitly flags the Manifesto corpus + codebook as "available on the
    internet and likely present in LLM pre-training data". — Most direct
    published statement that manifesto texts + codings sit in LLM training
    data; CHES is equally public, so LLM "prediction" of CHES may be
    recall — the exact confound our masked vs unmasked + obscure-party
    appendix isolates. Agent found NO dedicated 2024-2026 audit of
    contamination in LLM party-position scores (general surveys exist,
    e.g. arXiv:2404.00699, not polisci-specific) — genuinely open,
    strengthening the appendix's novelty claim.

## Strand synthesis (agent's)

Three waves: (1) NLP supplied encoders (Devlin; Conneau) and the
frozen-representations-need-care insight (Reimers & Gurevych). (2)
Political science absorbed them as classifiers: transformers beat
dictionaries/embeddings (Widmann & Wich), frozen multilingual embeddings
enable cross-lingual supervision (Licht), CMP labels transfer
(Osnabrügge), and in scattered task-specific results in-domain
fine-tuning beats transfer-without-adaptation (Wang; Laurer; Timoneda &
Vallejo Vera). (3) Generative LLMs promised measurement without training
(Gilardi; Törnberg; Ornstein; Le Mens & Gallego), shadowed by
reproducibility/contamination objections (Palmer; Halterman & Keith).
MISSING — our paper: a systematic fair-protocol benchmark on a continuous
expert-survey target crossing the whole representation ladder with units
and regressors under identical CV, isolating the fine-tuning effect
causally (same checkpoint, paired, significance-tested), plus the masked
LLM appendix auditing the contamination question left unexamined for
party-position measurement.

## Citation corrections vs the task brief
(a) ManifestoBERTa is NOT Laurer et al. — cite Burst et al. 2024 versioned
model DOI; Laurer et al. 2024 is the separate BERT-NLI PA paper.
(b) Widmann & Wich is 2023 (PA 31(4)), not 2022.
(c) Le Mens & Gallego: Political Analysis, online Jan 2025,
DOI 10.1017/pan.2024.29.
(d) Nguyen: PSRM First View 2026, DOI 10.1017/psrm.2026.10145.
(e) Ornstein et al.: PSRM 2025, 13(2), 264-281, DOI 10.1017/psrm.2024.64.
