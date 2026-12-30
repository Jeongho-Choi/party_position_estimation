# Strand 2 — Word embeddings in political science + cross-lingual methods
(verified by search agent, 2026-12-06; all entries web-verified against
publisher pages / ACL Anthology / Cambridge Core)

## A. Foundational static embeddings (our Tier 2 base vectors)

1. Mikolov, T., Sutskever, I., Chen, K., Corrado, G. S., & Dean, J. (2013).
   Distributed representations of words and phrases and their
   compositionality. *Advances in Neural Information Processing Systems,
   26*, 3111-3119. arXiv:1310.4546 (no DOI, NeurIPS proceedings).
   Skip-gram word2vec with negative sampling; made corpus-scale embedding
   training feasible. — Common ancestor of Tier 2; cite for the
   prediction-based embedding paradigm.

2. Pennington, J., Socher, R., & Manning, C. D. (2014). GloVe: Global
   vectors for word representation. *EMNLP 2014*, 1532-1543.
   https://doi.org/10.3115/v1/D14-1162
   Log-bilinear model on the global co-occurrence matrix; one of the two
   standard pretrained families in social science. — Base of GloVe-Wiki
   and ALC-GloVe.

3. Bojanowski, P., Grave, E., Joulin, A., & Mikolov, T. (2017). Enriching
   word vectors with subword information. *TACL, 5*, 135-146.
   https://doi.org/10.1162/tacl_a_00051
   Character n-gram subword vectors; handles OOV/rare words, matters for
   morphologically rich languages. — fastText architecture under four of
   our families; why fastText has no OOV drop (vs GloVe / .vec-only
   aligned release), measured via embedding_coverage.

4. Grave, E., Bojanowski, P., Gupta, P., Joulin, A., & Mikolov, T. (2018).
   Learning word vectors for 157 languages. *LREC 2018*. ACL Anthology
   L18-1550; arXiv:1802.06893 (no DOI).
   Pretrained fastText for 157 languages (Wiki + Common Crawl, CBOW with
   position weights); de facto default multilingual static vectors. —
   Exact source of fastText-CC+Wiki; the set Wirsching et al. retrain.

## B. Cross-lingual alignment (shared-space tier / pooled unit)

5. Lample, G., Conneau, A., Ranzato, M., Denoyer, L., & Jégou, H. (2018).
   Word translation without parallel data. *ICLR 2018*. arXiv:1710.04087
   (no DOI; cite per ICLR author order).
   Adversarial alignment of monolingual spaces without parallel data;
   introduces CSLS; released as MUSE. — Foundation of the aligned concept;
   origin of CSLS which RCSLS optimizes directly.

6. Joulin, A., Bojanowski, P., Mikolov, T., Jégou, H., & Grave, E. (2018).
   Loss in translation: Learning bilingual word mapping with a retrieval
   criterion. *EMNLP 2018*, 2979-2984. https://doi.org/10.18653/v1/D18-1330
   RCSLS: optimizes the CSLS retrieval criterion directly; SOTA bilingual
   lexicon induction; 44-language aligned wiki-fastText distributed on
   fasttext.cc. — Exact source of aligned-fastText, the only static family
   where pooled training is possible; our wiki(pooled) vs aligned(pooled)
   contrast tests this method's added value.

## C. Political-science validation and inference

7. Rheault, L., & Cochrane, C. (2020). Word embeddings for the analysis of
   ideological placement in parliamentary corpora. *Political Analysis,
   28*(1), 112-133. https://doi.org/10.1017/pan.2019.26
   Party/speaker vectors on UK/CA/US parliamentary corpora correlate with
   expert and roll-call benchmarks; monolingual, unsupervised/geometric. —
   Canonical "embeddings -> positions" precedent our benchmark generalizes.

8. Rodriguez, P. L., & Spirling, A. (2022). Word embeddings: What works,
   what doesn't, and how to tell the difference for applied research.
   *The Journal of Politics, 84*(1), 101-115. https://doi.org/10.1086/715162
   Systematic benchmark of embedding hyperparameters with human
   evaluation; pretrained publicly available vectors suffice for most
   applied purposes. — Closest methodological template (fair-comparison
   benchmark), but monolingual/English/intrinsic; its pretrained-is-enough
   result is the prior behind our frozen-encoder design.

9. Khodak, M., Saunshi, N., Liang, Y., Ma, T., Stewart, B., & Arora, S.
   (2018). A la carte embedding: Cheap but effective induction of semantic
   feature vectors. *ACL 2018*, 12-22. https://doi.org/10.18653/v1/P18-1002
   ALC: induce a word's embedding from averaged context vectors corrected
   by a learned linear transform; designed for rare words/n-grams. —
   Method behind Tier 3a; our null is a boundary condition (ALC was built
   for rare-feature induction, not document aggregation).

10. Rodriguez, P. L., Spirling, A., & Stewart, B. M. (2023). Embedding
    regression: Models for context-specific description and inference.
    *APSR, 117*(4), 1255-1274. https://doi.org/10.1017/S0003055422001228
    conText: group-specific ALC embeddings as regression outcome,
    permutation inference; made ALC the polisci standard for
    contextualized static embeddings. — Why ALC belongs in a
    field-coverage taxonomy; our document-level null does not contradict
    their term-level use case — frame it that way.

11. Wirsching, E. M., Rodriguez, P. L., Spirling, A., & Stewart, B. M.
    (2025). Multilanguage word embeddings for social scientists:
    Estimation, inference, and validation resources for 157 languages.
    *Political Analysis, 33*(2), 156-163. https://doi.org/10.1017/pan.2024.17
    (Letter; online 2024-12-27.)
    Releases Wikipedia-trained fastText retrain + multilanguage ALC
    (fastText & GloVe), prebuilt for 40 languages (alcembeddings.org);
    reconstruction validation (~0.77 / ~0.67 mean cosine); "multilanguage"
    = many per-language resources, NOT one shared space. — Direct source
    of four of our families; intrinsic validation only, no downstream
    predictive benchmark — the gap we fill.

## D. Applied aligned/cross-lingual work

12. Glavaš, G., Nanni, F., & Ponzetto, S. P. (2017). Unsupervised
    cross-lingual scaling of political texts. *EACL 2017 (short)*,
    688-693. ACL Anthology E17-2109 (no DOI).
    First shared-space cross-lingual party scaling; validated against the
    2002 CHES wave, 25 parties, 5 languages; beats frequency methods. —
    Closest precursor to our pooled unit + CHES benchmark, but
    unsupervised, one dimension, one wave; we are the systematic version.

13. Chan, C. H., Zeng, J., Wessler, H., Jungblut, M., Welbers, K.,
    Bajjalieh, J. W., van Atteveldt, W., & Althaus, S. L. (2020).
    Reproducible extraction of cross-lingual topics (rectr).
    *Communication Methods and Measures, 14*(4), 285-305.
    https://doi.org/10.1080/19312458.2020.1812555
    Aligned embeddings + language-effect removal + GMM topic model; R
    package rectr. — Evidence aligned static embeddings are in active
    social-science use (topics, not scaling).

14. Licht, H. (2023). Cross-lingual classification of political texts
    using multilingual sentence embeddings. *Political Analysis, 31*(3),
    366-379. https://doi.org/10.1017/pan.2022.29
    Multilingual sentence-transformer embeddings transfer classifiers to
    unseen languages, rivaling machine-translation pipelines at lower
    cost; manifesto-sentence benchmarks. — Most prominent recent
    endorsement of shared-space multilingual representations; sentence
    classification, not continuous expert-survey scaling.

## Strand synthesis (agent's)

NLP supply side: dense vectors (1,2), subword + massive multilingual
coverage (3,4), cross-lingual alignment (5,6), cheap contextualization
(9). Polisci demand side: ideology validation (7), design benchmarking
with pretrained-suffices result (8), ALC institutionalized (10) and
extended to 157 languages (11); a thinner applied line uses shared spaces
cross-lingually (12,13,14). NOT yet known — our claims: (1) no systematic
benchmark of these families against each other for supervised prediction
of expert-survey positions; (2) ALC's value never tested at the
document-aggregation level (we find ~nothing); (3) no one has isolated
shared-space vs larger-n as the source of pooled gains (our
aligned-vs-unaligned negative-control contrast appears to be the first);
(4) RCSLS aligned vectors have essentially no published political-science
application for position scaling despite being free and 44-language.
