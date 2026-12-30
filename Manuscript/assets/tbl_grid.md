| Representation | Language | Country-language | Pooled |
|---|---|---|---|
| BoW count (language vocab.) | 0.061 |  |  |
| BoW relfreq (language vocab.) | 0.124 |  |  |
| BoW tf-idf (language vocab.) | 0.137 |  |  |
| BoW count (country vocab.) |  | 0.082 |  |
| BoW relfreq (country vocab.) |  | 0.138 |  |
| BoW tf-idf (country vocab.) |  | 0.151 |  |
| fastText-CC+Wiki | 0.070 | 0.069 | 0.037 |
| fastText-Wiki | 0.116 | 0.126 | 0.052 |
| GloVe-Wiki | 0.085 | 0.088 | 0.037 |
| aligned-fastText | 0.111 | 0.122 | 0.110 |
| ALC-fastText | 0.126 | 0.134 | 0.073 |
| ALC-GloVe | 0.099 | 0.094 | 0.055 |
| XLM-R-large (frozen) | 0.106 | 0.105 | 0.158 |
| ManifestoBERTa | 0.192 | 0.208 | 0.260 |

: Mean skill (1 − RMSE/RMSE~dummy~, averaged over the 73 targets) by representation and training unit; ridge with mean pooling (BoW: its own weighting), match~close~ labels, transformer rows averaged over both chunkings. Empty cells are units a representation cannot form. {#tbl-grid}
