| Representation | Language | Country-language | Pooled |
|---|---|---|---|
| BoW count (language vocab.) | 0.042 |  |  |
| BoW relfreq (language vocab.) | 0.106 |  |  |
| BoW tf-idf (language vocab.) | 0.118 |  |  |
| BoW count (country vocab.) |  | 0.051 |  |
| BoW relfreq (country vocab.) |  | 0.115 |  |
| BoW tf-idf (country vocab.) |  | 0.127 |  |
| fastText-CC+Wiki | 0.052 | 0.041 | 0.039 |
| fastText-Wiki | 0.094 | 0.092 | 0.050 |
| GloVe-Wiki | 0.061 | 0.053 | 0.036 |
| aligned-fastText | 0.089 | 0.084 | 0.122 |
| ALC-fastText | 0.108 | 0.102 | 0.073 |
| ALC-GloVe | 0.075 | 0.063 | 0.055 |
| XLM-R-large (frozen) | 0.093 | 0.090 | 0.179 |
| ManifestoBERTa | 0.166 | 0.163 | 0.270 |

: Mean skill (1 − RMSE/RMSE~dummy~) by representation and training unit: averaged within each target first, then over the 58 targets evaluable in every cell; ridge with mean pooling (BoW: its own weighting), match~close~ labels, transformer rows averaged over both chunkings. Each unit's skill is relative to that unit's own mean baseline (per-language means are a stronger baseline than the pooled mean), so compare rows within a column. Empty cells are units a representation cannot form. {#tbl-grid}
