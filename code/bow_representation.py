"""
Create BOW Train & Test Data (Frequency + TF-IDF) in Python.
CSV-only workflow with PyICU tokenization.
"""

#Package imports:
from __future__ import annotations
from pathlib import Path # cross-platform path handling
from typing import Optional, Tuple
import os
import numpy as np
import pandas as pd
import scipy.sparse as sp
from icu import BreakIterator, Locale
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

#Directory paths:
def get_project_root() -> Path:
    env_root = os.getenv("PPE_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    try:
        return Path(__file__).resolve().parent.parent
    except NameError:
        return Path.cwd()

#Preprocessing parameters
MIN_TF = 5

#Define function
def tokenize(text: str, lang: Optional[str] = None) -> list[str]:
    if not lang:
        raise RuntimeError("Missing language for PyICU tokenization.")
    text = str(text).lower()
    word_iter = BreakIterator.createWordInstance(Locale(lang))
    word_iter.setText(text)
    tokens = []
    start = word_iter.first()
    for end in word_iter:
        raw_token = text[start:end]
        cleaned = "".join(ch for ch in raw_token if ch.isalpha())
        if cleaned:
            tokens.append(cleaned)
        start = end
    return tokens


def save_sparse_csv(
    out_prefix: Path,
    X: sp.csr_matrix,
    y: np.ndarray,
    doc_ids: np.ndarray,
    feature_names: np.ndarray,
) -> None:
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    X = X.tocoo()
    rows = doc_ids[X.row]
    cols = feature_names[X.col]
    x_df = pd.DataFrame({"doc_id": rows, "feature": cols, "value": X.data})
    y_df = pd.DataFrame({"doc_id": doc_ids, "ches_target": y})

    x_df.to_csv(out_prefix.with_suffix(".x.csv"), index=False, encoding="utf-8")
    y_df.to_csv(out_prefix.with_suffix(".y.csv"), index=False, encoding="utf-8")


def trim_by_term_count(dtm: sp.csr_matrix, min_count: int) -> Tuple[sp.csr_matrix, np.ndarray]:
    term_counts = np.asarray(dtm.sum(axis=0)).ravel()
    mask = term_counts >= min_count
    if mask.all():
        return dtm, mask
    trimmed = dtm[:, mask]
    return trimmed, mask


def main() -> None:
    root = get_project_root()
    source = root / "source_data"
    output_dir = root / "rm" / "bow"
    match_close_csv = source / "match_close.csv"
    match_avg_csv = source / "match_avg.csv"
    ches_csv = source / "ches_combine.csv"

    output_dir.mkdir(parents=True, exist_ok=True)

    match_close = pd.read_csv(match_close_csv)
    match_avg = pd.read_csv(match_avg_csv)
    ches_df = pd.read_csv(ches_csv)

    ches_cols = list(ches_df.columns)
    start = ches_cols.index("eu_position")
    end = ches_cols.index("eu_russia")
    target_ches = ches_cols[start : end + 1]
    target_ches = [
        c
        for c in target_ches
        if c not in {"mip_one", "mip_two", "mip_three", "chesversion", "seatperc"}
    ]

    datasets = {
        "match_close": match_close,
        "match_avg": match_avg,
    }

    prob_train_rows = []

    for dataset_name, dataset1 in datasets.items():
        dataset1 = dataset1.copy()
        dataset1 = dataset1[dataset1["text"].notna()]

        split_modes = ["country", "language"]
        for split_mode in split_modes:
            if split_mode == "country":
                group_values = dataset1["country_std"].dropna().unique().tolist()
                group_col = "country_std"
            else:
                group_values = dataset1["language"].dropna().unique().tolist()
                group_col = "language"

            for group_value in group_values:
                data_group = dataset1[dataset1[group_col] == group_value].copy()
                languages = data_group["language"].dropna().unique().tolist()

                for lang in languages:
                    data_subset = data_group[data_group["language"] == lang].copy()
                    language_two = (
                        data_subset["language_norm"].dropna().unique().tolist()
                        if "language_norm" in data_subset.columns
                        else []
                    )
                    language_two = language_two[0] if language_two else None

                    lang_for_tokenizer = language_two or lang
                    if not lang_for_tokenizer:
                        raise RuntimeError("Missing language and language_norm for tokenization.")
                    tokens_base = [tokenize(txt, lang_for_tokenizer) for txt in data_subset["text"].tolist()]
                    doc_ids = data_subset["manifesto_id"].astype(str).to_numpy()

                    tokens_list = tokens_base
                    n_docs = len(tokens_list)
                    vectorizer = CountVectorizer(
                        tokenizer=lambda x: x,
                        preprocessor=lambda x: x,
                        token_pattern=None,
                        lowercase=False
                        # Do not try max_features here; it can remove too many features in small datasets
                    )
                    dtm_count = vectorizer.fit_transform(tokens_list)
                    dtm_count, mask = trim_by_term_count(dtm_count, min_count=MIN_TF)
                    feature_names = vectorizer.get_feature_names_out()[mask]

                    for target in target_ches:
                        if target not in data_subset.columns:
                            continue

                        final_data = data_subset.loc[:, ["manifesto_id", target]].rename(
                            columns={"manifesto_id": "target_doc_id", target: "ches_target"}
                        )
                        final_data = final_data[final_data["target_doc_id"].notna()]
                        final_data["target_doc_id"] = final_data["target_doc_id"].astype(str)
                        target_values = (
                            final_data.set_index("target_doc_id")
                            .reindex(doc_ids)
                            .reset_index()
                        )

                        y = pd.to_numeric(target_values["ches_target"], errors="coerce").to_numpy()
                        train_mask = ~np.isnan(y)
                        test_mask = np.isnan(y)

                        X_train = dtm_count[train_mask]
                        X_test = dtm_count[test_mask]

                        train_number = X_train.shape[0]
                        test_number = X_test.shape[0]
                        total_number = train_number + test_number
                        prob_value = train_number / total_number if total_number > 0 else np.nan

                        prob_train_rows.append(
                            {
                                "dataset": dataset_name,
                                "country": group_value if split_mode == "country" else None,
                                "language": lang,
                                "target_ches": target,
                                "train_number": train_number,
                                "test_number": test_number,
                                "prob_value": prob_value,
                                "split_mode": split_mode,
                            }
                        )

                        if X_train.shape[0] == 0 or X_test.shape[0] == 0:
                            continue

                        dataset_dir = output_dir / split_mode / dataset_name / str(group_value)

                        train_prefix = dataset_dir / f"train_data_{target}_{lang}"
                        test_prefix = dataset_dir / f"test_data_{target}_{lang}"

                        save_sparse_csv(
                            train_prefix, X_train, y[train_mask], doc_ids[train_mask], feature_names
                        )
                        save_sparse_csv(
                            test_prefix, X_test, y[test_mask], doc_ids[test_mask], feature_names
                        )

                        tfidf_transformer = TfidfTransformer()
                        X_train_tfidf = tfidf_transformer.fit_transform(X_train)
                        X_test_tfidf = tfidf_transformer.transform(X_test)

                        train_prefix_tfidf = dataset_dir / f"train_data_{target}_{lang}_tfidf"
                        test_prefix_tfidf = dataset_dir / f"test_data_{target}_{lang}_tfidf"

                        save_sparse_csv(
                            train_prefix_tfidf,
                            X_train_tfidf,
                            y[train_mask],
                            doc_ids[train_mask],
                            feature_names,
                        )
                        save_sparse_csv(
                            test_prefix_tfidf,
                            X_test_tfidf,
                            y[test_mask],
                            doc_ids[test_mask],
                            feature_names,
                        )

    prob_train_all = pd.DataFrame(prob_train_rows)
    prob_train_all.to_csv(output_dir / "train_test_coverage.csv", index=False)


if __name__ == "__main__":
    main()
