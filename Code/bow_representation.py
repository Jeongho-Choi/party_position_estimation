"""
Create BOW Train & Test Data (Frequency + TF-IDF) in Python.
CSV-only workflow with PyICU tokenization.
"""

#Package imports:
from __future__ import annotations
from pathlib import Path # cross-platform path handling
from typing import Optional
import os
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp
from icu import BreakIterator, Locale
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from paths import PROCESSED, RM  # Data/Raw, Data/Processed, Data/Processed/rm


def log(msg: str) -> None:
    """Flush print for Argon monitoring."""
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)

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


def save_dense_csv(
    out_prefix: Path,
    X: sp.csr_matrix,
    y: np.ndarray,
    doc_ids: np.ndarray,
    feature_names: np.ndarray,
) -> None:
    """
    Save DTM in dense (wide) format.

    X file format: doc_id, feature1, feature2, ...
    Y file format: doc_id, ches_target

    This ensures Train and Test have the same column order (vocabulary alignment).
    Test y files contain NaN values (no labels), but are needed for coverage accounting.
    """
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    # Convert sparse to dense DataFrame with feature names as columns
    x_dense = X.toarray()
    x_df = pd.DataFrame(x_dense, columns=feature_names)
    x_df.insert(0, "doc_id", doc_ids)

    y_df = pd.DataFrame({"doc_id": doc_ids, "ches_target": y})

    x_df.to_csv(out_prefix.with_suffix(".x.csv"), index=False, encoding="utf-8")
    y_df.to_csv(out_prefix.with_suffix(".y.csv"), index=False, encoding="utf-8")


def main() -> None:
    log("bow_representation starting")
    root = get_project_root()
    source = PROCESSED
    output_dir = RM / "bow"
    match_close_csv = source / "match_close.csv"
    match_avg_csv = source / "match_avg.csv"
    ches_csv = source / "ches_combine.csv"

    output_dir.mkdir(parents=True, exist_ok=True)

    log(f"loading datasets from {source}")
    match_close = pd.read_csv(match_close_csv)
    match_avg = pd.read_csv(match_avg_csv)
    ches_df = pd.read_csv(ches_csv)
    log(f"loaded match_close={len(match_close)}, match_avg={len(match_avg)}, ches={len(ches_df)}")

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

    total_saved = 0
    for dataset_name, dataset1 in datasets.items():
        log(f"processing dataset={dataset_name}")
        dataset1 = dataset1.copy()
        dataset1 = dataset1[dataset1["text"].notna()]

        split_modes = ["country", "language"]
        for split_mode in split_modes:
            log(f"  split_mode={split_mode}")
            if split_mode == "country":
                # countryname (CMP side) exists for EVERY manifesto; the old
                # country_std came from the CHES join and was NaN on unlabeled
                # docs, which silently excluded most test documents from
                # country-mode groups.
                group_values = dataset1["countryname"].dropna().unique().tolist()
                group_col = "countryname"
            else:
                group_values = dataset1["language"].dropna().unique().tolist()
                group_col = "language"

            for group_idx, group_value in enumerate(group_values):
                log(f"    [{group_idx+1}/{len(group_values)}] group={group_value}")
                data_group = dataset1[dataset1[group_col] == group_value].copy()

                # country mode: one country may have multiple languages
                # language mode: group_value IS the language, so only one iteration
                if split_mode == "country":
                    languages = data_group["language"].dropna().unique().tolist()
                else:
                    languages = [group_value]  # language mode: group_value == lang

                for lang in languages:
                    if split_mode == "country":
                        data_subset = data_group[data_group["language"] == lang].copy()
                    else:
                        data_subset = data_group  # already filtered by language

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
                    vectorizer = CountVectorizer(
                        tokenizer=lambda x: x,
                        preprocessor=lambda x: x,
                        token_pattern=None,
                        lowercase=False
                        # Do not try max_features here; it can remove too many features in small datasets
                    )
                    # Tokenize/count ALL docs once for efficiency. This full fit
                    # leaks nothing by itself: the per-target vocabulary below is
                    # restricted to columns passing MIN_TF on TRAIN counts only,
                    # which is equivalent to fitting the vectorizer on train docs
                    # and transforming test docs under the fixed train vocabulary.
                    try:
                        dtm_all = vectorizer.fit_transform(tokens_list)
                    except ValueError as e:
                        if "empty vocabulary" in str(e).lower():
                            print(
                                f"[bow] skip group={group_value} lang={lang}: empty vocabulary before MIN_TF"
                            )
                            continue
                        raise
                    feature_names_all = vectorizer.get_feature_names_out()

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

                        # Train-only vocabulary: keep terms reaching MIN_TF on
                        # train documents alone, so test text never influences
                        # which features exist (policy: fixed train vocabulary,
                        # test-only unseen terms ignored).
                        train_term_counts = np.asarray(
                            dtm_all[train_mask].sum(axis=0)
                        ).ravel()
                        vocab_mask = train_term_counts >= MIN_TF
                        if train_mask.any() and not vocab_mask.any():
                            print(
                                f"[bow] skip group={group_value} lang={lang} target={target}: "
                                f"empty train vocabulary after MIN_TF={MIN_TF}"
                            )
                            continue
                        feature_names = feature_names_all[vocab_mask]
                        dtm_target = dtm_all[:, vocab_mask]

                        X_train = dtm_target[train_mask]
                        X_test = dtm_target[test_mask]

                        train_number = X_train.shape[0]
                        test_number = X_test.shape[0]
                        total_number = train_number + test_number
                        prob_value = train_number / total_number if total_number > 0 else np.nan

                        for bow_method in ("count", "relfreq", "tfidf"):
                            prob_train_rows.append(
                                {
                                    "feature_type": "bow",
                                    "dataset": dataset_name,
                                    "split_mode": split_mode,
                                    "country": group_value if split_mode == "country" else None,
                                    "language": lang,
                                    "target_ches": target,
                                    "method": bow_method,
                                    "train_number": train_number,
                                    "test_number": test_number,
                                    "vocab_size": len(feature_names),
                                    "total_tokens": sum(len(t) for t in tokens_list),
                                    "embedding_coverage": None,
                                }
                            )

                        if X_train.shape[0] == 0:
                            continue

                        dataset_dir = output_dir / split_mode / dataset_name / str(group_value)

                        train_prefix = dataset_dir / f"train_data_{target}_{lang}"
                        test_prefix = dataset_dir / f"test_data_{target}_{lang}"

                        save_dense_csv(
                            train_prefix, X_train, y[train_mask], doc_ids[train_mask], feature_names
                        )
                        total_saved += 1
                        if X_test.shape[0] > 0:
                            save_dense_csv(
                                test_prefix, X_test, y[test_mask], doc_ids[test_mask], feature_names
                            )
                            total_saved += 1

                        # relfreq: counts normalized by document token total
                        # (row sums of the FULL dtm, incl. terms outside the
                        # per-target vocabulary — the denominator is document
                        # length, not vocabulary-restricted mass).
                        # Isolates length correction from IDF weighting:
                        # count -> relfreq = length effect, relfreq -> tfidf =
                        # IDF effect (tfidf's L2 norm already removes length).
                        doc_lengths = np.asarray(dtm_all.sum(axis=1)).ravel()
                        doc_lengths[doc_lengths == 0] = 1.0
                        inv_len = sp.diags(1.0 / doc_lengths)
                        dtm_relfreq = (inv_len @ dtm_target).tocsr()

                        train_prefix_rf = dataset_dir / f"train_data_{target}_{lang}_relfreq"
                        test_prefix_rf = dataset_dir / f"test_data_{target}_{lang}_relfreq"

                        save_dense_csv(
                            train_prefix_rf,
                            dtm_relfreq[train_mask],
                            y[train_mask],
                            doc_ids[train_mask],
                            feature_names,
                        )
                        total_saved += 1
                        if X_test.shape[0] > 0:
                            save_dense_csv(
                                test_prefix_rf,
                                dtm_relfreq[test_mask],
                                y[test_mask],
                                doc_ids[test_mask],
                                feature_names,
                            )
                            total_saved += 1

                        tfidf_transformer = TfidfTransformer()
                        X_train_tfidf = tfidf_transformer.fit_transform(X_train)

                        train_prefix_tfidf = dataset_dir / f"train_data_{target}_{lang}_tfidf"
                        test_prefix_tfidf = dataset_dir / f"test_data_{target}_{lang}_tfidf"

                        save_dense_csv(
                            train_prefix_tfidf,
                            X_train_tfidf,
                            y[train_mask],
                            doc_ids[train_mask],
                            feature_names,
                        )
                        total_saved += 1
                        if X_test.shape[0] > 0:
                            X_test_tfidf = tfidf_transformer.transform(X_test)
                            save_dense_csv(
                                test_prefix_tfidf,
                                X_test_tfidf,
                                y[test_mask],
                                doc_ids[test_mask],
                                feature_names,
                            )
                            total_saved += 1

    summary_df = pd.DataFrame(prob_train_rows)
    summary_df.to_csv(output_dir / "train_test_summary.csv", index=False)
    log(f"bow_representation complete: {total_saved} files saved, summary at {output_dir / 'train_test_summary.csv'}")


if __name__ == "__main__":
    main()
