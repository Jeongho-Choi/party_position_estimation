# This script builds document-level FastText embeddings and splits them into
# train/test sets for each CHES target. It works language-by-language and
# saves outputs as CSV files with X, y, and document IDs.

from pathlib import Path # addressing file paths (good for handling / or \ differences)
from typing import Any, Optional # for type hinting

import gc # Garbage collection (manage memory)
import numpy as np # Numerical operations (matrix or array)
import pandas as pd # Dataframe manipulation (like tables)

import fasttext
import fasttext.util
from sklearn.feature_extraction.text import CountVectorizer


import ssl
import certifi
from paths import PROCESSED, RM  # Data/Raw, Data/Processed, Data/Processed/rm
from static_common import DIM, L2_NORMALIZE, MIN_TF, tokenize, l2_normalize, filter_tokens_by_min_tf, build_tfidf_embeddings, save_embedding_csv  # shared, see Code/static_common.py

ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())

#Directory paths
MATCH_CLOSE_CSV = PROCESSED / "match_close.csv"
MATCH_AVG_CSV = PROCESSED / "match_avg.csv"
CHES_CSV = PROCESSED / "ches_combine.csv" 
OUTPUT_DIR = RM / "embedding" / "fasttext"
MODEL_DIR = OUTPUT_DIR / "pre_trained_models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True) # Create output directory if it doesn't exist, including parent directories
MODEL_DIR.mkdir(parents=True, exist_ok=True) 

# Embedding parameters
SAMPLE_SIZE = None
EMBED_METHODS = ("mean", "tfidf") #Document embedding methods to use


def ensure_pretrained_model(lang: str) -> Optional[Path]: # Take lang as an input and return Path or None as an output
    model_path = MODEL_DIR / f"cc.{lang}.300.bin"
    if model_path.exists(): # If the model file already exists, return its path
        return model_path
    try:
        fasttext.util.download_model(lang, if_exists="ignore")
    except Exception:
        print(f"[fasttext] skip {lang}: pretrained model not available.")
        return None

    downloaded = Path(f"cc.{lang}.300.bin") # Path to the downloaded model file (automatically uncompressed by fasttext)
    downloaded_gz = Path(f"cc.{lang}.300.bin.gz") # Path to the compressed model file *(not used here but for cleanup)*

    if downloaded.exists():
        downloaded.replace(model_path) # Move the downloaded file to the model directory
        if downloaded_gz.exists():  # Cleanup: remove the compressed file if it exists (unlink means delete)
            downloaded_gz.unlink()
        return model_path

    print(f"[fasttext] skip {lang}: download did not produce model file.")
    return None


def load_model(lang: str, cache: Optional[dict] = None) -> Optional[Any]:
    """
    Load FastText model for the given language.
    
    Args:
        lang: Language code (e.g., "en", "de")
        cache: (Optional) Dictionary to cache loaded models.
               Currently not used in main(), but available for future use.
    
    Returns:
        FastText model object or None if unavailable
    """
    model_path = ensure_pretrained_model(lang)
    if model_path is None:
        return None

    model = fasttext.load_model(str(model_path))
    if cache is not None:
        cache[lang] = model
    return model


def build_mean_embeddings(tokens_list, model): # Creat a document-level embedding by averaging word vectors
    doc_vecs = np.zeros((len(tokens_list), DIM), dtype=np.float32) # Create a zero matrix to hold document vectors

    for idx, toks in enumerate(tokens_list):
        if not toks:
            continue

        vec_sum = np.zeros(DIM, dtype=np.float32)
        count = 0

        for tok in toks:
            vec_sum += model.get_word_vector(tok)
            count += 1

        if count > 0:
            doc_vecs[idx] = vec_sum / count

    if L2_NORMALIZE:
        doc_vecs = l2_normalize(doc_vecs)

    return doc_vecs


def main():
    # Load datasets
    match_close = pd.read_csv(MATCH_CLOSE_CSV)
    match_avg = pd.read_csv(MATCH_AVG_CSV)
    ches_df = pd.read_csv(CHES_CSV)

    # Identify CHES target columns
    ches_cols = list(ches_df.columns)
    start = ches_cols.index("eu_position")
    end = ches_cols.index("eu_russia")
    target_ches = ches_cols[start : end + 1]
    target_ches = [
        c
        for c in target_ches
        if c not in {"mip_one", "mip_two", "mip_three", "chesversion", "seatperc"}
    ]

    # Dataset dictionary (help to loop through datasets)
    datasets = {
        "match_close": match_close,
        "match_avg": match_avg,
    }

    summary_rows = []  # Collect train/test counts for summary CSV

    # Main processing loop: dataset → language → method → target
    for dataset_name, dataset1 in datasets.items(): #items() returns (key, value) pairs from the dictionary
        if SAMPLE_SIZE is not None:
            dataset1 = dataset1.sample(n=SAMPLE_SIZE, random_state=0)

        dataset1 = dataset1[dataset1["text"].notna()].copy() # Keep only rows with non-missing text

        if "language_norm" not in dataset1.columns:
            dataset1["language_norm"] = dataset1["language"].astype(str).str.lower()

        languages = dataset1["language_norm"].dropna().unique().tolist()

        for lang in languages:
            data_subset = dataset1[dataset1["language_norm"] == lang].copy()
            if data_subset.empty:
                continue

            model = load_model(lang)
            if model is None:
                print(f"Skipping language without pretrained model: {lang}")
                continue

            doc_ids = data_subset["manifesto_id"].tolist() # List of document IDs to match embeddings later
            tokens_list = [tokenize(txt, lang) for txt in data_subset["text"].tolist()] # ICU Tokenize texts
            tokens_list = filter_tokens_by_min_tf(tokens_list, MIN_TF, debug_label=f"lang={lang}") # Filter tokens by minimum term frequency

            embeddings = {}
            if "mean" in EMBED_METHODS:
                embeddings["mean"] = build_mean_embeddings(tokens_list, model) # Build mean embeddings

            tfidf_counts = None
            tfidf_word_matrix = None
            if "tfidf" in EMBED_METHODS:
                # No preprocessing for CountVectorizer since we already tokenized
                vectorizer = CountVectorizer(
                    tokenizer=lambda x: x,
                    preprocessor=lambda x: x,
                    token_pattern=None,
                    lowercase=False,
                )
                try:
                    tfidf_counts = vectorizer.fit_transform(tokens_list)
                    terms = vectorizer.get_feature_names_out()
                    if terms.size > 0 and tfidf_counts.shape[1] > 0:
                        tfidf_word_matrix = np.vstack(
                            [model.get_word_vector(t) for t in terms] # Get word vectors for each term
                        ).astype(np.float32)
                except ValueError:
                    tfidf_counts = None
                    tfidf_word_matrix = None

            #After creating embeddings, split into train/test sets for each CHES target and save as CSV
            for method in EMBED_METHODS:
                if method == "mean":
                    doc_vecs = embeddings.get("mean")
                    if doc_vecs is None:
                        continue
                elif method == "tfidf":
                    if tfidf_counts is None or tfidf_word_matrix is None:
                        continue
                else:
                    continue
                
                # Create output directory for this dataset, language, and method
                out_dir = OUTPUT_DIR / dataset_name / lang / method
                out_dir.mkdir(parents=True, exist_ok=True)

                order = pd.Index(doc_ids)

                for target in target_ches:
                    final_data = data_subset[["manifesto_id", target]].rename(
                        columns={"manifesto_id": "target_doc_id", target: "ches_target"}
                    )
                    final_data = final_data.set_index("target_doc_id").reindex(order)

                    y = pd.to_numeric(final_data["ches_target"], errors="coerce").to_numpy()
                    train_mask = ~np.isnan(y)
                    test_mask = np.isnan(y)

                    if method == "tfidf":
                        doc_vecs = build_tfidf_embeddings(
                            tfidf_counts,
                            tfidf_word_matrix,
                            train_mask,
                            debug_label=f"lang={lang} target={target}",
                        )
                    else:
                        doc_vecs = embeddings[method]

                    X_train = doc_vecs[train_mask]
                    y_train = y[train_mask]
                    X_test = doc_vecs[test_mask]
                    y_test = y[test_mask]

                    summary_rows.append({
                        "feature_type": "fasttext",
                        "dataset": dataset_name,
                        "split_mode": "language",
                        "country": None,
                        "language": lang,
                        "target_ches": target,
                        "method": method,
                        "train_number": X_train.shape[0],
                        "test_number": X_test.shape[0],
                        "vocab_size": None,
                        "total_tokens": sum(len(t) for t in tokens_list),
                        "embedding_coverage": 1.0,  # FastText: no OOV (subword)
                    })

                    if X_train.shape[0] == 0:
                        continue

                    save_embedding_csv(
                        out_dir / f"train_data_{target}_{lang}_{method}",
                        doc_ids=order[train_mask].to_numpy(),
                        y=y_train,
                        X=X_train,
                    )

                    if X_test.shape[0] > 0:
                        save_embedding_csv(
                            out_dir / f"test_data_{target}_{lang}_{method}",
                            doc_ids=order[test_mask].to_numpy(),
                            y=y_test,
                            X=X_test,
                        )

            # Free native fastText memory between languages to avoid high RSS.
            del model
            gc.collect()

    # Save train/test summary
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUTPUT_DIR / "train_test_summary.csv", index=False)


if __name__ == "__main__":
    main()
