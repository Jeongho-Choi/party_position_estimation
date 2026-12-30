# This script builds document-level FastText embeddings (Wikipedia-based) and splits them into
# train/test sets for each CHES target. It works language-by-language and
# saves outputs as CSV files with X, y, and document IDs.

from pathlib import Path  # For cross-platform file path handling
from typing import Any, Optional  # For type hinting

import gc  # Garbage collection for memory management
import numpy as np  # Numerical computing
import pandas as pd  # Data manipulation

import fasttext  # FastText word embeddings
from sklearn.feature_extraction.text import CountVectorizer  # For TF-IDF


import ssl
import certifi
import gdown
from paths import PROCESSED, RM  # Data/Raw, Data/Processed, Data/Processed/rm
from static_common import DIM, L2_NORMALIZE, MIN_TF, tokenize, l2_normalize, filter_tokens_by_min_tf, build_tfidf_embeddings, save_embedding_csv  # shared, see Code/static_common.py

# SSL configuration for downloading models (fixes Mac SSL errors)
ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())

# ================================
# PATH CONFIGURATION
# ================================
MATCH_CLOSE_CSV = PROCESSED / "match_close.csv"  # Manifesto data (version 1)
MATCH_AVG_CSV = PROCESSED / "match_avg.csv"  # Manifesto data (version 2)
CHES_CSV = PROCESSED / "ches_combine.csv"  # CHES political position scores
OUTPUT_DIR = RM / "embedding" / "wiki_fasttext"  # Output directory for embeddings
MODEL_DIR = OUTPUT_DIR / "pre_trained_models"  # Directory for FastText models

# Create directories if they don't exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ================================
# GOOGLE DRIVE FILE IDS (language code -> .bin file ID)
# Source: https://alcembeddings.org/alcdata
# These are direct file IDs for fasttext_model_{lang}wiki.bin
# ================================
ALC_FILE_IDS = {
    "sv": "1Ie4t29BvgnEf0eeyln4MleuLDOTLRocs",
    "no": "1Hp7mdoYJcXu6IK4iUe3W0JFCA4QNRBu5",
    "da": "1uKGNMebBnq7SrCM7pMDvqKWHD3JzLJpc",
    "fi": "16pWlDI4hbwh2SHm3it1byR9i6k8pdfr8",
    "fr": "1Yk_5KbZf5wxt2z-Ie5i7PBollqssaJlM",
    "nl": "1Vz9t0d5D-xykH_vyT1spoy3S4q1uyl_q",
    "de": "1FigruJ2aYy_-Pf3XgbjqndusPCcI59qM",
    "en": "1jLyajhCWUvJjwXjvyrqGzML5iFwOOHoD",
    "it": "1MTa6RCBNaH1t0a84ecHycCq70-8dOvub",
    "es": "1yeDDu8AeaT8cb2Eheo9qj0u83z24d8a4",
    "ca": "1b0vN7G4PC8GFPfsw62M1_6JB-tKbugks",
    "el": "1Ekrnh11cKmuuI3k1O3QQOHiKSQeuAXze",
    "pt": "10SPVKw2s-TxzmXWK_z1gaL8k6WQJQVwF",
    "mt": "17p1QcWexHUWT2RkL8m1S5EtrC5vPFpSn",
    "ja": "1XSfbC0w4egvphQNIUYPH6lFaf8-btJU-",
    "he": "1URRqQtmxI5DdgfmN9ug72JY1e5TmpYob",
    "bg": "1_EdmoCgN0pbItUaGaLoRKB7YI2ztf9ci",
    "cs": "1VCJPhvLRYjC7aDEaD2q8LxPw5CxOaC74",
    "et": "1rHeL2ljH5qkbGKZbX7dDzSvEfIzwJI_M",
    "hu": "1SBUHoe2S3YbmO_JQTFzCIzSoxEGF22OB",
    "lv": "1K7EtgS6Q_rhiaHNbif8PRSFoKns2kG_Y",
    "lt": "18t6z2Bxu-Sjy6UhrEY5sP-TNFQJ-DVKJ",
    "ro": "1lnEhR7ZGF-DjKLRAXca1ljVgahMnSKzJ",
    "pl": "12D95b6hEEewk1VZ8VwVRt3Sc96xSJdG0",
    "ru": "1stABrM6k_GMNzyNLyp_XrmPiWxtOyJFo",
    "sk": "14XC_AR2BA0XjMWz4ebDsixRX8oLWYLmI",
    "sl": "1AAzVyTYtR4O1n6XiBmHxqyK2UGcrMNMP",
    "uk": "1npYsIb78g-68QodZOFqrJBitdGaz_-4F",
    "ko": "1Gh3Hg0cu2xhe81iHoDzywDYr_5hrgrMi",
}

# ================================
# HYPERPARAMETERS
# ================================
SAMPLE_SIZE = None  # If set to int, use only that many documents (for testing)
EMBED_METHODS = ("mean", "tfidf")  # Embedding methods to generate


def ensure_pretrained_model(lang: str) -> Optional[Path]:
    """
    Check for Wiki FastText model and auto-download from Google Drive if missing.

    Downloads the .bin file directly by file ID (not folder), avoiding
    Google Drive API rate limits.

    Args:
        lang: Language code (e.g., "en" for English)

    Returns:
        Path to model file if exists or downloaded successfully, None otherwise
    """
    model_path = MODEL_DIR / f"fasttext_model_{lang}wiki.bin"

    if model_path.exists():
        return model_path

    # Auto-download single file from Google Drive
    file_id = ALC_FILE_IDS.get(lang)
    if file_id is None:
        print(f"[Wiki FastText] skip {lang}: no Google Drive file ID mapped.")
        return None

    url = f"https://drive.google.com/uc?id={file_id}"
    print(f"[Wiki FastText] Downloading fasttext_model_{lang}wiki.bin ...")
    try:
        gdown.download(url, str(model_path), quiet=False)
        if model_path.exists():
            print(f"[Wiki FastText] Saved model to {model_path}")
            return model_path
        else:
            print(f"[Wiki FastText] skip {lang}: download produced no file.")
            return None
    except Exception as e:
        print(f"[Wiki FastText] skip {lang}: download failed: {e}")
        model_path.unlink(missing_ok=True)
        return None


def load_model(lang: str, cache: Optional[dict] = None) -> Optional[Any]:
    """
    Load FastText model for the specified language.
    
    Args:
        lang: Language code (e.g., "en", "de")
        cache: Optional dict to cache loaded models (currently unused but allows future optimization)
    
    Returns:
        FastText model object or None if model not available
        
    Note:
        The cache parameter is included for future extensibility but not currently used
        in the main pipeline since we process one language at a time and delete models
        to conserve memory.
    """
    model_path = ensure_pretrained_model(lang)
    if model_path is None:
        return None

    model = fasttext.load_model(str(model_path))
    if cache is not None:
        cache[lang] = model
    return model


def build_mean_embeddings(tokens_list, model):
    """
    Build document embeddings by averaging FastText word vectors (mean pooling).
    
    This is the simpler of two embedding methods. Each document vector is the
    arithmetic mean of its word vectors. All words are weighted equally.
    
    Args:
        tokens_list: List of token lists, one per document
        model: FastText model object with get_word_vector() method
    
    Returns:
        Document vectors (shape: num_docs × 300), L2-normalized if L2_NORMALIZE=True
        
    Process:
        1. Initialize zero matrix (num_docs × 300)
        2. For each document:
           - Sum word vectors
           - Divide by word count (arithmetic mean)
        3. L2 normalize all vectors (if enabled)
    
    Example:
        doc = ["hello", "world"]
        vec = (vec("hello") + vec("world")) / 2
    """
    doc_vecs = np.zeros((len(tokens_list), DIM), dtype=np.float32)

    for idx, toks in enumerate(tokens_list):
        if not toks:  # Skip empty documents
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
    """
    Main pipeline: load data, generate embeddings, save train/test splits.
    
    Pipeline overview:
        1. Load input CSVs (manifestos + CHES scores)
        2. Identify CHES target variables
        3. For each dataset (match_close, match_avg):
           4. For each language:
              5. Load FastText model
              6. Tokenize documents
              7. Filter rare words (MIN_TF)
              8. Generate embeddings (mean and/or TF-IDF)
              9. For each embedding method:
                 10. For each CHES target:
                     11. Split into train (has CHES score) and test (no score)
                     12. Save embeddings and labels to CSV
    
    Output structure:
        Data/Processed/rm/embedding/wiki_fasttext/{dataset}/{lang}/{method}/
            train_data_{target}_{lang}_{method}.x.csv
            train_data_{target}_{lang}_{method}.y.csv
            test_data_{target}_{lang}_{method}.x.csv
            test_data_{target}_{lang}_{method}.y.csv
    
    Memory management:
        Models are deleted after each language to conserve RAM (FastText models ~4GB each)
    """
    # Load input data
    match_close = pd.read_csv(MATCH_CLOSE_CSV)
    match_avg = pd.read_csv(MATCH_AVG_CSV)
    ches_df = pd.read_csv(CHES_CSV)

    # Identify CHES target columns (political position variables)
    ches_cols = list(ches_df.columns)
    start = ches_cols.index("eu_position")
    end = ches_cols.index("eu_russia")
    target_ches = ches_cols[start : end + 1]
    # Exclude metadata columns
    target_ches = [
        c
        for c in target_ches
        if c not in {"mip_one", "mip_two", "mip_three", "chesversion", "seatperc"}
    ]

    # Organize datasets
    datasets = {
        "match_close": match_close,
        "match_avg": match_avg,
    }

    summary_rows = []  # Collect train/test counts for summary CSV

    # Main processing loop: dataset → language → method → target
    for dataset_name, dataset1 in datasets.items():
        # Optional sampling for testing
        if SAMPLE_SIZE is not None:
            dataset1 = dataset1.sample(n=SAMPLE_SIZE, random_state=0)

        # Remove documents without text
        dataset1 = dataset1[dataset1["text"].notna()].copy()

        # Ensure language_norm column exists (normalized language code)
        if "language_norm" not in dataset1.columns:
            dataset1["language_norm"] = dataset1["language"].astype(str).str.lower()

        # Get unique languages in this dataset
        languages = dataset1["language_norm"].dropna().unique().tolist()

        # Process each language separately
        for lang in languages:
            # Select documents in this language
            data_subset = dataset1[dataset1["language_norm"] == lang].copy()
            if data_subset.empty:
                continue

            # Load FastText model for this language
            model = load_model(lang)
            if model is None:
                print(f"Skipping language without Wiki FastText model: {lang}")
                continue

            # Extract document IDs (for tracking)
            doc_ids = data_subset["manifesto_id"].tolist()
            
            # Tokenize all documents
            tokens_list = [tokenize(txt, lang) for txt in data_subset["text"].tolist()]
            
            # Filter rare words (MIN_TF threshold)
            tokens_list = filter_tokens_by_min_tf(tokens_list, MIN_TF, debug_label=f"lang={lang}")

            # Generate mean embeddings (used for all targets)
            embeddings = {}
            if "mean" in EMBED_METHODS:
                embeddings["mean"] = build_mean_embeddings(tokens_list, model)

            # Prepare TF-IDF components (word counts and FastText vectors)
            tfidf_counts = None
            tfidf_word_matrix = None
            if "tfidf" in EMBED_METHODS:
                # Configure CountVectorizer (we already tokenized, so skip preprocessing)
                vectorizer = CountVectorizer(
                    tokenizer=lambda x: x,      # Don't tokenize (already done)
                    preprocessor=lambda x: x,   # Don't preprocess
                    token_pattern=None,         # Don't use regex
                    lowercase=False,            # Already lowercased
                )
                try:
                    # Build word count matrix
                    tfidf_counts = vectorizer.fit_transform(tokens_list)
                    terms = vectorizer.get_feature_names_out()
                    
                    # Build FastText vector matrix for vocabulary
                    if terms.size > 0 and tfidf_counts.shape[1] > 0:
                        tfidf_word_matrix = np.vstack(
                            [model.get_word_vector(t) for t in terms]
                        ).astype(np.float32)
                except ValueError:
                    tfidf_counts = None
                    tfidf_word_matrix = None

            # Process each embedding method
            for method in EMBED_METHODS:
                # Select/validate embeddings for this method
                if method == "mean":
                    doc_vecs = embeddings.get("mean")
                    if doc_vecs is None:
                        continue
                elif method == "tfidf":
                    if tfidf_counts is None or tfidf_word_matrix is None:
                        continue
                else:
                    continue  # Unknown method

                # Create output directory
                out_dir = OUTPUT_DIR / dataset_name / lang / method
                out_dir.mkdir(parents=True, exist_ok=True)

                # Track document order
                order = pd.Index(doc_ids)

                # Process each CHES target variable
                for target in target_ches:
                    # Merge CHES scores with document IDs
                    final_data = data_subset[["manifesto_id", target]].rename(
                        columns={"manifesto_id": "target_doc_id", target: "ches_target"}
                    )
                    final_data = final_data.set_index("target_doc_id").reindex(order)

                    # Extract target values and create train/test masks
                    y = pd.to_numeric(final_data["ches_target"], errors="coerce").to_numpy()
                    train_mask = ~np.isnan(y)  # Has CHES score = training data
                    test_mask = np.isnan(y)    # No CHES score = test data

                    # For TF-IDF, build embeddings now (target-specific due to train_mask)
                    if method == "tfidf":
                        doc_vecs = build_tfidf_embeddings(
                            tfidf_counts,
                            tfidf_word_matrix,
                            train_mask,
                            debug_label=f"lang={lang} target={target}",
                        )
                    else:
                        doc_vecs = embeddings[method]

                    # Split into train and test
                    X_train = doc_vecs[train_mask]
                    y_train = y[train_mask]
                    X_test = doc_vecs[test_mask]
                    y_test = y[test_mask]  # Will be all NaN

                    summary_rows.append({
                        "feature_type": "wiki_fasttext",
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

                    # Train split is required for downstream modeling.
                    if X_train.shape[0] == 0:
                        continue

                    # Save training data
                    save_embedding_csv(
                        out_dir / f"train_data_{target}_{lang}_{method}",
                        doc_ids=order[train_mask].to_numpy(),
                        y=y_train,
                        X=X_train,
                    )

                    # Save test data only when available.
                    if X_test.shape[0] > 0:
                        save_embedding_csv(
                            out_dir / f"test_data_{target}_{lang}_{method}",
                            doc_ids=order[test_mask].to_numpy(),
                            y=y_test,
                            X=X_test,
                        )

            # Free memory (FastText models are large ~4GB)
            del model
            gc.collect()

    # Save train/test summary
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUTPUT_DIR / "train_test_summary.csv", index=False)


if __name__ == "__main__":
    main()
