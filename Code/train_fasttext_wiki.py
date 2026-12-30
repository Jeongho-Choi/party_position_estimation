# This script builds document-level FastText embeddings (Wikipedia-based) and splits them into
# train/test sets for each CHES target. It works language-by-language and
# saves outputs as CSV files with X, y, and document IDs.

from pathlib import Path  # For cross-platform file path handling
from typing import Any, Optional  # For type hinting

import gc  # Garbage collection for memory management
import numpy as np  # Numerical computing
import pandas as pd  # Data manipulation

from collections import Counter  # For counting word frequencies
import fasttext  # FastText word embeddings
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer  # For TF-IDF

from icu import BreakIterator, Locale  # For language-aware tokenization

import ssl
import certifi
import gdown

# SSL configuration for downloading models (fixes Mac SSL errors)
ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())

# ================================
# PATH CONFIGURATION
# ================================
ROOT = Path(__file__).resolve().parent.parent  # Project root directory
MATCH_CLOSE_CSV = ROOT / "source_data" / "match_close.csv"  # Manifesto data (version 1)
MATCH_AVG_CSV = ROOT / "source_data" / "match_avg.csv"  # Manifesto data (version 2)
CHES_CSV = ROOT / "source_data" / "ches_combine.csv"  # CHES political position scores
OUTPUT_DIR = ROOT / "rm" / "embedding" / "wiki_fasttext"  # Output directory for embeddings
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
DIM = 300   # FastText vector dimensions (fixed by pretrained models)
L2_NORMALIZE = True  # Normalize vectors to unit length for fair comparison
MIN_TF = 5  # Minimum term frequency - remove words appearing less than 5 times
SAMPLE_SIZE = None  # If set to int, use only that many documents (for testing)
EMBED_METHODS = ("mean", "tfidf")  # Embedding methods to generate
DEBUG_TFIDF = True  # Print debug information during TF-IDF processing


def tokenize(text: str, lang: str):
    """
    Tokenize text using ICU BreakIterator for language-aware word segmentation.
    
    This function handles multilingual tokenization correctly (e.g., German compounds,
    Thai script without spaces, etc.) by using ICU's language-specific rules.
    
    Args:
        text: Input text to tokenize
        lang: Language code (e.g., "en", "de", "fr")
    
    Returns:
        List of lowercase alphabetic tokens
        
    Process:
        1. Convert to lowercase
        2. Use ICU BreakIterator for language-specific word boundaries
        3. Extract only alphabetic characters
        4. Return non-empty tokens
    
    Example:
        tokenize("Hello, world! 123", "en") → ["hello", "world"]
    """
    if not lang:
        raise RuntimeError("Missing language for tokenization.")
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


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """
    L2 normalize vectors to unit length (Euclidean norm = 1).
    
    This normalization ensures all vectors have the same length, making cosine
    similarity equivalent to dot product and enabling fair comparison across documents.
    
    Args:
        matrix: Array of vectors to normalize (shape: num_docs × dimensions)
    
    Returns:
        L2-normalized matrix where each row has Euclidean norm = 1
        
    Math:
        normalized_vector = vector / ||vector||₂
        where ||v||₂ = sqrt(v₁² + v₂² + ... + vₙ²)
    
    Safety:
        Uses 'where' parameter to avoid division by zero for empty documents
    """
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(matrix, norms, out=matrix, where=norms != 0)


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


def filter_tokens_by_min_tf(tokens_list, min_tf: int, debug_label: str = ""):
    """
    Filter out rare words based on term frequency across all documents.
    
    Removes words that appear fewer than min_tf times in the entire corpus.
    This reduces noise from typos, rare terms, and improves computational efficiency.
    
    Args:
        tokens_list: List of token lists, one per document
        min_tf: Minimum frequency threshold (default: 5)
        debug_label: Optional label for debug output
    
    Returns:
        Filtered token lists with rare words removed
        
    Process:
        1. Count frequency of each word across all documents
        2. Keep only words with frequency >= min_tf
        3. Filter each document's tokens to retain only kept words
        4. Print statistics if DEBUG_TFIDF=True
    
    Example:
        min_tf=5
        "pizza" appears 3 times → removed
        "government" appears 50 times → kept
    """
    if min_tf <= 1:
        return tokens_list
    
    counts = Counter()
    for toks in tokens_list:
        counts.update(toks)
    
    keep = {tok for tok, cnt in counts.items() if cnt >= min_tf}
    filtered = [[t for t in toks if t in keep] for toks in tokens_list]
    
    if DEBUG_TFIDF:
        empty_docs = sum(1 for toks in filtered if not toks)
        label = f" {debug_label}" if debug_label else ""
        print(
            f"[min_tf]{label} vocab_before={len(counts)} vocab_after={len(keep)} "
            f"docs={len(tokens_list)} empty_docs={empty_docs}"
        )
    return filtered


def build_tfidf_embeddings(counts_all, word_matrix, train_mask, debug_label: str = ""):
    """
    Build TF-IDF weighted document embeddings.
    
    This method weighs word vectors by their TF-IDF scores, emphasizing distinctive
    words over common ones. Applies two-stage normalization for proper comparison.
    
    Args:
        counts_all: Sparse word count matrix (num_docs × vocab_size)
        word_matrix: FastText vectors for vocabulary words (vocab_size × 300)
        train_mask: Boolean array marking training documents
        debug_label: Optional label for debug output
    
    Returns:
        Document vectors (num_docs × 300) with TF-IDF weighting and L2 normalization
        
    Process:
        1. Fit TfidfTransformer on training data only (prevents data leakage)
        2. Transform all documents to TF-IDF weights
        3. Matrix multiplication: tfidf @ word_matrix → weighted embeddings
        4. First normalization: divide by TF-IDF weight sum (adjusts for varying magnitudes)
        5. Second normalization: L2 normalize to unit length (enables cosine similarity via dot product)
    
    Two-stage normalization rationale:
        - Stage 1: Adjusts for different TF-IDF magnitudes across documents
        - Stage 2: Standardizes vector lengths to 1.0 for fair similarity computation
        - Both stages necessary: stage 1 preserves TF-IDF semantics while adjusting scale,
          stage 2 enables efficient cosine similarity via simple dot product
    
    Data leakage prevention:
        Fits transformer on training documents only, then applies to all. This ensures
        test documents don't influence IDF calculations.
    """
    # Validate inputs
    if (
        counts_all is None
        or word_matrix is None
        or counts_all.shape[1] == 0
        or word_matrix.shape[0] == 0
    ):
        if DEBUG_TFIDF:
            label = f" {debug_label}" if debug_label else ""
            print(f"[tfidf]{label} empty vocabulary on all documents")
        return np.zeros((len(train_mask), DIM), dtype=np.float32)

    # Restrict to the train vocabulary: a term absent from every train document
    # would otherwise receive the maximum smooth-IDF weight on test documents.
    # Policy: fixed train vocabulary, test-only terms ignored.
    train_df = np.asarray((counts_all[train_mask] > 0).sum(axis=0)).ravel()
    keep = train_df > 0
    if not keep.any():
        if DEBUG_TFIDF:
            label = f" {debug_label}" if debug_label else ""
            print(f"[tfidf]{label} empty train vocabulary")
        return np.zeros((len(train_mask), DIM), dtype=np.float32)
    counts_all = counts_all[:, keep]
    word_matrix = word_matrix[keep]

    # Fit TF-IDF transformer on training data only
    transformer = TfidfTransformer()
    try:
        transformer.fit(counts_all[train_mask])  # IMPORTANT: fit only on training data!
    except ValueError:
        if DEBUG_TFIDF:
            label = f" {debug_label}" if debug_label else ""
            print(f"[tfidf]{label} empty vocabulary on training data")
        return np.zeros((len(train_mask), DIM), dtype=np.float32)

    # Transform all documents and compute weighted embeddings
    tfidf = transformer.transform(counts_all).astype(np.float32)
    doc_vecs = tfidf @ word_matrix  # Matrix multiplication: (docs × vocab) @ (vocab × 300)

    # First normalization: divide by TF-IDF weight sum
    weight_sum = np.asarray(tfidf.sum(axis=1)).reshape(-1)
    zero_mask = weight_sum == 0
    weight_sum[zero_mask] = 1.0  # Avoid division by zero
    doc_vecs = doc_vecs / weight_sum[:, None]
    doc_vecs[zero_mask] = 0.0  # Set empty documents to zero vector

    # Second normalization: L2 normalize to unit length
    if L2_NORMALIZE:
        doc_vecs = l2_normalize(doc_vecs)

    return doc_vecs


def save_embedding_csv(out_prefix: Path, doc_ids: np.ndarray, y: np.ndarray, X: np.ndarray):
    """
    Save embeddings and labels to CSV files.
    
    Creates two files:
        - {prefix}.x.csv: document IDs and embedding features (dim_0, dim_1, ..., dim_299)
        - {prefix}.y.csv: document IDs and CHES target scores
    
    Args:
        out_prefix: Output file path without extension
        doc_ids: Document IDs (manifesto_id values)
        y: Target values (CHES scores, may contain NaN for test data)
        X: Embedding vectors (num_docs × 300)
    
    File format:
        .x.csv: doc_id,dim_0,dim_1,...,dim_299
        .y.csv: doc_id,ches_target
    """
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    
    # Save features
    x_df = pd.DataFrame(X, columns=[f"dim_{i}" for i in range(X.shape[1])])
    x_df.insert(0, "doc_id", doc_ids)
    x_df.to_csv(out_prefix.with_suffix(".x.csv"), index=False, encoding="utf-8")
    
    # Save labels
    y_df = pd.DataFrame({"doc_id": doc_ids, "ches_target": y})
    y_df.to_csv(out_prefix.with_suffix(".y.csv"), index=False, encoding="utf-8")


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
        rm/embedding/wiki_fasttext/{dataset}/{lang}/{method}/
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

    # Collect all languages (for reference, not used in main loop)
    all_langs = []
    for df in datasets.values():
        if "language_norm" in df.columns:
            langs = df["language_norm"].dropna().unique().tolist()
        else:
            langs = df["language"].astype(str).str.lower().dropna().unique().tolist()
        all_langs.extend(langs)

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
