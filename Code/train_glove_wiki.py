# This script builds document-level GloVe embeddings (Wikipedia-based) and splits them into
# train/test sets for each CHES target. It works language-by-language and
# saves outputs as CSV files with X, y, and document IDs.

from pathlib import Path  # For cross-platform file path handling
from typing import Optional, Dict  # For type hinting

import gc  # Garbage collection for memory management
import numpy as np  # Numerical computing
import pandas as pd  # Data manipulation

from collections import Counter  # For counting word frequencies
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
OUTPUT_DIR = ROOT / "rm" / "embedding" / "wiki_glove"  # Output directory for embeddings
MODEL_DIR = OUTPUT_DIR / "pre_trained_models"  # Directory for GloVe vectors

# Create directories if they don't exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ================================
# GOOGLE DRIVE FILE IDS (language code -> glove_vectors .txt file ID)
# Source: https://alcembeddings.org/alcdata
# These are direct file IDs for glove_vectors_{lang}wiki.txt
# ================================
ALC_FILE_IDS = {
    "sv": "1ZvgdqXf4mubc3u_JeEiPFbxrxV63VGyx",
    "no": "1UKr29xPMqT4wHe495Pe3mCaeB5jr6Fmm",
    "da": "1bdVYvRq6qf7NHeWwe7cNmR3VSK5FlsNw",
    "fi": "1YHx7WP9Qqlul_-xZVeXimpHHk9iaAyVr",
    "fr": "1RY51awz2YItLRqRmvmIg-dlaIT2JlEeM",
    "nl": "1bu0Jo2JzaHIJe0Ot-PRXOmvp6VakZ0Y6",
    "de": "1cuHUcw26zx01XeIp7CSM2AO7LgfL63YW",
    "en": "1fyENX4eUP9p_ETfN6fZ3mjaTK5-sPU_j",
    "it": "1HXfSHmqEPpZpQ8i17WRaijpsCyGmi7OI",
    "es": "1l-uQKHFuDz8EpEv2eNoNsTpxqLsYFnCf",
    "ca": "1L-U1VNzwvzHfhCXYNdNPPhd-W7ZyPXKR",
    "el": "1P7InXzIiDMmoumqn9Hr4kRVYsyAyIkhD",
    "pt": "1-0ImNh0zj8quBqZSaqhxRo2EOT4GRtPm",
    "mt": "145MnrwUm5MUzBITvuxrgquY8SmCp__KB",
    "ja": "1aOyO5lpZn4ivN9BGz-ORTE3Ei9i9g0vg",
    "he": "1JKcIw9y76tWB6ceP_ZQP2CFlhe6BGiv1",
    "bg": "10hNrWXjasmqXTA4Nj0MuIVl0izg8auAc",
    "cs": "1jx38wTeQ2eVNbrT2GdfHf3vPG3pyLAAz",
    "et": "1bTjM-zOs9dS9Mwuf3SzjuGRfmvDFMX4w",
    "hu": "1bi58zE9eaStpyVEmdCS1gN8Gn4pNYiJB",
    "lv": "1COsLJo0_1QshhNH0DIwiq_tcrLya0yKm",
    "lt": "1Qy_LMW479tDJ_QmgJ61brzLgZfFk-Ym_",
    "ro": "1Bgx3T5E5Q6VN4FV61zmKMvVeTMTJ20Cz",
    "pl": "1EiFdrT2RFWa4czRUohcgP0WizlVQoD9T",
    "ru": "1wBVB6FdhcMkvvtF2VrSuqHxJIFwDoBKf",
    "sk": "1Tk3QngKeo35BWmhbH0Jjr_qzh4Hbtkat",
    "sl": "12G4y0qiMqg-fHohZICBxDWAwIqHd3JRT",
    "uk": "1hCs53E3xu0bJK6YsfGVS_QwSXO9Osr9t",
    "ko": "153ndH3kxW446y9VUxo329LEC9WrJjPwZ",
}

# ================================
# HYPERPARAMETERS
# ================================
DIM = 300   # GloVe vector dimensions (fixed by pretrained vectors)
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


def load_glove_vectors(lang: str) -> Optional[Dict[str, np.ndarray]]:
    """
    Load GloVe word vectors from text file (Wikipedia-based).
    
    GloVe (Global Vectors) uses a different training approach than FastText.
    Unlike FastText, GloVe cannot generate vectors for out-of-vocabulary words.
    
    Args:
        lang: Language code (e.g., "en" for English)
    
    Returns:
        Dictionary mapping words to vectors {word: 300-dim array}, or None if file not found
        
    File format:
        Each line: word dim0 dim1 ... dim299
        Example: "the 0.123 -0.456 0.789 ..."
    
    Expected file naming:
        glove_vectors_{lang}wiki.txt
        Examples: glove_vectors_enwiki.txt, glove_vectors_dewiki.txt
    
    Download source:
        https://drive.google.com/drive/folders/1CN8zatEosqP2mE3nCFpxfzLH7xdLmuKf
        https://alcembeddings.org/alcdata
    
    Memory usage:
        Large vocabularies (~1M words) require significant RAM
        Vectors stored as float32 to conserve memory
    
    OOV handling:
        Words not in the loaded vocabulary will be skipped during embedding creation
    """
    glove_path = MODEL_DIR / f"glove_vectors_{lang}wiki.txt"

    if not glove_path.exists():
        # Auto-download single file from Google Drive
        file_id = ALC_FILE_IDS.get(lang)
        if file_id is None:
            print(f"[Wiki GloVe] skip {lang}: no Google Drive file ID mapped.")
            return None

        url = f"https://drive.google.com/uc?id={file_id}"
        try:
            gdown.download(url, str(glove_path), quiet=False)
            if not glove_path.exists():
                print(f"[Wiki GloVe] skip {lang}: download produced no file.")
                return None
        except Exception as e:
            print(f"[Wiki GloVe] skip {lang}: download failed: {e}")
            glove_path.unlink(missing_ok=True)
            return None

    word_vectors = {}

    with open(glove_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                parts = line.strip().split()
                if len(parts) < DIM + 1:
                    continue

                word = parts[0]
                vector = np.array([float(x) for x in parts[1:DIM+1]], dtype=np.float32)
                word_vectors[word] = vector

            except (ValueError, IndexError):
                continue

    print(f"[Wiki GloVe] {lang}: {len(word_vectors)} vectors loaded")
    return word_vectors


def build_mean_embeddings(tokens_list, word_vectors: Dict[str, np.ndarray]):
    """
    Build document embeddings by averaging GloVe word vectors (mean pooling).
    
    This is the simpler of two embedding methods. Each document vector is the
    arithmetic mean of its word vectors. All words are weighted equally.
    
    IMPORTANT: GloVe cannot generate vectors for out-of-vocabulary (OOV) words.
    Words not in the vocabulary dictionary are skipped.
    
    Args:
        tokens_list: List of token lists, one per document
        word_vectors: Dictionary mapping words to 300-dim vectors
    
    Returns:
        Document vectors (shape: num_docs × 300), L2-normalized if L2_NORMALIZE=True
        
    Process:
        1. Initialize zero matrix (num_docs × 300)
        2. For each document:
           - Sum word vectors (skipping OOV words)
           - Divide by count of in-vocabulary words (arithmetic mean)
        3. L2 normalize all vectors (if enabled)
        4. Report OOV statistics
    
    OOV handling:
        - OOV words are skipped (not counted in mean)
        - If all words in a document are OOV, the document gets a zero vector
        - OOV rate is printed for monitoring data quality
    
    Example:
        doc = ["hello", "world", "pizza"]
        If "pizza" not in vocabulary:
        vec = (vec("hello") + vec("world")) / 2  # pizza skipped
    """
    doc_vecs = np.zeros((len(tokens_list), DIM), dtype=np.float32)
    oov_count = 0  # Track out-of-vocabulary words
    total_tokens = 0

    for idx, toks in enumerate(tokens_list):
        if not toks:  # Skip empty documents
            continue

        vec_sum = np.zeros(DIM, dtype=np.float32)
        count = 0

        for tok in toks:
            total_tokens += 1
            if tok in word_vectors:  # Check if word is in vocabulary
                vec_sum += word_vectors[tok]
                count += 1
            else:
                oov_count += 1  # Out-of-vocabulary

        if count > 0:  # Avoid division by zero
            doc_vecs[idx] = vec_sum / count

    # Report OOV statistics
    coverage = (total_tokens - oov_count) / total_tokens if total_tokens > 0 else 0.0
    if total_tokens > 0:
        oov_rate = (oov_count / total_tokens) * 100
        print(f"[GloVe OOV] Out-of-vocabulary rate: {oov_rate:.2f}% ({oov_count}/{total_tokens})")

    if L2_NORMALIZE:
        doc_vecs = l2_normalize(doc_vecs)

    return doc_vecs, coverage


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
        word_matrix: GloVe vectors for vocabulary words (vocab_size × 300)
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
    
    GloVe-specific note:
        word_matrix only contains vectors for in-vocabulary terms. OOV terms are
        filtered out before calling this function.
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
              5. Load GloVe vectors
              6. Tokenize documents
              7. Filter rare words (MIN_TF)
              8. Generate embeddings (mean and/or TF-IDF)
              9. For each embedding method:
                 10. For each CHES target:
                     11. Split into train (has CHES score) and test (no score)
                     12. Save embeddings and labels to CSV
    
    Output structure:
        rm/embedding/wiki_glove/{dataset}/{lang}/{method}/
            train_data_{target}_{lang}_{method}.x.csv
            train_data_{target}_{lang}_{method}.y.csv
            test_data_{target}_{lang}_{method}.x.csv
            test_data_{target}_{lang}_{method}.y.csv
    
    Memory management:
        GloVe vectors are deleted after each language to conserve RAM
    
    GloVe-specific considerations:
        - OOV words are skipped (cannot generate vectors for unknown words)
        - OOV statistics are printed for each language
        - TF-IDF vocabulary is filtered to only include in-vocabulary terms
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

            # Load GloVe vectors for this language
            word_vectors = load_glove_vectors(lang)
            if word_vectors is None:
                print(f"Skipping language without Wiki GloVe vectors: {lang}")
                continue

            # Extract document IDs (for tracking)
            doc_ids = data_subset["manifesto_id"].tolist()
            
            # Tokenize all documents
            tokens_list = [tokenize(txt, lang) for txt in data_subset["text"].tolist()]
            
            # Filter rare words (MIN_TF threshold)
            tokens_list = filter_tokens_by_min_tf(tokens_list, MIN_TF, debug_label=f"lang={lang}")

            # Generate mean embeddings (used for all targets)
            embeddings = {}
            emb_coverage = None
            if "mean" in EMBED_METHODS:
                embeddings["mean"], emb_coverage = build_mean_embeddings(tokens_list, word_vectors)

            # Prepare TF-IDF components (word counts and GloVe vectors)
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
                    
                    # Build GloVe vector matrix for vocabulary (ONLY in-vocabulary terms)
                    # This is different from FastText which can generate vectors for any word
                    valid_terms = []
                    valid_vectors = []
                    for term in terms:
                        if term in word_vectors:  # Check if term has a GloVe vector
                            valid_terms.append(term)
                            valid_vectors.append(word_vectors[term])
                    
                    if len(valid_vectors) > 0:
                        # Rebuild count matrix with only valid (in-vocabulary) terms
                        term_to_idx = {term: idx for idx, term in enumerate(terms)}
                        valid_indices = [term_to_idx[term] for term in valid_terms]
                        tfidf_counts = tfidf_counts[:, valid_indices]  # Select columns for valid terms
                        tfidf_word_matrix = np.vstack(valid_vectors).astype(np.float32)
                        
                        # Report OOV terms
                        oov_terms = len(terms) - len(valid_terms)
                        if oov_terms > 0:
                            print(f"[TF-IDF OOV] Skipped {oov_terms}/{len(terms)} terms not in GloVe vocabulary")
                    else:
                        # No valid terms found - cannot build TF-IDF embeddings
                        tfidf_counts = None
                        tfidf_word_matrix = None
                        print(f"[TF-IDF OOV] No valid terms found in GloVe vocabulary")
                        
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
                        "feature_type": "wiki_glove",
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
                        "embedding_coverage": emb_coverage,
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

            # Free memory (GloVe dictionaries can be large)
            del word_vectors
            gc.collect()

    # Save train/test summary
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUTPUT_DIR / "train_test_summary.csv", index=False)


if __name__ == "__main__":
    main()
