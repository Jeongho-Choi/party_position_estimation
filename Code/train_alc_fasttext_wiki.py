# This script builds document-level ALC (A La Carte) FastText embeddings using
# pre-trained FastText vectors + transformation matrices from alcembeddings.org.
# ALC creates context-specific word vectors by applying a learned transformation
# matrix to the average of surrounding words' pre-trained vectors.
# Reference: Khodak et al. (2018) "A La Carte Embedding: Cheap but Effective
# Induction of Semantic Feature Vectors"

from pathlib import Path  # For cross-platform file path handling
from typing import Any, Optional  # For type hinting

import gc  # Garbage collection for memory management
import numpy as np  # Numerical computing
import pandas as pd  # Data manipulation
import shutil  # For moving downloaded files
import tempfile  # For temporary download directory

from collections import Counter  # For counting word frequencies
import fasttext  # FastText word embeddings
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer  # For TF-IDF

from icu import BreakIterator, Locale  # For language-aware tokenization

import ssl
import certifi
import gdown
import pyreadr  # For reading R .rds transformation matrices
from paths import PROCESSED, RM  # Data/Raw, Data/Processed, Data/Processed/rm

# SSL configuration for downloading models (fixes Mac SSL errors)
ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())

# ================================
# PATH CONFIGURATION
# ================================
ROOT = Path(__file__).resolve().parent.parent  # Project root directory
MATCH_CLOSE_CSV = PROCESSED / "match_close.csv"  # Manifesto data (version 1)
MATCH_AVG_CSV = PROCESSED / "match_avg.csv"  # Manifesto data (version 2)
CHES_CSV = PROCESSED / "ches_combine.csv"  # CHES political position scores
OUTPUT_DIR = RM / "embedding" / "alc_fasttext"  # Output directory for ALC embeddings
MODEL_DIR = RM / "embedding" / "wiki_fasttext" / "pre_trained_models"  # REUSE existing models
TRANSFORM_DIR = OUTPUT_DIR / "transform_matrices"  # Directory for .rds transform files

# Create directories if they don't exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
TRANSFORM_DIR.mkdir(parents=True, exist_ok=True)

# ================================
# ALC GOOGLE DRIVE FILE IDS (language code -> .bin file ID)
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
# ALC GOOGLE DRIVE FOLDER IDS (language code -> language folder ID)
# Each folder contains fastText/ and gloVe/ subfolders with models + transforms
# Source: https://alcembeddings.org/alcdata
# ================================
ALC_FOLDER_IDS = {
    "sv": "1IHe89VD8Rlab9Ke4fk2bhvqGt8R0ovrt",
    "no": "1wEcy3dbNj2-k5M-VWaMXm8vlOmRzRbna",
    "da": "11shWWMraOfT-RKBcNJnS6Y4CB7h7Fw7Z",
    "fi": "1eCTodlXBVNz3NiB9he9KKwWiUgwDtz2n",
    "fr": "1ltwpRWnRr9-O6xfYr65YsHN600LzFORP",
    "nl": "1e8yVtuQc1VwlFw1-3w2p5vX8kvbHIs5M",
    "de": "18l2XvdeSgxxnd41zQ5AQb2VazfieWuXQ",
    "en": "14uq-7Rk9K07YYrQZzyq1wnfqvWF9gOME",
    "it": "1CeExhImfoeT2Lo1L2pRheZcRenrMVBaV",
    "es": "1Xd_3OAYv6Xy4ydzBMjyGV5cnllva44g3",
    "ca": "1VGArzr5dP68vibnBZ6b-pjjRJ_6qlDQi",
    "el": "1ZhuGr4gNaVkTH2F4Zsn-DISU9j1963eV",
    "pt": "1EP1tu6g9JKjNaWhF4Yna3HTvQ_NJkDqt",
    "mt": "1Y1RwAwDgQJcmhqdttE8CpCdz8m1b4i1P",
    "ja": "1i8gzVGXRxTdPZoafHNdHl4M-7SIQN8hN",
    "he": "1derDQmrwthO-jq7hfylvoWxTCkXlroS2",
    "bg": "1ueof7WIGrzZTU6Ls3OnNE-BvTlMpgray",
    "cs": "1kB9bBMROaJnYwZtWFnWwf9TXqBoTZW4t",
    "et": "1sAZ3ohqfYvfPjpnyyzPoL3Y8leni-X9j",
    "hu": "1TyhMgcVsClMnk9mr-pKmCe4GrfclnhG0",
    "lv": "1UtGaSZcf6I8hbMVTV20EDKpt5nuj9DE5",
    "lt": "11Q6PjpMccH3PwnIbFWPX-V63J4jhzNNG",
    "ro": "1tiRk0no-g1NG9bLIkBwMZK5-B43aaZtF",
    "pl": "1-WKKQLRtfsJSC7_QzJzaO_jB0iIZTtcx",
    "ru": "14SmtPfgc5B7XhbN_DVjjaKYmNfvIWNnx",
    "sk": "1l6FPvAeQLtqjbvc9VAahF-IojY8o8FhW",
    "sl": "13BFlJNtHa8Oe8dDM7k6U7n-uat1f5v2c",
    "uk": "1hOA51LLJ7xoRvUQ_wjP4C2bd_HYVjfQM",
    "ko": "1MpDo_e60JwN8pYTBG_Cx680KeMtKVBus",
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
CONTEXT_WINDOW = 5  # ALC context window size: +-5 words around target word

# Preferred transform matrix thresholds (closest to MIN_TF first)
# FastText transforms have threshold suffixes: _10, _15, _25, _50
PREFERRED_THRESHOLDS = [10, 15, 25, 50]


def tokenize(text: str, lang: str):
    """
    Tokenize text using ICU BreakIterator for language-aware word segmentation.

    Args:
        text: Input text to tokenize
        lang: Language code (e.g., "en", "de", "fr")

    Returns:
        List of lowercase alphabetic tokens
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

    Args:
        matrix: Array of vectors to normalize (shape: num_docs x dimensions)

    Returns:
        L2-normalized matrix where each row has Euclidean norm = 1
    """
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(matrix, norms, out=matrix, where=norms != 0)


def ensure_pretrained_model(lang: str) -> Optional[Path]:
    """
    Check for ALC FastText model and auto-download from Google Drive if missing.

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
        print(f"[ALC FastText] skip {lang}: no Google Drive file ID mapped.")
        return None

    url = f"https://drive.google.com/uc?id={file_id}"
    print(f"[ALC FastText] Downloading fasttext_model_{lang}wiki.bin ...")
    try:
        gdown.download(url, str(model_path), quiet=False)
        if model_path.exists():
            print(f"[ALC FastText] Saved model to {model_path}")
            return model_path
        else:
            print(f"[ALC FastText] skip {lang}: download produced no file.")
            return None
    except Exception as e:
        print(f"[ALC FastText] skip {lang}: download failed: {e}")
        model_path.unlink(missing_ok=True)
        return None


def load_model(lang: str, cache: Optional[dict] = None) -> Optional[Any]:
    """
    Load FastText model for the specified language.

    Args:
        lang: Language code (e.g., "en", "de")
        cache: Optional dict to cache loaded models

    Returns:
        FastText model object or None if model not available
    """
    model_path = ensure_pretrained_model(lang)
    if model_path is None:
        return None

    model = fasttext.load_model(str(model_path))
    if cache is not None:
        cache[lang] = model
    return model


def ensure_transform_matrix(lang: str) -> Optional[Path]:
    """
    Check for ALC FastText transform matrix (.rds) and download if missing.

    Transform matrices are 300x300 matrices that convert context averages
    into context-specific word vectors (the core of the ALC method).

    Strategy:
    1. Check TRANSFORM_DIR for existing .rds files matching the language
    2. If found, select the best threshold (closest to MIN_TF)
    3. If not found, download from Google Drive language folder

    Args:
        lang: Language code

    Returns:
        Path to .rds file, or None if unavailable
    """
    # Check for existing transform files
    existing = list(TRANSFORM_DIR.glob(f"fasttext_transform_{lang}wiki*.rds"))
    if existing:
        return _select_best_rds(existing, lang)

    # Download from Google Drive folder
    folder_id = ALC_FOLDER_IDS.get(lang)
    if folder_id is None:
        print(f"[ALC Transform] skip {lang}: no Google Drive folder ID mapped.")
        return None

    print(f"[ALC Transform] Downloading transform matrix for {lang}...")
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            gdown.download_folder(
                id=folder_id,
                output=tmp_dir,
                quiet=False,
                remaining_ok=True,
            )
            # Find fasttext transform .rds files in downloaded tree
            rds_files = list(Path(tmp_dir).rglob(f"fasttext_transform_{lang}wiki*.rds"))
            if not rds_files:
                # Broader search
                rds_files = list(Path(tmp_dir).rglob("fasttext_transform*.rds"))

            if rds_files:
                # Copy all matching .rds files to TRANSFORM_DIR
                for rds in rds_files:
                    dest = TRANSFORM_DIR / rds.name
                    shutil.copy2(rds, dest)
                    print(f"[ALC Transform] Saved {rds.name}")

                saved = list(TRANSFORM_DIR.glob(f"fasttext_transform_{lang}wiki*.rds"))
                if saved:
                    return _select_best_rds(saved, lang)

            print(f"[ALC Transform] skip {lang}: no transform .rds found in download.")
            return None

    except Exception as e:
        print(f"[ALC Transform] skip {lang}: download failed: {e}")
        return None


def _select_best_rds(candidates: list, lang: str) -> Optional[Path]:
    """
    Select the best transform .rds file by threshold preference.

    Prefers thresholds closest to MIN_TF=5: 10 > 15 > 25 > 50.

    Args:
        candidates: List of .rds file paths
        lang: Language code

    Returns:
        Best matching .rds path, or first available as fallback
    """
    for threshold in PREFERRED_THRESHOLDS:
        pattern = f"fasttext_transform_{lang}wiki_{threshold}.rds"
        for candidate in candidates:
            if candidate.name == pattern:
                return candidate
    # Fallback: return first available
    return candidates[0] if candidates else None


def load_transform_matrix(lang: str) -> Optional[np.ndarray]:
    """
    Load the ALC transform matrix from .rds file.

    The transform matrix is a 300x300 matrix learned from a large corpus.
    It converts context window averages into context-specific word vectors:
        alc_vec = transform_matrix @ context_avg

    Args:
        lang: Language code

    Returns:
        numpy array of shape (300, 300), or None if unavailable
    """
    rds_path = ensure_transform_matrix(lang)
    if rds_path is None:
        return None

    try:
        result = pyreadr.read_r(str(rds_path))
        # OrderedDict with one entry; value is a pandas DataFrame
        df = list(result.values())[0]
        matrix = df.values.astype(np.float64)

        if matrix.shape != (DIM, DIM):
            print(
                f"[ALC Transform] WARNING: Expected ({DIM},{DIM}), "
                f"got {matrix.shape} from {rds_path.name}"
            )
            return None

        print(f"[ALC Transform] Loaded {matrix.shape} matrix from {rds_path.name}")
        return matrix

    except Exception as e:
        print(f"[ALC Transform] Failed to read {rds_path.name}: {e}")
        return None


def filter_tokens_by_min_tf(tokens_list, min_tf: int, debug_label: str = ""):
    """
    Filter out rare words based on term frequency across all documents.

    Args:
        tokens_list: List of token lists, one per document
        min_tf: Minimum frequency threshold
        debug_label: Optional label for debug output

    Returns:
        Filtered token lists with rare words removed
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


def build_alc_embeddings(tokens_list, model, transform_matrix):
    """
    Compute ALC (A La Carte) context-specific word vectors for all documents.

    For each word occurrence at position i in a document:
    1. Gather context words in a window of +-CONTEXT_WINDOW around i
    2. Compute mean of pre-trained vectors for context words
    3. Multiply: alc_vec = transform_matrix @ context_mean

    This gives each word occurrence a unique context-dependent vector.
    Same word in different contexts gets different vectors.

    Args:
        tokens_list: List of token lists (one per document)
        model: FastText model with get_word_vector() method
        transform_matrix: 300x300 numpy array

    Returns:
        Tuple of (doc_mean_vecs, per_doc_type_vecs):
        - doc_mean_vecs: np.ndarray (num_docs x 300) mean over all ALC occurrence vectors
        - per_doc_type_vecs: list of dicts [{word: avg_alc_vector}] per document
          (used for TF-IDF aggregation — each word type's ALC vectors are averaged)
    """
    n_docs = len(tokens_list)
    doc_mean_vecs = np.zeros((n_docs, DIM), dtype=np.float32)
    per_doc_type_vecs = []  # list of {word: avg_alc_vec} dicts

    for doc_idx, tokens in enumerate(tokens_list):
        if not tokens:
            per_doc_type_vecs.append({})
            continue

        # Pre-compute all pre-trained vectors for unique tokens in this document
        pretrained_cache = {}
        for tok in set(tokens):
            pretrained_cache[tok] = model.get_word_vector(tok)

        # Running sum for document-level mean (memory efficient)
        doc_vec_sum = np.zeros(DIM, dtype=np.float64)
        doc_vec_count = 0

        # Per-type accumulator: {word: [sum_vec, count]}
        type_accum = {}

        n_tokens = len(tokens)
        for i, target_word in enumerate(tokens):
            # Gather context window: positions [i-5, i-1] and [i+1, i+5]
            context_start = max(0, i - CONTEXT_WINDOW)
            context_end = min(n_tokens, i + CONTEXT_WINDOW + 1)

            context_vecs = []
            for j in range(context_start, context_end):
                if j == i:
                    continue  # Skip the target word itself
                context_vecs.append(pretrained_cache[tokens[j]])

            if not context_vecs:
                # No context available (single-token document)
                alc_vec = np.zeros(DIM, dtype=np.float32)
            else:
                # Mean of context pre-trained vectors
                context_mean = np.mean(context_vecs, axis=0).astype(np.float64)
                # Apply transform: (300,300) @ (300,) = (300,)
                alc_vec = (transform_matrix @ context_mean).astype(np.float32)

            # Accumulate for document mean
            doc_vec_sum += alc_vec.astype(np.float64)
            doc_vec_count += 1

            # Accumulate for per-type averaging
            if target_word not in type_accum:
                type_accum[target_word] = [np.zeros(DIM, dtype=np.float64), 0]
            type_accum[target_word][0] += alc_vec.astype(np.float64)
            type_accum[target_word][1] += 1

        # Document-level mean
        if doc_vec_count > 0:
            doc_mean_vecs[doc_idx] = (doc_vec_sum / doc_vec_count).astype(np.float32)

        # Per-type average ALC vectors (for TF-IDF)
        type_avg = {}
        for word, (vec_sum, count) in type_accum.items():
            type_avg[word] = (vec_sum / count).astype(np.float32)
        per_doc_type_vecs.append(type_avg)

        # Progress indicator
        if (doc_idx + 1) % 200 == 0:
            print(f"[ALC FastText] Processed {doc_idx + 1}/{n_docs} documents...")

    print(f"[ALC FastText] Completed ALC computation for {n_docs} documents.")
    return doc_mean_vecs, per_doc_type_vecs


def build_alc_tfidf_embeddings(
    tokens_list, per_doc_type_vecs, train_mask, debug_label: str = ""
):
    """
    Build TF-IDF weighted document embeddings using ALC word vectors.

    Unlike standard TF-IDF where each word has ONE vector across all docs,
    ALC gives each word a different vector in each document (averaged across
    occurrences of that word type within that document).

    Process:
    1. Build count matrix and fit TfidfTransformer on training data
    2. For each document, compute: sum of (tfidf_weight * alc_type_vec)
    3. Normalize by TF-IDF weight sum, then L2 normalize

    Args:
        tokens_list: List of token lists per document
        per_doc_type_vecs: Per-document dict of {word: avg_alc_vec}
        train_mask: Boolean mask for training documents
        debug_label: Optional label for debug output

    Returns:
        np.ndarray of shape (num_docs, 300)
    """
    n_docs = len(tokens_list)

    # Build count matrix using CountVectorizer
    vectorizer = CountVectorizer(
        tokenizer=lambda x: x,
        preprocessor=lambda x: x,
        token_pattern=None,
        lowercase=False,
    )
    try:
        counts_all = vectorizer.fit_transform(tokens_list)
        terms = vectorizer.get_feature_names_out()
    except ValueError:
        if DEBUG_TFIDF:
            label = f" {debug_label}" if debug_label else ""
            print(f"[alc_tfidf]{label} empty vocabulary on all documents")
        return np.zeros((n_docs, DIM), dtype=np.float32)

    if counts_all.shape[1] == 0:
        if DEBUG_TFIDF:
            label = f" {debug_label}" if debug_label else ""
            print(f"[alc_tfidf]{label} empty vocabulary on all documents")
        return np.zeros((n_docs, DIM), dtype=np.float32)

    # Restrict to the train vocabulary: a term absent from every train document
    # would otherwise receive the maximum smooth-IDF weight on test documents.
    # Policy: fixed train vocabulary, test-only terms ignored.
    train_df = np.asarray((counts_all[train_mask] > 0).sum(axis=0)).ravel()
    keep = train_df > 0
    if not keep.any():
        if DEBUG_TFIDF:
            label = f" {debug_label}" if debug_label else ""
            print(f"[alc_tfidf]{label} empty train vocabulary")
        return np.zeros((n_docs, DIM), dtype=np.float32)
    counts_all = counts_all[:, keep]
    terms = terms[keep]

    # Fit TF-IDF on training data only (prevent data leakage)
    transformer = TfidfTransformer()
    try:
        transformer.fit(counts_all[train_mask])
    except ValueError:
        if DEBUG_TFIDF:
            label = f" {debug_label}" if debug_label else ""
            print(f"[alc_tfidf]{label} empty vocabulary on training data")
        return np.zeros((n_docs, DIM), dtype=np.float32)

    tfidf = transformer.transform(counts_all)  # sparse (n_docs, n_terms)

    # For each document, weighted sum of ALC type vectors
    doc_vecs = np.zeros((n_docs, DIM), dtype=np.float32)

    for doc_idx in range(n_docs):
        type_vecs = per_doc_type_vecs[doc_idx]
        if not type_vecs:
            continue

        # Get non-zero TF-IDF entries for this document
        row = tfidf.getrow(doc_idx)
        indices = row.indices
        values = row.data

        weighted_sum = np.zeros(DIM, dtype=np.float64)
        weight_total = 0.0

        for col_idx, tfidf_weight in zip(indices, values):
            term = terms[col_idx]
            if term in type_vecs:
                weighted_sum += tfidf_weight * type_vecs[term].astype(np.float64)
                weight_total += tfidf_weight

        if weight_total > 0:
            doc_vecs[doc_idx] = (weighted_sum / weight_total).astype(np.float32)

    if L2_NORMALIZE:
        doc_vecs = l2_normalize(doc_vecs)

    return doc_vecs


def save_embedding_csv(out_prefix: Path, doc_ids: np.ndarray, y: np.ndarray, X: np.ndarray):
    """
    Save embeddings and labels to CSV files.

    Creates two files:
        - {prefix}.x.csv: document IDs and embedding features (dim_0, ..., dim_299)
        - {prefix}.y.csv: document IDs and CHES target scores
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
    Main pipeline: load data, compute ALC FastText embeddings, save train/test splits.

    Pipeline overview:
        1. Load input CSVs (manifestos + CHES scores)
        2. For each dataset (match_close, match_avg):
           3. For each language:
              4. Load FastText model (pre-trained vectors)
              5. Load ALC transform matrix (300x300 .rds)
              6. Tokenize documents
              7. Filter rare words (MIN_TF)
              8. Compute ALC context-specific word vectors
              9. For each embedding method (mean, tfidf):
                 10. For each CHES target:
                     11. Split into train/test
                     12. Save embeddings to CSV

    Output structure:
        Data/Processed/rm/embedding/alc_fasttext/{dataset}/{lang}/{method}/
            train_data_{target}_{lang}_{method}.x.csv
            train_data_{target}_{lang}_{method}.y.csv
            test_data_{target}_{lang}_{method}.x.csv
            test_data_{target}_{lang}_{method}.y.csv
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
    target_ches = [
        c
        for c in target_ches
        if c not in {"mip_one", "mip_two", "mip_three", "chesversion", "seatperc"}
    ]

    datasets = {
        "match_close": match_close,
        "match_avg": match_avg,
    }

    summary_rows = []  # Collect train/test counts for summary CSV

    # Main processing loop
    for dataset_name, dataset1 in datasets.items():
        if SAMPLE_SIZE is not None:
            dataset1 = dataset1.sample(n=SAMPLE_SIZE, random_state=0)

        dataset1 = dataset1[dataset1["text"].notna()].copy()

        if "language_norm" not in dataset1.columns:
            dataset1["language_norm"] = dataset1["language"].astype(str).str.lower()

        languages = dataset1["language_norm"].dropna().unique().tolist()

        for lang in languages:
            data_subset = dataset1[dataset1["language_norm"] == lang].copy()
            if data_subset.empty:
                continue

            # Resume: skip a language only if a prior run FINISHED it (the
            # .complete marker is written after all methods/targets are saved).
            # Checking for any *.x.csv here would permanently freeze a language
            # that crashed mid-run with partial outputs.
            done_marker = OUTPUT_DIR / dataset_name / lang / ".complete"
            if done_marker.exists():
                print(f"[ALC FastText] Skipping {lang}/{dataset_name}: marked complete")
                continue

            # Load FastText model (pre-trained vectors)
            model = load_model(lang)
            if model is None:
                print(f"Skipping language without ALC FastText model: {lang}")
                continue

            # Load ALC transform matrix
            transform_matrix = load_transform_matrix(lang)
            if transform_matrix is None:
                print(f"Skipping {lang}: no ALC transform matrix available")
                del model
                gc.collect()
                continue

            print(f"\n{'='*60}")
            print(f"[ALC FastText] Processing {lang} ({len(data_subset)} docs) "
                  f"in {dataset_name}")
            print(f"{'='*60}")

            doc_ids = data_subset["manifesto_id"].tolist()
            tokens_list = [tokenize(txt, lang) for txt in data_subset["text"].tolist()]
            tokens_list = filter_tokens_by_min_tf(
                tokens_list, MIN_TF, debug_label=f"lang={lang}"
            )

            # Compute ALC context-specific word vectors
            doc_mean_vecs, per_doc_type_vecs = build_alc_embeddings(
                tokens_list, model, transform_matrix
            )

            # Prepare mean embeddings
            embeddings = {}
            if "mean" in EMBED_METHODS:
                if L2_NORMALIZE:
                    doc_mean_vecs = l2_normalize(doc_mean_vecs)
                embeddings["mean"] = doc_mean_vecs

            # Process each embedding method
            for method in EMBED_METHODS:
                if method == "mean":
                    if "mean" not in embeddings:
                        continue
                elif method == "tfidf":
                    pass  # Built per-target below
                else:
                    continue

                out_dir = OUTPUT_DIR / dataset_name / lang / method
                out_dir.mkdir(parents=True, exist_ok=True)

                order = pd.Index(doc_ids)

                for target in target_ches:
                    final_data = data_subset[["manifesto_id", target]].rename(
                        columns={"manifesto_id": "target_doc_id", target: "ches_target"}
                    )
                    final_data = final_data.set_index("target_doc_id").reindex(order)

                    y = pd.to_numeric(
                        final_data["ches_target"], errors="coerce"
                    ).to_numpy()
                    train_mask = ~np.isnan(y)
                    test_mask = np.isnan(y)

                    # Build embeddings for this method
                    if method == "tfidf":
                        doc_vecs = build_alc_tfidf_embeddings(
                            tokens_list,
                            per_doc_type_vecs,
                            train_mask,
                            debug_label=f"lang={lang} target={target}",
                        )
                    else:
                        doc_vecs = embeddings[method]

                    # Split into train and test
                    X_train = doc_vecs[train_mask]
                    y_train = y[train_mask]
                    X_test = doc_vecs[test_mask]
                    y_test = y[test_mask]

                    summary_rows.append({
                        "feature_type": "alc_fasttext",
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

            # All methods/targets saved for this language: mark it complete so
            # a resume run can skip it safely.
            done_marker.parent.mkdir(parents=True, exist_ok=True)
            done_marker.touch()

            # Free memory
            del model, transform_matrix, per_doc_type_vecs
            gc.collect()

    # Save train/test summary. Merge with an existing summary so resume runs
    # don't erase rows for languages completed in earlier runs.
    summary_path = OUTPUT_DIR / "train_test_summary.csv"
    summary_df = pd.DataFrame(summary_rows)
    if summary_df.empty:
        print("[ALC FastText] No new summary rows; keeping existing summary.")
    else:
        if summary_path.exists():
            prev = pd.read_csv(summary_path)
            done_keys = set(
                map(tuple, summary_df[["dataset", "language"]].drop_duplicates().values)
            )
            keep_mask = ~prev.apply(
                lambda r: (r["dataset"], r["language"]) in done_keys, axis=1
            )
            summary_df = pd.concat([prev[keep_mask], summary_df], ignore_index=True)
        summary_df.to_csv(summary_path, index=False)


if __name__ == "__main__":
    main()
