"""Shared settings and helpers for the static/ALC embedding scripts
(train_fasttext, train_fasttext_wiki, train_glove_wiki, train_aligned_fasttext,
train_alc_fasttext_wiki, train_alc_glove_wiki).

Moved here verbatim on 2026-12-30: every function below was identical (same
AST, docstrings aside) in each script that used it, and the settings had the
same value everywhere, so outputs are unchanged. Keeping one copy keeps the
families on exactly the same preprocessing (fair comparison).
"""

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from icu import BreakIterator, Locale
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

DIM = 300   # FastText vector dimensions (fixed by pretrained models)
L2_NORMALIZE = True  # Normalize vectors to unit length for fair comparison
MIN_TF = 5  # Minimum term frequency - remove words appearing less than 5 times
DEBUG_TFIDF = True  # Print debug information during TF-IDF processing

# A truncated vector file (interrupted download) parses into a tiny
# vocabulary without any error. Wikipedia vector files hold >= 10^5 words, so
# anything below this is refused (pipeline review 2026-12-30).
MIN_VOCAB = 10_000


def vocab_ok(word_vectors, path, tag: str, lang: str) -> bool:
    """False (with a message) if a loaded vector file looks truncated."""
    if len(word_vectors) >= MIN_VOCAB:
        return True
    print(f"[{tag}] skip {lang}: only {len(word_vectors)} vectors in {path} "
          f"(< {MIN_VOCAB}); likely a truncated download - delete the file "
          f"and rerun.")
    return False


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
