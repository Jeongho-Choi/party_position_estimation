# This script builds document-level FastText embeddings and splits them into
# train/test sets for each CHES target. It works language-by-language and
# saves outputs as CSV files with X, y, and document IDs.

from pathlib import Path # addressing file paths (good for handling / or \ differences)
import sys
from typing import Any, Optional # for type hinting

import gc # Garbage collection (manage memory)
import numpy as np # Numerical operations (matrix or array)
import pandas as pd # Dataframe manipulation (like tables)

from collections import Counter # Counting word frequencies
import fasttext
import fasttext.util
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

from icu import BreakIterator, Locale

import ssl
import certifi

ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())

#Directory paths
ROOT = Path(__file__).resolve().parent.parent
MATCH_CLOSE_CSV = ROOT / "source_data" / "match_close.csv"
MATCH_AVG_CSV = ROOT / "source_data" / "match_avg.csv"
CHES_CSV = ROOT / "source_data" / "ches_combine.csv" 
OUTPUT_DIR = ROOT / "rm" / "embedding" / "fasttext"
MODEL_DIR = OUTPUT_DIR / "pre_trained_models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True) # Create output directory if it doesn't exist, including parent directories
MODEL_DIR.mkdir(parents=True, exist_ok=True) 

# Embedding parameters
DIM = 300   
L2_NORMALIZE = True
MIN_TF = 5
SAMPLE_SIZE = None
EMBED_METHODS = ("mean", "tfidf") #Document embedding methods to use
DEBUG_TFIDF = True


def tokenize(text: str, lang: str):
    if not lang:
        raise RuntimeError("Missing language for tokenization.")
    text = str(text).lower()
    word_iter = BreakIterator.createWordInstance(Locale(lang)) #Load ICU word tokenizer
    word_iter.setText(text) # Set text for tokenization
    tokens = [] # List to store tokens
    start = word_iter.first()
    for end in word_iter: # Iterate over word boundaries
        raw_token = text[start:end]
        cleaned = "".join(ch for ch in raw_token if ch.isalpha()) # Keep only alphabetic characters
        if cleaned:
            tokens.append(cleaned)
        start = end # Move to the next word boundary
    return tokens


def l2_normalize(matrix: np.ndarray) -> np.ndarray: # Take matrix (type is np.ndarray) as an input and return np.ndarray as an output
    norms = np.linalg.norm(matrix, axis=1, keepdims=True) # Compute L2 norms (length) for each row
    return np.divide(matrix, norms, out=matrix, where=norms != 0) # Normalize rows to unit length, avoiding division by zero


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


def filter_tokens_by_min_tf(tokens_list, min_tf: int, debug_label: str = ""): # Filter tokens based on minimum term frequency
    if min_tf <= 1:
        return tokens_list
    counts = Counter() # set up a counter to count token frequencies
    for toks in tokens_list:
        counts.update(toks)
    keep = {tok for tok, cnt in counts.items() if cnt >= min_tf} # Tokens to keep (set)
    filtered = [[t for t in toks if t in keep] for toks in tokens_list]
    if DEBUG_TFIDF:
        empty_docs = sum(1 for toks in filtered if not toks) # Count empty documents after filtering (to adjust min_tf if needed)
        label = f" {debug_label}" if debug_label else ""
        print(
            f"[min_tf]{label} vocab_before={len(counts)} vocab_after={len(keep)} "
            f"docs={len(tokens_list)} empty_docs={empty_docs}"
        )
    return filtered


def build_tfidf_embeddings(counts_all, word_matrix, train_mask, debug_label: str = ""): #Take dfm, fastText word matrix, train mask, and debug label as inputs
    '''
    Build document embeddings using TF-IDF weighted word vectors.
    
    This function applies TF-IDF weighting to word vectors and performs two-stage 
    normalization to create document-level embeddings suitable for comparison.
    
    Args:
        counts_all: Sparse matrix of word counts for all documents (from CountVectorizer)
                   Shape: (num_documents, vocabulary_size)
        word_matrix: FastText vectors for each word in vocabulary
                    Shape: (vocabulary_size, 300)
        train_mask: Boolean array indicating which documents are training data
                   Shape: (num_documents,)
        debug_label: Optional label for debug messages (default: "")
    
    Returns:
        Document vectors with TF-IDF weighting and L2 normalization
        Shape: (num_documents, 300)
        Returns zero vectors if vocabulary is empty
    
    Process:
        1. Validate inputs (check for empty vocabulary)
        2. Fit TfidfTransformer on training data only (prevents data leakage)
        3. Transform all documents to TF-IDF weights
        4. Matrix multiplication: tfidf @ word_matrix to get weighted embeddings
        5. First normalization: divide by TF-IDF weight sum (adjusts for different 
           numbers of important words per document)
        6. Second normalization: L2 normalize to unit length (ensures fair comparison 
           via cosine similarity = dot product)
    
    Two-stage normalization rationale:
        - Stage 1: Adjusts for varying TF-IDF magnitudes across documents
        - Stage 2: Standardizes vector lengths to 1.0 for efficient similarity computation
        - Both stages are necessary: stage 1 preserves TF-IDF semantics while adjusting 
          scale, stage 2 enables cosine similarity via simple dot product
    '''
    if (
        counts_all is None
        or word_matrix is None
        or counts_all.shape[1] == 0 # is vocabulary empty?
        or word_matrix.shape[0] == 0 # is word vector empty?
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

    transformer = TfidfTransformer()
    try:
        transformer.fit(counts_all[train_mask]) #fit only on training data
    except ValueError:
        if DEBUG_TFIDF:
            label = f" {debug_label}" if debug_label else ""
            print(f"[tfidf]{label} empty vocabulary on training data")
        return np.zeros((len(train_mask), DIM), dtype=np.float32)

    tfidf = transformer.transform(counts_all).astype(np.float32) # Transform all data to TF-IDF representation
    doc_vecs = tfidf @ word_matrix # Matrix multiplication (tfidf and embedding vector) to get document vectors

    weight_sum = np.asarray(tfidf.sum(axis=1)).reshape(-1) # Sum of TF-IDF weights each document for normalization
    zero_mask = weight_sum == 0 # Identify documents with zero total weight
    weight_sum[zero_mask] = 1.0 # Prevent division by zero
    doc_vecs = doc_vecs / weight_sum[:, None] # Normalize document vectors by total weight
    doc_vecs[zero_mask] = 0.0 # Return vectors of zero-weight documents to zero

    if L2_NORMALIZE:
        doc_vecs = l2_normalize(doc_vecs)

    return doc_vecs


def save_embedding_csv(out_prefix: Path, doc_ids: np.ndarray, y: np.ndarray, X: np.ndarray):
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    x_df = pd.DataFrame(X, columns=[f"dim_{i}" for i in range(X.shape[1])])
    x_df.insert(0, "doc_id", doc_ids)
    y_df = pd.DataFrame({"doc_id": doc_ids, "ches_target": y})
    x_df.to_csv(out_prefix.with_suffix(".x.csv"), index=False, encoding="utf-8")
    y_df.to_csv(out_prefix.with_suffix(".y.csv"), index=False, encoding="utf-8")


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

    # Collect all languages across datasets
    all_langs = []
    for df in datasets.values():
        if "language_norm" in df.columns:
            langs = df["language_norm"].dropna().unique().tolist()
        else:
            langs = df["language"].astype(str).str.lower().dropna().unique().tolist()
        all_langs.extend(langs)

    summary_rows = []  # Collect train/test counts for summary CSV

    # Preload FastText models for all languages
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
