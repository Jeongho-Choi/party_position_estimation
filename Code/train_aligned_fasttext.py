# Build document embeddings from RCSLS-ALIGNED fastText wiki vectors
# (Joulin et al. 2018; https://fasttext.cc/docs/en/aligned-vectors.html).
#
# Why this representation exists (design notes):
# - The aligned vectors are the wiki fastText vectors mapped into ONE shared
#   cross-lingual space. Per-language they serve as the control arm for the
#   Stage-2 pooled (multilingual) experiments: aligned-vs-wiki_fasttext
#   isolates the cost of the alignment transform, pooled-vs-per-language
#   aligned isolates the benefit of pooling.
# - Distribution is .vec text (word vectors only, no subword info), so OOV
#   tokens are DROPPED, like GloVe. Coverage is recorded per language and must
#   be consulted when interpreting results (decision 2026-07: accept and
#   measure; a least-squares re-alignment of the .bin subword vectors remains
#   a possible later upgrade).
#
# Output structure mirrors the other embedding scripts:
#   Data/Processed/rm/embedding/aligned_fasttext/{dataset}/{lang}/{method}/
#       train_data_{target}_{lang}_{method}.x.csv / .y.csv
#       test_data_{target}_{lang}_{method}.x.csv / .y.csv

from pathlib import Path
from typing import Optional, Dict

import gc
import ssl
import urllib.request

import certifi
import numpy as np
import pandas as pd

from collections import Counter
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

from icu import BreakIterator, Locale
from paths import PROCESSED, RM  # Data/Raw, Data/Processed, Data/Processed/rm

# ================================
# PATH CONFIGURATION
# ================================
ROOT = Path(__file__).resolve().parent.parent
MATCH_CLOSE_CSV = PROCESSED / "match_close.csv"
MATCH_AVG_CSV = PROCESSED / "match_avg.csv"
CHES_CSV = PROCESSED / "ches_combine.csv"
OUTPUT_DIR = RM / "embedding" / "aligned_fasttext"
MODEL_DIR = OUTPUT_DIR / "pre_trained_models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ================================
# ALIGNED VECTOR DISTRIBUTION
# ================================
# Official direct links: wiki.{lang}.align.vec (44 languages).
ALIGNED_URL = "https://dl.fbaipublicfiles.com/fasttext/vectors-aligned/wiki.{lang}.align.vec"
ALIGNED_LANGS = {
    "af", "ar", "bg", "bn", "bs", "ca", "cs", "da", "de", "el", "en", "es",
    "et", "fa", "fi", "fr", "he", "hi", "hr", "hu", "id", "it", "ko", "lt",
    "lv", "mk", "ms", "nl", "no", "pl", "pt", "ro", "ru", "sk", "sl", "sq",
    "sv", "ta", "th", "tl", "tr", "uk", "vi", "zh",
}

# ================================
# HYPERPARAMETERS (identical to the other static embedding scripts)
# ================================
DIM = 300
L2_NORMALIZE = True
MIN_TF = 5
SAMPLE_SIZE = None
EMBED_METHODS = ("mean", "tfidf")
DEBUG_TFIDF = True


def tokenize(text: str, lang: str):
    """ICU language-aware tokenization -> lowercase alphabetic tokens."""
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
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(matrix, norms, out=matrix, where=norms != 0)


def load_aligned_vectors(lang: str) -> Optional[Dict[str, np.ndarray]]:
    """
    Load aligned fastText vectors for one language, downloading on demand.

    Downloads go to a .part file first and are renamed only on success, so an
    interrupted run never leaves a truncated file that would silently load as
    a tiny garbage vocabulary on the next run.
    """
    if lang not in ALIGNED_LANGS:
        print(f"[Aligned fastText] skip {lang}: not in the 44-language aligned release.")
        return None

    vec_path = MODEL_DIR / f"wiki.{lang}.align.vec"
    if not vec_path.exists():
        url = ALIGNED_URL.format(lang=lang)
        tmp_path = vec_path.with_suffix(".vec.part")
        print(f"[Aligned fastText] downloading {url}")
        try:
            ctx = ssl.create_default_context(cafile=certifi.where())
            with urllib.request.urlopen(url, context=ctx) as resp, open(tmp_path, "wb") as out:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
            tmp_path.replace(vec_path)
        except Exception as e:
            print(f"[Aligned fastText] skip {lang}: download failed: {e}")
            tmp_path.unlink(missing_ok=True)
            return None

    word_vectors: Dict[str, np.ndarray] = {}
    with open(vec_path, "r", encoding="utf-8", errors="ignore") as f:
        header = f.readline()  # "<n_vectors> <dim>"
        for line in f:
            parts = line.rstrip().split(" ")
            if len(parts) < DIM + 1:
                continue
            word = parts[0]
            try:
                vector = np.array(parts[1 : DIM + 1], dtype=np.float32)
            except ValueError:
                continue
            word_vectors[word] = vector

    print(f"[Aligned fastText] {lang}: {len(word_vectors)} vectors loaded")
    return word_vectors


def build_mean_embeddings(tokens_list, word_vectors: Dict[str, np.ndarray]):
    """Mean of in-vocabulary word vectors; OOV tokens dropped (no subword info)."""
    doc_vecs = np.zeros((len(tokens_list), DIM), dtype=np.float32)
    oov_count = 0
    total_tokens = 0

    for idx, toks in enumerate(tokens_list):
        if not toks:
            continue
        vec_sum = np.zeros(DIM, dtype=np.float32)
        count = 0
        for tok in toks:
            total_tokens += 1
            vec = word_vectors.get(tok)
            if vec is not None:
                vec_sum += vec
                count += 1
            else:
                oov_count += 1
        if count > 0:
            doc_vecs[idx] = vec_sum / count

    coverage = (total_tokens - oov_count) / total_tokens if total_tokens > 0 else 0.0
    if total_tokens > 0:
        print(f"[Aligned OOV] rate: {oov_count / total_tokens * 100:.2f}% ({oov_count}/{total_tokens})")

    if L2_NORMALIZE:
        doc_vecs = l2_normalize(doc_vecs)
    return doc_vecs, coverage


def filter_tokens_by_min_tf(tokens_list, min_tf: int, debug_label: str = ""):
    """Drop tokens below the corpus-level MIN_TF (label-free, shared across targets)."""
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
    """TF-IDF weighted mean of word vectors; train-only vocabulary and IDF."""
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

    transformer = TfidfTransformer()
    try:
        transformer.fit(counts_all[train_mask])  # IMPORTANT: fit only on training data!
    except ValueError:
        if DEBUG_TFIDF:
            label = f" {debug_label}" if debug_label else ""
            print(f"[tfidf]{label} empty vocabulary on training data")
        return np.zeros((len(train_mask), DIM), dtype=np.float32)

    tfidf = transformer.transform(counts_all).astype(np.float32)
    doc_vecs = tfidf @ word_matrix

    weight_sum = np.asarray(tfidf.sum(axis=1)).reshape(-1)
    zero_mask = weight_sum == 0
    weight_sum[zero_mask] = 1.0
    doc_vecs = doc_vecs / weight_sum[:, None]
    doc_vecs[zero_mask] = 0.0

    if L2_NORMALIZE:
        doc_vecs = l2_normalize(doc_vecs)
    return doc_vecs


def save_embedding_csv(out_prefix: Path, doc_ids: np.ndarray, y: np.ndarray, X: np.ndarray):
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    x_df = pd.DataFrame(X, columns=[f"dim_{i}" for i in range(X.shape[1])])
    x_df.insert(0, "doc_id", doc_ids)
    x_df.to_csv(out_prefix.with_suffix(".x.csv"), index=False, encoding="utf-8")
    y_df = pd.DataFrame({"doc_id": doc_ids, "ches_target": y})
    y_df.to_csv(out_prefix.with_suffix(".y.csv"), index=False, encoding="utf-8")


def main():
    match_close = pd.read_csv(MATCH_CLOSE_CSV)
    match_avg = pd.read_csv(MATCH_AVG_CSV)
    ches_df = pd.read_csv(CHES_CSV)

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

    summary_rows = []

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

            word_vectors = load_aligned_vectors(lang)
            if word_vectors is None:
                continue

            doc_ids = data_subset["manifesto_id"].tolist()
            tokens_list = [tokenize(txt, lang) for txt in data_subset["text"].tolist()]
            tokens_list = filter_tokens_by_min_tf(tokens_list, MIN_TF, debug_label=f"lang={lang}")

            embeddings = {}
            emb_coverage = None
            if "mean" in EMBED_METHODS:
                embeddings["mean"], emb_coverage = build_mean_embeddings(tokens_list, word_vectors)

            tfidf_counts = None
            tfidf_word_matrix = None
            if "tfidf" in EMBED_METHODS:
                vectorizer = CountVectorizer(
                    tokenizer=lambda x: x,
                    preprocessor=lambda x: x,
                    token_pattern=None,
                    lowercase=False,
                )
                try:
                    tfidf_counts = vectorizer.fit_transform(tokens_list)
                    terms = vectorizer.get_feature_names_out()

                    # Keep only in-vocabulary terms (aligned .vec has no subword
                    # info, so OOV terms cannot receive vectors -- same as GloVe)
                    valid_terms = [t for t in terms if t in word_vectors]
                    if valid_terms:
                        term_to_idx = {term: idx for idx, term in enumerate(terms)}
                        valid_indices = [term_to_idx[t] for t in valid_terms]
                        tfidf_counts = tfidf_counts[:, valid_indices]
                        tfidf_word_matrix = np.vstack(
                            [word_vectors[t] for t in valid_terms]
                        ).astype(np.float32)
                        oov_terms = len(terms) - len(valid_terms)
                        if oov_terms > 0:
                            print(f"[TF-IDF OOV] Skipped {oov_terms}/{len(terms)} terms not in aligned vocabulary")
                    else:
                        tfidf_counts = None
                        print("[TF-IDF OOV] No valid terms found in aligned vocabulary")
                except ValueError:
                    tfidf_counts = None
                    tfidf_word_matrix = None

            for method in EMBED_METHODS:
                if method == "mean":
                    if "mean" not in embeddings:
                        continue
                elif method == "tfidf":
                    if tfidf_counts is None or tfidf_word_matrix is None:
                        continue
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
                        "feature_type": "aligned_fasttext",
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

            del word_vectors
            gc.collect()

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUTPUT_DIR / "train_test_summary.csv", index=False)
    print(f"[Aligned fastText] complete: summary at {OUTPUT_DIR / 'train_test_summary.csv'}")


if __name__ == "__main__":
    main()
