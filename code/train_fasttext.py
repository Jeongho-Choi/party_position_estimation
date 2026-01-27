# This script builds document-level FastText embeddings and splits them into
# train/test sets for each CHES target. It works language-by-language and
# saves outputs as CSV files with X, y, and document IDs.

import os
from pathlib import Path
import sys
from typing import Any, Optional

import numpy as np
import pandas as pd

from collections import Counter
import fasttext
import fasttext.util
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

from icu import BreakIterator, Locale

import ssl
import certifi

ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())

ROOT = Path(__file__).resolve().parent.parent
MATCH_CLOSE_CSV = ROOT / "source_data" / "match_close.csv"
MATCH_AVG_CSV = ROOT / "source_data" / "match_avg.csv"
CHES_CSV = ROOT / "source_data" / "ches_combine.csv" 
OUTPUT_DIR = ROOT / "rm" / "embedding" / "fasttext"
MODEL_DIR = OUTPUT_DIR / "pre_trained_models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DIM = 300   
L2_NORMALIZE = True
MIN_TF = 5
SAMPLE_SIZE = None
EMBED_METHODS = ("mean", "tfidf")
DEBUG_TFIDF = True


def tokenize(text: str, lang: str):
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


def ensure_pretrained_model(lang: str) -> Optional[Path]:
    model_path = MODEL_DIR / f"cc.{lang}.300.bin"
    if model_path.exists():
        return model_path
    try:
        fasttext.util.download_model(lang, if_exists="ignore")
    except Exception:
        print(f"[fasttext] skip {lang}: pretrained model not available.")
        return None

    downloaded = Path(f"cc.{lang}.300.bin")
    downloaded_gz = Path(f"cc.{lang}.300.bin.gz")

    if downloaded.exists():
        downloaded.replace(model_path)
        if downloaded_gz.exists():
            downloaded_gz.unlink()
        return model_path

    print(f"[fasttext] skip {lang}: download did not produce model file.")
    return None


def load_model(lang: str, cache: dict) -> Optional[Any]:
    if lang in cache:
        return cache[lang]

    model_path = ensure_pretrained_model(lang)
    if model_path is None:
        return None

    model = fasttext.load_model(str(model_path))
    cache[lang] = model
    return model


def build_mean_embeddings(tokens_list, model):
    doc_vecs = np.zeros((len(tokens_list), DIM), dtype=np.float32)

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


def filter_tokens_by_min_tf(tokens_list, min_tf: int, debug_label: str = ""):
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


def build_tfidf_embeddings(tokens_list, model, train_mask, debug_label: str = ""):
    vectorizer = CountVectorizer(
        tokenizer=lambda x: x,
        preprocessor=lambda x: x,
        token_pattern=None,
        lowercase=False,
    )

    try:
        train_tokens = [tokens_list[i] for i in range(len(tokens_list)) if train_mask[i]]
        counts = vectorizer.fit_transform(train_tokens)
    except ValueError:
        # Empty vocabulary (e.g., all documents tokenized to empty lists).
        if DEBUG_TFIDF:
            empty_docs = sum(1 for toks in tokens_list if not toks)
            label = f" {debug_label}" if debug_label else ""
            print(
                f"[tfidf]{label} empty vocabulary after tokenization; "
                f"docs={len(tokens_list)} empty_docs={empty_docs}"
            )
        return np.zeros((len(tokens_list), DIM), dtype=np.float32)
    terms = vectorizer.get_feature_names_out()
    if terms.size == 0 or counts.shape[1] == 0:
        if DEBUG_TFIDF:
            label = f" {debug_label}" if debug_label else ""
            print(f"[tfidf]{label} empty vocabulary on training data")
        return np.zeros((len(tokens_list), DIM), dtype=np.float32)

    transformer = TfidfTransformer()
    train_tfidf = transformer.fit_transform(counts).astype(np.float32)

    all_counts = vectorizer.transform(tokens_list)
    tfidf = transformer.transform(all_counts).astype(np.float32)

    word_matrix = np.vstack([model.get_word_vector(t) for t in terms]).astype(np.float32)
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
    y_df = pd.DataFrame({"doc_id": doc_ids, "ches_target": y})
    x_df.to_csv(out_prefix.with_suffix(".x.csv"), index=False, encoding="utf-8")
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

    all_langs = []
    for df in datasets.values():
        if "language_norm" in df.columns:
            langs = df["language_norm"].dropna().unique().tolist()
        else:
            langs = df["language"].astype(str).str.lower().dropna().unique().tolist()
        all_langs.extend(langs)

    for lang in sorted(set(all_langs)):
        ensure_pretrained_model(lang)

    model_cache = {}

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

            model = load_model(lang, model_cache)
            if model is None:
                print(f"Skipping language without pretrained model: {lang}")
                continue

            doc_ids = data_subset["manifesto_id"].tolist()
            tokens_list = [tokenize(txt, lang) for txt in data_subset["text"].tolist()]
            tokens_list = filter_tokens_by_min_tf(tokens_list, MIN_TF, debug_label=f"lang={lang}")

            embeddings = {}
            if "mean" in EMBED_METHODS:
                embeddings["mean"] = build_mean_embeddings(tokens_list, model)

            for method, doc_vecs in embeddings.items():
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
                            tokens_list,
                            model,
                            train_mask,
                            debug_label=f"lang={lang} target={target}",
                        )
                    else:
                        doc_vecs = embeddings[method]

                    X_train = doc_vecs[train_mask]
                    y_train = y[train_mask]
                    X_test = doc_vecs[test_mask]
                    y_test = y[test_mask]

                    if X_train.shape[0] == 0 or X_test.shape[0] == 0:
                        continue

                    save_embedding_csv(
                        out_dir / f"train_data_{target}_{lang}_{method}",
                        doc_ids=order[train_mask].to_numpy(),
                        y=y_train,
                        X=X_train,
                    )

                    save_embedding_csv(
                        out_dir / f"test_data_{target}_{lang}_{method}",
                        doc_ids=order[test_mask].to_numpy(),
                        y=y_test,
                        X=X_test,
                    )


if __name__ == "__main__":
    main()
