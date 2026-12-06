# XNLI-TUNED CONTROL VARIANT of train_xlm_roberta.py (generated 2026-12-06).
# Purpose: reviewer-requested non-political fine-tuning control. The checkpoint
# joeddav/xlm-roberta-large-xnli is FacebookAI/xlm-roberta-large fine-tuned on
# XNLI/MNLI (natural-language inference, no political content), so the
# three-way contrast frozen-XLM-R vs XNLI-XLM-R vs ManifestoBERTa decomposes
# the ManifestoBERTa gain into (a) generic sentence-level fine-tuning repair
# of mean/CLS pooling and (b) the CMP-specific component.
# Scope reduced to what the contrast needs: fixed chunking, match_close only.
#
# This script builds document-level XLM-RoBERTa embeddings and splits them into
# train/test sets for each CHES target. It works language-by-language and
# saves outputs as CSV files with X, y, and document IDs.
#
# Supports two chunking modes:
#   - "fixed": Fixed 256 tokens with stride 128 (50% overlap)
#   - "quasi": Use quasi-sentences if available, fallback to fixed chunking
#
# Supports three pooling methods:
#   - "mean": Average of all token embeddings
#   - "cls": [CLS] token embedding only
#   - "tfidf": TF-IDF weighted token embeddings (experimental)

import sys
sys.stdout.reconfigure(line_buffering=True)  # Flush stdout immediately

from pathlib import Path
from typing import Any, Optional, List, Dict, Tuple

import gc
import os
import numpy as np
import pandas as pd
import torch


from transformers import AutoModel, AutoTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer

# ================================
# PATH CONFIGURATION
# ================================
ROOT = Path(__file__).resolve().parent.parent
MATCH_CLOSE_CSV = ROOT / "source_data" / "match_close.csv"
MATCH_AVG_CSV = ROOT / "source_data" / "match_avg.csv"
QUASI_SENTENCES_CSV = ROOT / "source_data" / "quasi_sentences.csv"
QUASI_SUMMARY_CSV = ROOT / "source_data" / "quasi_sentences_summary.csv"
CHES_CSV = ROOT / "source_data" / "ches_combine.csv"
OUTPUT_DIR = ROOT / "rm" / "embedding" / "xlm_roberta_xnli"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ================================
# MODEL CONFIGURATION
# ================================
# xlm-roberta-LARGE, not base: ManifestoBERTa was fine-tuned from this exact
# checkpoint, so freezing the same model isolates the pure effect of its CMP
# fine-tuning (same architecture, size, dim, and pretraining data).
MODEL_NAME = "joeddav/xlm-roberta-large-xnli"
# The XNLI repo ships only the slow (sentencepiece) tokenizer files; the
# cluster env lacks sentencepiece/tiktoken, so loading it crashes. XNLI
# fine-tuning does not change the vocabulary, so we load the IDENTICAL fast
# tokenizer from the base checkpoint the model was fine-tuned from.
TOKENIZER_NAME = "FacebookAI/xlm-roberta-large"
DIM = 1024  # XLM-RoBERTa large hidden dimension

# ================================
# HYPERPARAMETERS
# ================================
CHUNK_SIZE = 256      # Maximum tokens per chunk
STRIDE = 128          # Overlap between chunks (50%)
BATCH_SIZE = 32       # Batch size for BERT inference
L2_NORMALIZE = True   # Normalize vectors to unit length
CHUNKING_MODES = ["fixed"]  # Chunking strategies
# NOTE: TF-IDF pooling disabled - extremely slow for BERT embeddings (12+ hours per language).
# Subword tokenization makes TF-IDF less effective than word-level embeddings anyway.
# POOLING_METHODS = ["mean", "cls", "tfidf"]
POOLING_METHODS = ["mean", "cls"]  # Pooling methods
SAMPLE_SIZE = None    # Set to int for testing with smaller data
DEBUG = True          # Print debug information

# Stage-3 feature addendum (design 2026-07-28, CLAUDE.md part 25):
# PPE_INCLUDE_UNLABELED_LANGS=1 also embeds languages with ZERO labeled docs
# and saves their TEST-ONLY feature files (n_train == 0), giving prediction
# coverage for zero-label languages. Default off: the Stage-2 comparison
# never uses them. The resume markers make the addendum run cheap — labeled
# languages are already .complete and skip, so only zero-label ones embed.
INCLUDE_UNLABELED_LANGS = os.environ.get("PPE_INCLUDE_UNLABELED_LANGS", "0") == "1"

# Device configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """L2 normalize vectors to unit length."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms != 0)


def load_model_and_tokenizer():
    """Load XLM-RoBERTa model and tokenizer."""
    print(f"[XLM-RoBERTa] Loading model: {MODEL_NAME}")
    print(f"[XLM-RoBERTa] Device: {DEVICE}")

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model = model.to(DEVICE)
    model.eval()

    return model, tokenizer


def chunk_text_fixed(text: str, tokenizer, chunk_size: int = CHUNK_SIZE, stride: int = STRIDE) -> List[str]:
    """
    Split text into overlapping chunks of fixed token size.

    Args:
        text: Input text
        tokenizer: HuggingFace tokenizer
        chunk_size: Maximum tokens per chunk
        stride: Step size between chunks (overlap = chunk_size - stride)

    Returns:
        List of text chunks
    """
    # Tokenize without truncation to get all tokens
    tokens = tokenizer.encode(text, add_special_tokens=False, truncation=False)

    if len(tokens) <= chunk_size:
        return [text]

    chunks = []
    for start in range(0, len(tokens), stride):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text = tokenizer.decode(chunk_tokens, skip_special_tokens=True)
        chunks.append(chunk_text)

        if end >= len(tokens):
            break

    return chunks


def get_quasi_sentences_for_doc(manifesto_id: str, quasi_map: Optional[dict]) -> Optional[List[str]]:
    """
    Get quasi-sentences for a manifesto if available.

    The quasi map only contains annotated documents (true quasi-sentences).
    Documents without quasi-sentences will use fixed chunking as fallback.

    Args:
        manifesto_id: Manifesto identifier
        quasi_map: dict manifesto_id -> list of quasi-sentence texts
                   (prebuilt once; the old per-doc scan of the 2.2M-row
                   DataFrame cost tens of minutes per GPU job)

    Returns:
        List of quasi-sentence texts, or None if not available
    """
    if not quasi_map:
        return None
    texts = quasi_map.get(manifesto_id)
    return texts if texts else None


def mean_pooling(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """
    Mean pooling: average token embeddings weighted by attention mask.

    Args:
        hidden_states: BERT output (batch_size, seq_len, hidden_dim)
        attention_mask: Attention mask (batch_size, seq_len)

    Returns:
        Pooled embeddings (batch_size, hidden_dim)
    """
    mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
    sum_embeddings = torch.sum(hidden_states * mask_expanded, dim=1)
    sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask


def cls_pooling(hidden_states: torch.Tensor) -> torch.Tensor:
    """
    CLS pooling: use [CLS] token embedding only.

    Args:
        hidden_states: BERT output (batch_size, seq_len, hidden_dim)

    Returns:
        CLS embeddings (batch_size, hidden_dim)
    """
    return hidden_states[:, 0, :]


def get_chunk_embeddings(
    chunks: List[str],
    model,
    tokenizer,
    pooling: str = "mean"
) -> np.ndarray:
    """
    Get embeddings for text chunks using BERT.

    Args:
        chunks: List of text chunks
        model: HuggingFace model
        tokenizer: HuggingFace tokenizer
        pooling: "mean" or "cls"

    Returns:
        Chunk embeddings (num_chunks, hidden_dim)
    """
    if not chunks:
        return np.zeros((1, DIM), dtype=np.float32)

    all_embeddings = []

    # Process in batches
    for i in range(0, len(chunks), BATCH_SIZE):
        batch_chunks = chunks[i:i + BATCH_SIZE]

        # Tokenize batch
        inputs = tokenizer(
            batch_chunks,
            return_tensors="pt",
            max_length=CHUNK_SIZE,
            padding=True,
            truncation=True
        )
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

        # Get embeddings
        with torch.no_grad():
            outputs = model(**inputs)

        hidden_states = outputs.last_hidden_state

        # Apply pooling
        if pooling == "cls":
            batch_embeddings = cls_pooling(hidden_states)
        else:  # mean
            batch_embeddings = mean_pooling(hidden_states, inputs["attention_mask"])

        all_embeddings.append(batch_embeddings.cpu().numpy())

    return np.vstack(all_embeddings)


def get_chunk_embeddings_both(
    chunks: List[str],
    model,
    tokenizer,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get both mean and cls embeddings in a single forward pass.

    Returns:
        Tuple of (mean_embeddings, cls_embeddings), each (num_chunks, hidden_dim)
    """
    if not chunks:
        zeros = np.zeros((1, DIM), dtype=np.float32)
        return zeros, zeros

    all_mean = []
    all_cls = []

    for i in range(0, len(chunks), BATCH_SIZE):
        batch_chunks = chunks[i:i + BATCH_SIZE]

        inputs = tokenizer(
            batch_chunks,
            return_tensors="pt",
            max_length=CHUNK_SIZE,
            padding=True,
            truncation=True
        )
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        hidden_states = outputs.last_hidden_state
        all_mean.append(mean_pooling(hidden_states, inputs["attention_mask"]).cpu().numpy())
        all_cls.append(cls_pooling(hidden_states).cpu().numpy())

    return np.vstack(all_mean), np.vstack(all_cls)


def get_document_embedding(
    text: str,
    manifesto_id: str,
    model,
    tokenizer,
    quasi_map: Optional[pd.DataFrame],
    chunking_mode: str,
    pooling: str
) -> Tuple[np.ndarray, str]:
    """
    Get document embedding using specified chunking and pooling.

    Args:
        text: Full document text
        manifesto_id: Document identifier
        model: HuggingFace model
        tokenizer: HuggingFace tokenizer
        quasi_map: DataFrame with quasi-sentences (optional)
        chunking_mode: "fixed" or "quasi"
        pooling: "mean" or "cls"

    Returns:
        Tuple of (document embedding, actual chunking method used)
    """
    actual_method = chunking_mode

    if chunking_mode == "quasi":
        # Try to get quasi-sentences
        quasi_sentences = get_quasi_sentences_for_doc(manifesto_id, quasi_map)
        if quasi_sentences:
            chunks = quasi_sentences
            actual_method = "quasi"
        else:
            # Fallback to fixed chunking
            chunks = chunk_text_fixed(text, tokenizer)
            actual_method = "fixed_fallback"
    else:
        # Fixed chunking
        chunks = chunk_text_fixed(text, tokenizer)

    # Get chunk embeddings
    chunk_embeddings = get_chunk_embeddings(chunks, model, tokenizer, pooling)

    # Average chunk embeddings to get document embedding
    doc_embedding = np.mean(chunk_embeddings, axis=0)

    return doc_embedding, actual_method


def get_token_embeddings_cached(
    texts: List[str],
    manifesto_ids: List[str],
    model,
    tokenizer,
    chunking_mode: str,
    quasi_map: Optional[pd.DataFrame],
) -> List[List[Tuple[List[str], np.ndarray, str]]]:
    """
    Get token-level embeddings for all documents (GPU inference, done ONCE).
    Uses float16 to halve memory usage.

    Returns a list (per document) of lists (per chunk) of tuples:
        (tokens, hidden_states_fp16, chunk_text)
    """
    all_doc_chunks = []

    for idx, (text, manifesto_id) in enumerate(zip(texts, manifesto_ids)):
        doc_chunks = []

        if not text or pd.isna(text):
            all_doc_chunks.append(doc_chunks)
            continue

        # Get chunks based on chunking mode
        if chunking_mode == "quasi":
            quasi_sentences = get_quasi_sentences_for_doc(manifesto_id, quasi_map)
            if quasi_sentences:
                chunks = quasi_sentences
            else:
                chunks = chunk_text_fixed(text, tokenizer)
        else:
            chunks = chunk_text_fixed(text, tokenizer)

        # Process chunks in batches for efficiency
        for batch_start in range(0, len(chunks), BATCH_SIZE):
            batch_chunks = chunks[batch_start:batch_start + BATCH_SIZE]

            inputs = tokenizer(
                batch_chunks,
                return_tensors="pt",
                max_length=CHUNK_SIZE,
                padding=True,
                truncation=True
            )
            inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model(**inputs)

            # Process each item in the batch
            for j in range(len(batch_chunks)):
                hidden_states = outputs.last_hidden_state[j].cpu().numpy().astype(np.float16)
                tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][j].cpu().numpy())
                doc_chunks.append((tokens, hidden_states, batch_chunks[j]))

        all_doc_chunks.append(doc_chunks)

        if DEBUG and (idx + 1) % 50 == 0:
            print(f"    [tfidf cache] {idx + 1}/{len(texts)} docs processed (GPU)")

    return all_doc_chunks


def build_tfidf_from_cache(
    cached_chunks: List[List[Tuple[List[str], np.ndarray, str]]],
    texts: List[str],
    tokenizer,
    train_mask: np.ndarray,
    debug_label: str = ""
) -> np.ndarray:
    """
    Build TF-IDF weighted embeddings from cached token embeddings (CPU only).
    """
    doc_embeddings = np.zeros((len(texts), DIM), dtype=np.float32)

    train_texts = [texts[i] for i in range(len(texts)) if train_mask[i]]

    if not train_texts:
        if DEBUG:
            print(f"[tfidf]{debug_label} empty vocabulary on training data")
        return doc_embeddings

    tfidf = TfidfVectorizer(
        analyzer='word',
        tokenizer=lambda x: tokenizer.tokenize(x),
        lowercase=False,
        max_features=50000
    )

    try:
        tfidf.fit(train_texts)
    except ValueError:
        if DEBUG:
            print(f"[tfidf]{debug_label} failed to fit TF-IDF")
        return doc_embeddings

    vocab = tfidf.get_feature_names_out()

    for idx, doc_chunks in enumerate(cached_chunks):
        if not doc_chunks:
            continue

        chunk_embeddings = []

        for tokens, hidden_states, chunk_text in doc_chunks:
            try:
                tfidf_vec = tfidf.transform([chunk_text]).toarray()[0]
                token_to_weight = dict(zip(vocab, tfidf_vec))
            except Exception:
                token_to_weight = {}

            weighted_sum = np.zeros(DIM, dtype=np.float32)
            weight_total = 0.0
            hs = hidden_states.astype(np.float32)  # upcast from fp16 for accumulation

            for i, token in enumerate(tokens):
                if token in ["<s>", "</s>", "<pad>"]:
                    continue
                weight = token_to_weight.get(token, 0.1)
                weighted_sum += hs[i] * weight
                weight_total += weight

            if weight_total > 0:
                chunk_embeddings.append(weighted_sum / weight_total)

        if chunk_embeddings:
            doc_embeddings[idx] = np.mean(chunk_embeddings, axis=0)

    if L2_NORMALIZE:
        doc_embeddings = l2_normalize(doc_embeddings)

    return doc_embeddings


def save_embedding_csv(out_prefix: Path, doc_ids: np.ndarray, y: np.ndarray, X: np.ndarray):
    """Save embeddings and labels to CSV files."""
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
    Main pipeline: load data, generate XLM-RoBERTa embeddings, save train/test splits.

    Pipeline:
        1. Load model and tokenizer
        2. Load input data (manifestos, quasi-sentences, CHES)
        3. For each dataset (match_close, match_avg):
           4. For each chunking mode (fixed, quasi):
              5. For each language:
                 6. For each pooling method (mean, cls, tfidf):
                    7. Generate document embeddings
                    8. For each CHES target:
                       9. Split into train/test
                       10. Save to CSV
    """
    # Load model
    model, tokenizer = load_model_and_tokenizer()

    # Load input data
    print("[XLM-RoBERTa] Loading data...")
    match_close = pd.read_csv(MATCH_CLOSE_CSV)
    match_avg = pd.read_csv(MATCH_AVG_CSV)
    ches_df = pd.read_csv(CHES_CSV)

    # Load quasi-sentences if available (as a manifesto_id -> texts dict)
    quasi_map = None
    if QUASI_SENTENCES_CSV.exists():
        print("[XLM-RoBERTa] Loading quasi-sentences...")
        _quasi_frame = pd.read_csv(QUASI_SENTENCES_CSV, usecols=["manifesto_id", "text"])
        quasi_map = (
            _quasi_frame.dropna(subset=["text"])
            .groupby("manifesto_id")["text"]
            .apply(list)
            .to_dict()
        )
        del _quasi_frame
    else:
        print("[XLM-RoBERTa] No quasi-sentences file found, using fixed chunking only")

    # Identify CHES target columns
    ches_cols = list(ches_df.columns)
    start = ches_cols.index("eu_position")
    end = ches_cols.index("eu_russia")
    target_ches = ches_cols[start:end + 1]
    target_ches = [
        c for c in target_ches
        if c not in {"mip_one", "mip_two", "mip_three", "chesversion", "seatperc"}
    ]

    datasets = {
        "match_close": match_close,
    }

    summary_rows = []

    # Main processing loop
    for dataset_name, dataset1 in datasets.items():
        print(f"\n[XLM-RoBERTa] Processing dataset: {dataset_name}")

        if SAMPLE_SIZE is not None:
            dataset1 = dataset1.sample(n=SAMPLE_SIZE, random_state=0)

        # Remove documents without text
        dataset1 = dataset1[dataset1["text"].notna()].copy()

        if "language_norm" not in dataset1.columns:
            dataset1["language_norm"] = dataset1["language"].astype(str).str.lower()

        languages = dataset1["language_norm"].dropna().unique().tolist()

        for chunking_mode in CHUNKING_MODES:
            print(f"\n[XLM-RoBERTa] Chunking mode: {chunking_mode}")

            # Skip quasi mode if no quasi-sentences available
            if chunking_mode == "quasi" and quasi_map is None:
                print("[XLM-RoBERTa] Skipping quasi mode: no quasi-sentences file")
                continue

            for lang in languages:
                print(f"[XLM-RoBERTa] Language: {lang}")

                # Resume marker: a fully-saved (dataset, chunking, lang) pass
                # writes .complete below; on restart it is skipped so a killed
                # GPU job (the full grid needs ~20h+) continues where it died
                # instead of starting over.
                marker = OUTPUT_DIR / dataset_name / chunking_mode / lang / ".complete"
                if marker.exists():
                    print(f"  [XLM-RoBERTa] {lang}: already complete — skipped (resume)")
                    continue

                data_subset = dataset1[dataset1["language_norm"] == lang].copy()
                if data_subset.empty:
                    continue

                # Skip languages with ZERO labeled docs before the GPU pass:
                # the save policy (skip when n_train == 0) would discard the
                # embeddings anyway (e.g. bosnian-cyrillic, montenegrin).
                present_targets = [c for c in target_ches if c in data_subset.columns]
                if not data_subset[present_targets].notna().any().any():
                    if not INCLUDE_UNLABELED_LANGS:
                        print(f"  [XLM-RoBERTa] {lang}: no labeled documents — skipped before embedding")
                        continue
                    print(f"  [XLM-RoBERTa] {lang}: zero-label language — embedding for TEST-ONLY features (addendum)")

                doc_ids = data_subset["manifesto_id"].tolist()
                texts = data_subset["text"].tolist()

                order = pd.Index(doc_ids)

                # ---- GPU pass 1: mean/cls embeddings (single forward pass) ----
                print(f"  [XLM-RoBERTa] Computing mean/cls embeddings ({len(texts)} docs)...")
                mean_embeddings = np.zeros((len(texts), DIM), dtype=np.float32)
                cls_embeddings = np.zeros((len(texts), DIM), dtype=np.float32)

                # In quasi mode, docs missing from the quasi-sentence file fall
                # back to fixed chunking; count them so a low-coverage quasi run
                # is visible in the summary instead of silently mimicking fixed.
                quasi_fallback_count = 0
                for idx, (text, manifesto_id) in enumerate(zip(texts, doc_ids)):
                    if not text or pd.isna(text):
                        continue

                    # Determine chunks
                    if chunking_mode == "quasi":
                        quasi_sentences = get_quasi_sentences_for_doc(manifesto_id, quasi_map)
                        if quasi_sentences:
                            chunks = quasi_sentences
                        else:
                            quasi_fallback_count += 1
                            chunks = chunk_text_fixed(text, tokenizer)
                    else:
                        chunks = chunk_text_fixed(text, tokenizer)

                    # Get both mean and cls from single forward pass
                    chunk_mean, chunk_cls = get_chunk_embeddings_both(chunks, model, tokenizer)

                    mean_embeddings[idx] = np.mean(chunk_mean, axis=0)
                    cls_embeddings[idx] = np.mean(chunk_cls, axis=0)

                    if DEBUG and (idx + 1) % 50 == 0:
                        print(f"    [{idx + 1}/{len(texts)}] docs embedded")

                if chunking_mode == "quasi" and quasi_fallback_count > 0:
                    print(
                        f"  [XLM-RoBERTa] WARNING: {quasi_fallback_count}/{len(texts)} docs "
                        f"fell back to fixed chunking (missing from quasi-sentences file)"
                    )

                if L2_NORMALIZE:
                    mean_embeddings = l2_normalize(mean_embeddings)
                    cls_embeddings = l2_normalize(cls_embeddings)

                tfidf_cache = None
                if "tfidf" in POOLING_METHODS:
                    # ---- GPU pass 2: cache token embeddings for TF-IDF (one forward pass) ----
                    print(f"  [XLM-RoBERTa] Caching token embeddings for TF-IDF...")
                    tfidf_cache = get_token_embeddings_cached(
                        texts, doc_ids, model, tokenizer, chunking_mode, quasi_map
                    )

                # ---- Save results for each pooling x target ----
                pooling_map = {
                    "mean": mean_embeddings,
                    "cls": cls_embeddings,
                }

                for pooling in POOLING_METHODS:
                    print(f"  [XLM-RoBERTa] Saving pooling={pooling}...")

                    out_dir = OUTPUT_DIR / dataset_name / chunking_mode / lang / pooling
                    out_dir.mkdir(parents=True, exist_ok=True)

                    for target in target_ches:
                        final_data = data_subset[["manifesto_id", target]].rename(
                            columns={"manifesto_id": "target_doc_id", target: "ches_target"}
                        )
                        final_data = final_data.set_index("target_doc_id").reindex(order)

                        y = pd.to_numeric(final_data["ches_target"], errors="coerce").to_numpy()
                        train_mask = ~np.isnan(y)
                        test_mask = np.isnan(y)

                        if pooling == "tfidf":
                            doc_embeddings = build_tfidf_from_cache(
                                tfidf_cache, texts, tokenizer, train_mask,
                                debug_label=f" lang={lang} target={target}"
                            )
                        else:
                            doc_embeddings = pooling_map[pooling]

                        X_train = doc_embeddings[train_mask]
                        y_train = y[train_mask]
                        X_test = doc_embeddings[test_mask]
                        y_test = y[test_mask]

                        summary_rows.append({
                            "feature_type": "xlm_roberta_xnli",
                            "dataset": dataset_name,
                            "chunking_mode": chunking_mode,
                            "language": lang,
                            "pooling": pooling,
                            "target_ches": target,
                            "train_number": X_train.shape[0],
                            "test_number": X_test.shape[0],
                            "n_docs": len(texts),
                            "n_quasi_fallback_docs": quasi_fallback_count if chunking_mode == "quasi" else 0,
                            "embedding_dim": DIM,
                        })

                        if X_train.shape[0] == 0 and not INCLUDE_UNLABELED_LANGS:
                            continue

                        if X_train.shape[0] > 0:
                            save_embedding_csv(
                                out_dir / f"train_data_{target}_{lang}_{pooling}",
                                doc_ids=order[train_mask].to_numpy(),
                                y=y_train,
                                X=X_train,
                            )

                        if X_test.shape[0] > 0:
                            save_embedding_csv(
                                out_dir / f"test_data_{target}_{lang}_{pooling}",
                                doc_ids=order[test_mask].to_numpy(),
                                y=y_test,
                                X=X_test,
                            )

                # All poolings for this (dataset, chunking, lang) saved —
                # mark complete for resume.
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.touch()

                # Free TF-IDF cache
                if tfidf_cache is not None:
                    del tfidf_cache
                gc.collect()

                # Clear GPU memory periodically
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    # Save summary (merged across resume runs: skipped languages contributed
    # no rows this run, so never overwrite their existing rows)
    summary_path = OUTPUT_DIR / "train_test_summary.csv"
    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty and summary_path.exists():
        keys = ["feature_type", "dataset", "chunking_mode", "language", "pooling", "target_ches"]
        old = pd.read_csv(summary_path)
        summary_df = (
            pd.concat([old, summary_df], ignore_index=True)
            .drop_duplicates(subset=keys, keep="last")
        )
    if not summary_df.empty:
        summary_df.to_csv(summary_path, index=False)

    print(f"\n[XLM-RoBERTa] Done! Output saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
