"""Shared settings and helpers for the frozen-transformer embedding scripts
(train_xlm_roberta, train_xlm_roberta_xnli, train_manifestoberta).

Moved here verbatim on 2026-12-30: every function below was identical (same
AST, docstrings aside) in all three scripts, and the settings had the same
value, so outputs are unchanged. Model-specific pieces (model loading,
BATCH_SIZE, get_chunk_embeddings_both, main) stay in each script.
"""

from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import torch

CHUNK_SIZE = 256      # Maximum tokens per chunk
STRIDE = 128          # Overlap between chunks (50%)
L2_NORMALIZE = True   # Normalize vectors to unit length

def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """L2 normalize vectors to unit length."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms != 0)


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
