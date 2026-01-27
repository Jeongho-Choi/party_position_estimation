"""
Train language-specific FastText models from manifesto text.
- Uses PyICU tokenization (language-specific)
- Writes one training file per language (one doc per line)
- Trains a FastText model per language
"""

from pathlib import Path
from typing import Optional
import os

import numpy as np
import pandas as pd
import fasttext

from icu import BreakIterator, Locale

# ----------------------
# Paths / Settings
# ----------------------
ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "source_data"
MATCH_CLOSE_CSV = SOURCE / "match_close.csv"
MATCH_AVG_CSV = SOURCE / "match_avg.csv"
OUTPUT_DIR = ROOT / "rm" / "embedding" / "fasttext" / "local_models"
TEXT_DIR = OUTPUT_DIR / "training_text"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TEXT_DIR.mkdir(parents=True, exist_ok=True)

# FastText hyperparameters (edit if needed)
MODEL = "skipgram"  # "skipgram" or "cbow"
DIM = 300
WS = 5
EPOCH = 10
MINCOUNT = 5
MINN = 3
MAXN = 6
WORDNGRAMS = 1
THREAD = 4

# Sample size (set None for full data)
SAMPLE_SIZE = None


# ----------------------
# Tokenizer
# ----------------------

def tokenize(text: str, lang: str) -> list[str]:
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


def write_language_corpus(df: pd.DataFrame, lang: str, out_path: Path) -> None:
    lines = []
    for txt in df["text"].tolist():
        toks = tokenize(txt, lang)
        if toks:
            lines.append(" ".join(toks))
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    match_close = pd.read_csv(MATCH_CLOSE_CSV)
    match_avg = pd.read_csv(MATCH_AVG_CSV)

    # Combine datasets and keep text/lang columns
    combined = pd.concat([match_close, match_avg], ignore_index=True)
    combined = combined[combined["text"].notna()].copy()

    if "language_norm" not in combined.columns:
        combined["language_norm"] = combined["language"].astype(str).str.lower()

    if SAMPLE_SIZE is not None:
        combined = combined.sample(n=SAMPLE_SIZE, random_state=0)

    languages = combined["language_norm"].dropna().unique().tolist()

    for lang in languages:
        subset = combined[combined["language_norm"] == lang].copy()
        if subset.empty:
            continue

        text_path = TEXT_DIR / f"train_{lang}.txt"
        model_path = OUTPUT_DIR / f"ft_{lang}.bin"

        # Build training text file
        write_language_corpus(subset, lang, text_path)

        # Train fastText model
        fasttext.train_unsupervised(
            input=str(text_path),
            model=MODEL,
            dim=DIM,
            ws=WS,
            epoch=EPOCH,
            minCount=MINCOUNT,
            minn=MINN,
            maxn=MAXN,
            wordNgrams=WORDNGRAMS,
            thread=THREAD,
        ).save_model(str(model_path))

        print(f"[local fasttext] trained {lang}: {model_path}")


if __name__ == "__main__":
    main()
