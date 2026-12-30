"""
Sentence-level CMP topic shares from ManifestoBERTa's own classifier head
(added 2026-12-30; review "what else to try", option 1).

Instead of averaging hidden states over 256-token chunks (train_manifestoberta.py),
use the model the way it was trained: classify every sentence into the 56 CMP
policy categories, then aggregate to the document as category shares. This
gives an automated CMP coding for any manifesto, coded by hand or not.

Sentences: ICU sentence segmentation of the full text for EVERY document
(mode "icu"), so coded and uncoded manifestos are treated identically. Mode
"quasi" uses the CMP quasi-sentences where they exist (ICU fallback) and is a
check of how much segmentation matters.

Output, per mode (one row per manifesto, all 3,290 manifestos with text):
  Data/Processed/rm/embedding/manifestoberta_topics/<mode>/topic_shares_<lang>.csv
    manifesto_id, language_norm, n_sentences,
    soft_<code>  mean class probability over sentences (56 columns)
    hard_<code>  share of sentences whose top class is <code> (56 columns)
  plus a .complete marker per language (resume), and
  Data/Processed/rm/embedding/manifestoberta_topics/<mode>/topic_shares.csv
    (all languages concatenated, written at the end)

The files are small (~3k rows), so the regression step (stage3_topic_shares.py)
can run locally after copying them back.

Run on a GPU node:  python Code/train_manifestoberta_topics.py [--modes icu quasi]
"""
from __future__ import annotations

import sys
sys.stdout.reconfigure(line_buffering=True)

import argparse
import time

import numpy as np
import pandas as pd
import torch
from icu import BreakIterator, Locale
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from paths import PROCESSED, RM

MODEL_NAME = "manifesto-project/manifestoberta-xlm-roberta-56policy-topics-sentence-2024-1-1"
TOKENIZER_NAME = "xlm-roberta-large"
MAX_LEN = 200          # tokens per sentence; longer sentences are truncated
BATCH_SIZE = 128       # sentences per forward pass (length-sorted batches)
MIN_CHARS = 3          # drop fragments shorter than this
OUT_ROOT = RM / "embedding" / "manifestoberta_topics"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ISO code -> ICU locale where they differ; other codes are passed as-is
# (ICU falls back to root rules for names it does not know)
ICU_LOCALE = {"sv": "sv", "da": "da", "fi": "fi", "no": "nb", "is": "is",
              "de": "de", "nl": "nl", "fr": "fr", "it": "it", "es": "es",
              "pt": "pt", "en": "en", "el": "el", "pl": "pl", "cs": "cs",
              "sk": "sk", "sl": "sl", "hr": "hr", "sr": "sr", "bg": "bg",
              "ro": "ro", "hu": "hu", "et": "et", "lv": "lv", "lt": "lt",
              "mt": "mt", "ca": "ca", "eu": "eu", "gl": "gl", "tr": "tr",
              "he": "he", "uk": "uk", "ru": "ru", "lb": "lb", "ga": "ga"}


def icu_sentences(text: str, lang: str) -> list[str]:
    bi = BreakIterator.createSentenceInstance(Locale(ICU_LOCALE.get(lang, lang)))
    bi.setText(text)
    out, start = [], bi.first()
    for end in bi:
        s = text[start:end].strip()
        if len(s) >= MIN_CHARS:
            out.append(s)
        start = end
    return out


@torch.no_grad()
def classify(sentences: list[str], tok, model) -> np.ndarray:
    """Class probabilities (n_sentences x n_classes), original order."""
    order = np.argsort([len(s) for s in sentences])
    probs = np.zeros((len(sentences), model.config.num_labels), dtype=np.float32)
    for i in range(0, len(order), BATCH_SIZE):
        idx = order[i:i + BATCH_SIZE]
        enc = tok([sentences[j] for j in idx], padding=True, truncation=True,
                  max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16,
                            enabled=DEVICE.type == "cuda"):
            logits = model(**enc).logits
        probs[idx] = torch.softmax(logits.float(), dim=-1).cpu().numpy()
    return probs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modes", nargs="+", default=["icu", "quasi"],
                    choices=["icu", "quasi"])
    ap.add_argument("--sample", type=int, default=None,
                    help="only the first N documents per language (smoke test)")
    args = ap.parse_args()

    docs = pd.read_csv(PROCESSED / "match_close.csv",
                       usecols=["manifesto_id", "language_norm", "text"],
                       low_memory=False)
    docs = (docs.dropna(subset=["text"]).drop_duplicates("manifesto_id")
            .sort_values("manifesto_id").reset_index(drop=True))
    docs["language_norm"] = docs["language_norm"].fillna("unknown").astype(str)
    print(f"[topics] {len(docs)} manifestos with text, device={DEVICE}")

    quasi = None
    if "quasi" in args.modes:
        q = pd.read_csv(PROCESSED / "quasi_sentences.csv",
                        usecols=["manifesto_id", "text", "pos"])
        q = q.dropna(subset=["text"]).sort_values(["manifesto_id", "pos"])
        quasi = q.groupby("manifesto_id")["text"].apply(list).to_dict()
        del q

    tok = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(DEVICE).eval()
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    codes = [str(l).split()[0].replace(":", "") for l in labels]
    if len(set(codes)) != len(codes):  # fall back to the raw label strings
        codes = [str(l) for l in labels]
    print(f"[topics] {len(codes)} classes, e.g. {labels[:3]}")

    for mode in args.modes:
        out_dir = OUT_ROOT / mode
        out_dir.mkdir(parents=True, exist_ok=True)
        for lang, sub in docs.groupby("language_norm", sort=True):
            marker = out_dir / f"topic_shares_{lang}.complete"
            if marker.exists():
                print(f"[{mode}] {lang}: complete, skipped")
                continue
            if args.sample:
                sub = sub.head(args.sample)
            t0, rows, n_fallback = time.time(), [], 0
            for mid, text in zip(sub.manifesto_id, sub.text):
                sents = None
                if mode == "quasi":
                    sents = quasi.get(mid)
                    if not sents:
                        n_fallback += 1
                if not sents:
                    sents = icu_sentences(str(text), str(lang))
                if not sents:
                    continue
                p = classify(sents, tok, model)
                hard = np.bincount(p.argmax(axis=1), minlength=len(codes)) / len(p)
                row = {"manifesto_id": mid, "language_norm": lang,
                       "n_sentences": len(sents)}
                row.update({f"soft_{c}": v for c, v in zip(codes, p.mean(axis=0))})
                row.update({f"hard_{c}": v for c, v in zip(codes, hard)})
                rows.append(row)
            pd.DataFrame(rows).to_csv(out_dir / f"topic_shares_{lang}.csv", index=False)
            if not args.sample:
                marker.touch()
            print(f"[{mode}] {lang}: {len(rows)} docs, "
                  f"{sum(r['n_sentences'] for r in rows):,} sentences, "
                  f"quasi fallback {n_fallback}, {time.time() - t0:.0f}s")
        parts = sorted(out_dir.glob("topic_shares_*.csv"))
        parts = [p for p in parts if p.name != "topic_shares.csv"]
        pd.concat([pd.read_csv(p) for p in parts], ignore_index=True) \
          .sort_values("manifesto_id").to_csv(out_dir / "topic_shares.csv", index=False)
        print(f"[{mode}] wrote {out_dir / 'topic_shares.csv'}")


if __name__ == "__main__":
    main()
