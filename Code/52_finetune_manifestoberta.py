"""
End-to-end fine-tuning of ManifestoBERTa on CHES positions, evaluated with
party-grouped cross-validation (added 2026-12-30; the planned Appendix A,
review "what else to try", option 2).

Model
  ManifestoBERTa encoder (XLM-R-large) -> each document split into 254-token
  chunks -> mean-pooled chunk vectors -> averaged over chunks -> dropout ->
  linear head with one output per CHES target (multi-task).
  Loss: MSE on targets standardized with the TRAINING fold's mean/sd, masked
  where a document has no label for a target (73 targets share one model).
  Training samples K chunks per document per step (memory); prediction uses
  all chunks.

Protocol
  Party-grouped folds from 34_grouped_cv.grouped_folds (seed 42) over the
  parties of all labeled documents with text. For targets labeled on every
  document (lrgen and others with n = 924) the folds are identical to those
  in grouped_cv / baselines; for the others the fold assignment differs, so
  compare with the frozen pipeline on OOF predictions (party-cluster
  bootstrap), not fold by fold.
  Early stopping: 10% of the TRAINING parties are held out as an inner
  validation set; the epoch with the lowest inner masked MSE is used to
  predict the test fold. Test parties are never seen.

Outputs (Data/Processed/rm/stage3/finetune/)
  oof_r{repeat}_f{fold}.csv   per fold (resume: finished folds are skipped)
  log_r{repeat}_f{fold}.json  per-epoch train / inner-val loss, best epoch
  grouped_oof_finetune.csv    all folds merged (long: doc x target)

Usage (GPU node, project root):
  python Code/52_finetune_manifestoberta.py                    # 1 repeat x 5 folds
  python Code/52_finetune_manifestoberta.py --max-docs 60 --epochs 1 \
      --out-dir Data/Processed/rm/stage3/finetune_smoke     # smoke test
"""
from __future__ import annotations

import importlib
import sys
sys.stdout.reconfigure(line_buffering=True)

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

gcv = importlib.import_module("34_grouped_cv")  # numbered module: no plain import
from paths import PROCESSED, RM

MODEL_NAME = "manifesto-project/manifestoberta-xlm-roberta-56policy-topics-sentence-2024-1-1"
TOKENIZER_NAME = "xlm-roberta-large"
CHUNK_TOKENS = 254            # + <s> and </s> = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_data(max_docs: int | None, targets_arg: str):
    codebook = pd.read_csv(RM / "stage3" / "target_codebook.csv")
    targets = sorted(codebook.target_ches.unique())
    if targets_arg == "flagship":
        targets = [t for t in gcv.FLAGSHIP if t in targets]
    df = pd.read_csv(PROCESSED / "match_close.csv",
                     usecols=["manifesto_id", "text"] + targets, low_memory=False)
    df = df.dropna(subset=["text"]).drop_duplicates("manifesto_id")
    df = df[df[targets].notna().any(axis=1)]
    df = df.sort_values("manifesto_id").reset_index(drop=True)
    if max_docs:
        df = df.head(max_docs)
    party_map = gcv.load_party_map("match_close")
    groups = np.array([party_map[m] for m in df.manifesto_id])
    return df, targets, groups


def chunk_ids(text: str, tok) -> list[list[int]]:
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if not ids:
        ids = [tok.unk_token_id]
    return [[tok.cls_token_id] + ids[i:i + CHUNK_TOKENS] + [tok.sep_token_id]
            for i in range(0, len(ids), CHUNK_TOKENS)]


def pad_batch(chunks: list[list[int]], pad_id: int):
    L = max(len(c) for c in chunks)
    ids = torch.full((len(chunks), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(chunks), L), dtype=torch.long)
    for i, c in enumerate(chunks):
        ids[i, :len(c)] = torch.tensor(c)
        mask[i, :len(c)] = 1
    return ids.to(DEVICE), mask.to(DEVICE)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class DocRegressor(nn.Module):
    def __init__(self, n_targets: int, freeze_layers: int, dropout: float):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(MODEL_NAME, add_pooling_layer=False)
        # non-reentrant checkpointing: gradients still reach unfrozen layers
        # when the (frozen) embedding output does not require grad
        try:
            self.encoder.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:  # older transformers
            self.encoder.gradient_checkpointing_enable()
            self.encoder.enable_input_require_grads()
        if freeze_layers > 0:
            for p in self.encoder.embeddings.parameters():
                p.requires_grad = False
            for layer in self.encoder.encoder.layer[:freeze_layers]:
                for p in layer.parameters():
                    p.requires_grad = False
        hid = self.encoder.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hid, n_targets)

    def doc_vector(self, ids, mask):
        with torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16,
                            enabled=DEVICE.type == "cuda"):
            h = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        h = h.float()
        m = mask.unsqueeze(-1).float()
        chunk_vec = (h * m).sum(1) / m.sum(1).clamp(min=1.0)   # mean pooling per chunk
        return chunk_vec.mean(0)                                # average over chunks

    def forward(self, ids, mask):
        return self.head(self.drop(self.doc_vector(ids, mask)))


@torch.no_grad()
def predict_docs(model, docs_chunks, pad_id, eval_batch):
    model.eval()
    out = []
    for chunks in docs_chunks:
        vecs, weights = [], []
        for i in range(0, len(chunks), eval_batch):
            ids, mask = pad_batch(chunks[i:i + eval_batch], pad_id)
            vecs.append(model.doc_vector(ids, mask))
            weights.append(ids.shape[0])
        w = torch.tensor(weights, dtype=torch.float32, device=DEVICE)
        v = (torch.stack(vecs) * w[:, None]).sum(0) / w.sum()   # mean over ALL chunks
        out.append(model.head(v).float().cpu().numpy())
    return np.vstack(out)


def masked_mse(pred, y):
    m = ~torch.isnan(y)
    if m.sum() == 0:
        return pred.sum() * 0.0
    return ((pred[m] - y[m]) ** 2).mean()


# ---------------------------------------------------------------------------
# One fold
# ---------------------------------------------------------------------------

def run_fold(args, rep, k, tr, te, df, targets, groups, docs_chunks, tok, out_dir):
    tag = f"r{rep}_f{k}"
    seed = args.seed + 100 * rep + k
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)

    # inner validation split by party, inside the training fold
    rng = np.random.default_rng(seed)
    tr_parties = np.unique(groups[tr])
    n_val = max(1, int(round(args.val_frac * len(tr_parties))))
    val_parties = set(rng.choice(tr_parties, size=n_val, replace=False))
    is_val = np.array([groups[i] in val_parties for i in tr])
    fit_idx, val_idx = tr[~is_val], tr[is_val]

    Y = df[targets].to_numpy(float)
    mu = np.nanmean(Y[fit_idx], axis=0)
    sd = np.nanstd(Y[fit_idx], axis=0)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    mu[~np.isfinite(mu)] = 0.0
    Z = (Y - mu) / sd

    model = DocRegressor(len(targets), args.freeze_layers, args.dropout).to(DEVICE)
    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": enc_params, "lr": args.lr_encoder},
        {"params": model.head.parameters(), "lr": args.lr_head},
    ], weight_decay=0.01)
    steps = math.ceil(len(fit_idx) / args.accum) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    log, best = [], (np.inf, -1, None)
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = np.random.permutation(fit_idx)
        t0, run_loss = time.time(), 0.0
        opt.zero_grad()
        for step, i in enumerate(order, 1):
            chunks = docs_chunks[i]
            if len(chunks) > args.train_chunks:
                pick = sorted(random.sample(range(len(chunks)), args.train_chunks))
                chunks = [chunks[j] for j in pick]
            ids, mask = pad_batch(chunks, tok.pad_token_id)
            y = torch.tensor(Z[i], dtype=torch.float32, device=DEVICE)
            loss = masked_mse(model(ids, mask), y) / args.accum
            loss.backward()
            run_loss += float(loss) * args.accum
            if step % args.accum == 0 or step == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
        pv = predict_docs(model, [docs_chunks[i] for i in val_idx],
                          tok.pad_token_id, args.eval_batch)
        val = float(masked_mse(torch.tensor(pv), torch.tensor(Z[val_idx], dtype=torch.float32)))
        log.append({"epoch": epoch, "train_loss": run_loss / len(order),
                    "val_mse_std": val, "seconds": round(time.time() - t0)})
        print(f"[{tag}] epoch {epoch}: train {run_loss / len(order):.4f}  "
              f"inner-val {val:.4f}  ({time.time() - t0:.0f}s)")
        if val < best[0]:
            best = (val, epoch, {n: p.detach().to("cpu", copy=True)
                                 for n, p in model.state_dict().items()})

    model.load_state_dict(best[2])
    P = predict_docs(model, [docs_chunks[i] for i in te], tok.pad_token_id,
                     args.eval_batch) * sd + mu
    rows = []
    for j, t in enumerate(targets):
        for r, i in enumerate(te):
            if not np.isnan(Y[i, j]):
                rows.append({"manifesto_id": df.manifesto_id[i], "party_group": groups[i],
                             "target_ches": t, "y": Y[i, j], "pred": float(P[r, j]),
                             "repeat": rep, "fold": k, "best_epoch": best[1]})
    pd.DataFrame(rows).to_csv(out_dir / f"oof_{tag}.csv", index=False)
    (out_dir / f"log_{tag}.json").write_text(json.dumps(
        {"best_epoch": best[1], "n_fit": len(fit_idx), "n_val": len(val_idx),
         "n_test": len(te), "args": vars(args) | {"out_dir": str(args.out_dir)},
         "epochs": log}, indent=1))
    del model, opt, best
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", default="all", choices=["all", "flagship"])
    ap.add_argument("--repeats", type=int, default=1, help="of the 5 grouped repeats")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--train-chunks", type=int, default=16, help="chunks sampled per doc per step")
    ap.add_argument("--accum", type=int, default=8, help="documents per optimizer step")
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--freeze-layers", type=int, default=12, help="of 24; 0 = full fine-tune")
    ap.add_argument("--lr-encoder", type=float, default=1e-5)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-docs", type=int, default=None, help="smoke test")
    ap.add_argument("--out-dir", type=Path, default=RM / "stage3" / "finetune")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df, targets, groups = load_data(args.max_docs, args.targets)
    print(f"[finetune] {len(df)} docs, {len(np.unique(groups))} parties, "
          f"{len(targets)} targets, device={DEVICE}")
    tok = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    t0 = time.time()
    docs_chunks = [chunk_ids(str(t), tok) for t in df.text]
    n_chunks = np.array([len(c) for c in docs_chunks])
    print(f"[finetune] chunked in {time.time() - t0:.0f}s: median {np.median(n_chunks):.0f} "
          f"chunks/doc, max {n_chunks.max()}")

    folds = gcv.grouped_folds(groups)  # 5 repeats x 5 folds, seed 42
    for rep in range(args.repeats):
        for k in range(gcv.CV_SPLITS):
            if (args.out_dir / f"oof_r{rep}_f{k}.csv").exists():
                print(f"[r{rep}_f{k}] done, skipped")
                continue
            tr, te = folds[rep * gcv.CV_SPLITS + k]
            run_fold(args, rep, k, tr, te, df, targets, groups, docs_chunks, tok, args.out_dir)

    parts = sorted(args.out_dir.glob("oof_r*_f*.csv"))
    oof = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    oof.to_csv(args.out_dir / "grouped_oof_finetune.csv", index=False)
    for t in gcv.FLAGSHIP:
        s = oof[oof.target_ches == t]
        if len(s):
            rmse = float(np.sqrt(((s.pred - s.y) ** 2).mean()))
            r2 = 1 - ((s.pred - s.y) ** 2).sum() / ((s.y - s.y.mean()) ** 2).sum()
            print(f"[finetune] {t}: n={len(s)} RMSE {rmse:.3f}  R2 {r2:.3f}")


if __name__ == "__main__":
    main()
