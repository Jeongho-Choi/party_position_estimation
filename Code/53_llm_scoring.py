"""
LLM reference arm for Paper 1 (designed 2026-12-06; execution decision 12/13).

Scores the 924 labeled manifestos on 7 CHES targets (5 flagship positions +
eu_dissent + lrecon_blur) with generative LLMs, for comparison against the
pipeline's out-of-fold predictions on the SAME documents and metrics
(Pearson r AND RMSE — zero-shot scores are not scale-calibrated, so r matters).

Design rules (advisor review 2026-12-06):
- B2 few-shot anchors NEVER include the target party, in any year (the same
  exclusion rule as party-grouped CV). Anchors are other parties' CHES scores
  from the same country within +/-4 years.
- The contamination probe is COMPARATIVE: the masked / obscure-subsample runs
  are scored for the LLM here, and the same masked texts are re-embedded with
  ManifestoBERTa on Argon so the pipeline's drop is measured on the identical
  sample. An LLM-only drop is not interpretable (obscure parties are harder
  for everyone).
- Prompts live in Code/llm_prompts/*.txt — plain text, meant to be read line
  by line by the author. This script only fills {placeholders}.

Modes:
  dry           build everything, write sample prompts + exact token counts +
                cost table; no API call (default)
  export-jsonl  write prompts as JSONL (input for the Argon Llama runner and
                for the OpenAI batch upload)
  submit        submit an Anthropic Message Batch (50% discount); saves batch
                id to Data/Processed/rm/llm/batches.json
  fetch         retrieve a finished Anthropic batch, parse JSON scores ->
                Data/Processed/rm/llm/scores_{model_tag}_{variant}{_masked}.csv

Determinism note: the current Claude API no longer accepts sampling
parameters (temperature et al. return 400); reproducibility is addressed by
pinning the exact model id, releasing all prompts and raw outputs, and the
open-weight Llama arm on Argon.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from paths import RAW, PROCESSED, RM  # Data/Raw, Data/Processed, Data/Processed/rm

logger = logging.getLogger("53_llm_scoring")

PROJECT_DIR = Path(__file__).resolve().parent.parent
PROMPT_DIR = PROJECT_DIR / "Code" / "llm_prompts"
OUT_DIR = RM / "llm"

TARGETS = json.loads((PROMPT_DIR / "targets.json").read_text())
TARGET_KEYS = list(TARGETS)  # 7: flagship 5 + eu_dissent + lrecon_blur

ANCHOR_YEAR_WINDOW = 4
MAX_ANCHOR_PARTIES = 8
CHARS_PER_TOKEN = 3.5  # multilingual BPE estimate; dry mode reports chars too

# Batches-API (50% off) prices per 1M tokens, cached 2026-12-06 from the
# claude-api skill; re-verify at the 12/13 execution decision.
PRICES = {
    "claude-opus-5-5": {"in": 2.00, "out": 10.00},
    "claude-sonnet-5-5": {"in": 1.00, "out": 5.00},
    "openai-batch (verify)": {"in": np.nan, "out": np.nan},
}
EST_OUTPUT_TOKENS = 200  # one small JSON object per doc


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_docs(dataset: str = "match_close") -> pd.DataFrame:
    cols = ["manifesto_id", "countryname", "electionyear", "party",
            "id_ches", "language_norm", "text"] + TARGET_KEYS
    df = pd.read_csv(PROCESSED / f"{dataset}.csv",
                     usecols=lambda c: c in cols, low_memory=False)
    labeled = df[df.lrgen.notna() & df.text.notna()].copy()
    logger.info("labeled docs with text: %d", len(labeled))
    return labeled


def load_party_names() -> Dict[str, List[str]]:
    """country -> party name/abbrev variants (for masking), from the CMP
    dataset so every party that could be named in a manifesto is covered."""
    mp = pd.read_csv(RAW / "MPDataset_MPDS2025a.csv",
                     usecols=["countryname", "partyname", "partyabbrev"],
                     low_memory=False)
    out: Dict[str, List[str]] = {}
    for c, grp in mp.groupby("countryname"):
        names = set()
        for v in grp.partyname.dropna().unique():
            if len(str(v)) >= 4:
                names.add(str(v))
        for v in grp.partyabbrev.dropna().unique():
            if len(str(v)) >= 3:  # 2-letter abbrevs false-positive too much
                names.add(str(v))
        out[c] = sorted(names, key=len, reverse=True)  # longest first
    return out


def mask_text(text: str, names: List[str]) -> str:
    """Replace party names/abbreviations with [PARTY]. Longest-first so
    'Christian Democratic Union' goes before 'Union'. Word-boundary match;
    case-insensitive for full names (>=6 chars), case-sensitive for short
    abbreviations to avoid masking ordinary words."""
    masked = text
    for name in names:
        flags = re.IGNORECASE if len(name) >= 6 else 0
        pattern = r"(?<!\w)" + re.escape(name) + r"(?!\w)"
        masked = re.sub(pattern, "[PARTY]", masked, flags=flags)
    return masked


# ---------------------------------------------------------------------------
# Prompt assembly
# ---------------------------------------------------------------------------

def targets_block() -> str:
    lines = []
    for key, spec in TARGETS.items():
        lines.append(f"- {key} (scale {spec['scale']}): {spec['description']}")
    return "\n".join(lines)


def anchors_for(doc, docs: pd.DataFrame, masked: bool) -> str:
    """Other parties' CHES scores, same country, within the year window,
    excluding the target party entirely (every year) — grouped-CV rule."""
    pool = docs[(docs.countryname == doc.countryname)
                & (docs.id_ches != doc.id_ches)
                & ((docs.electionyear - doc.electionyear).abs()
                   <= ANCHOR_YEAR_WINDOW)].copy()
    pool["ydist"] = (pool.electionyear - doc.electionyear).abs()
    pool = (pool.sort_values("ydist")
            .drop_duplicates("id_ches")
            .head(MAX_ANCHOR_PARTIES))
    if pool.empty:
        return "(no calibration scores available for this country)"
    lines = []
    for i, (_, a) in enumerate(pool.iterrows()):
        label = (f"Party {chr(65 + i)}" if masked or pd.isna(a.party)
                 else f"Party \"{a.party}\"")
        scores = ", ".join(f"{k}: {a[k]:.1f}" for k in TARGET_KEYS
                           if pd.notna(a[k]))
        lines.append(f"- {label} ({int(a.electionyear)}): {scores}")
    return "\n".join(lines)


def build_prompt(doc, docs: pd.DataFrame, variant: str, masked: bool,
                 party_names: Dict[str, List[str]],
                 max_chars: Optional[int]) -> Dict[str, str]:
    text = doc.text
    if masked:
        text = mask_text(text, party_names.get(doc.countryname, []))
    truncated = False
    if max_chars and len(text) > max_chars:
        text = text[:max_chars]
        truncated = True
    template = (PROMPT_DIR / f"user_{'few_shot' if variant == 'few' else 'zero_shot'}.txt").read_text()
    fields = dict(
        country=str(doc.countryname),
        year=str(int(doc.electionyear)),
        manifesto=text,
        targets_block=targets_block(),
        target_keys=json.dumps(TARGET_KEYS),
    )
    if variant == "few":
        fields["anchors_block"] = anchors_for(doc, docs, masked)
    return {
        "custom_id": str(doc.manifesto_id),
        "system": (PROMPT_DIR / "system.txt").read_text().strip(),
        "user": template.format(**fields),
        "truncated": truncated,
    }


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------

def iter_prompts(args) -> List[Dict[str, str]]:
    docs = load_docs(args.dataset)
    if args.subsample:
        keep = set(pd.read_csv(args.subsample).manifesto_id.astype(str))
        docs = docs[docs.manifesto_id.astype(str).isin(keep)]
        logger.info("subsample: %d docs", len(docs))
    party_names = load_party_names() if args.mask else {}
    prompts = []
    for _, doc in docs.iterrows():
        prompts.append(build_prompt(doc, docs, args.variant, args.mask,
                                    party_names, args.max_chars))
    n_trunc = sum(p["truncated"] for p in prompts)
    if n_trunc:
        logger.warning("%d prompts truncated at %d chars", n_trunc,
                       args.max_chars)
    return prompts


def run_dry(args) -> None:
    prompts = iter_prompts(args)
    dry_dir = OUT_DIR / "dry"
    dry_dir.mkdir(parents=True, exist_ok=True)
    for p in prompts[:args.n_samples]:
        tag = f"{args.variant}{'_masked' if args.mask else ''}"
        (dry_dir / f"sample_{p['custom_id']}_{tag}.txt").write_text(
            "=== SYSTEM ===\n" + p["system"] + "\n\n=== USER ===\n" + p["user"])
    total_chars = sum(len(p["system"]) + len(p["user"]) for p in prompts)
    in_tok = total_chars / CHARS_PER_TOKEN
    out_tok = len(prompts) * EST_OUTPUT_TOKENS
    print(f"\nvariant={args.variant} masked={args.mask} docs={len(prompts)}")
    print(f"input: {total_chars/1e6:.1f}M chars ≈ {in_tok/1e6:.1f}M tokens; "
          f"output ≈ {out_tok/1e6:.2f}M tokens")
    print(f"{'model':28s}{'input $':>10s}{'output $':>10s}{'total $':>10s}")
    for m, p in PRICES.items():
        ci, co = in_tok/1e6*p["in"], out_tok/1e6*p["out"]
        print(f"{m:28s}{ci:10.0f}{co:10.1f}{ci+co:10.0f}")
    print(f"\n{args.n_samples} sample prompts -> {dry_dir}")


def run_export_jsonl(args) -> None:
    prompts = iter_prompts(args)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{args.variant}{'_masked' if args.mask else ''}"
    path = OUT_DIR / f"prompts_{tag}.jsonl"
    with open(path, "w") as f:
        for p in prompts:
            f.write(json.dumps({"custom_id": p["custom_id"],
                                "system": p["system"],
                                "user": p["user"]}, ensure_ascii=False) + "\n")
    print(f"wrote {len(prompts)} prompts -> {path}")


def run_submit(args) -> None:
    import anthropic
    client = anthropic.Anthropic()
    prompts = iter_prompts(args)
    tag = f"{args.variant}{'_masked' if args.mask else ''}"
    requests = [{
        "custom_id": p["custom_id"],
        "params": {
            "model": args.model,
            "max_tokens": 1000,
            "output_config": {"effort": "low"},
            "system": p["system"],
            "messages": [{"role": "user", "content": p["user"]}],
        },
    } for p in prompts]
    batch = client.messages.batches.create(requests=requests)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    reg_path = OUT_DIR / "batches.json"
    reg = json.loads(reg_path.read_text()) if reg_path.exists() else {}
    reg[batch.id] = {"model": args.model, "variant": args.variant,
                     "masked": args.mask, "n": len(requests),
                     "dataset": args.dataset}
    reg_path.write_text(json.dumps(reg, indent=2))
    print(f"submitted batch {batch.id} ({len(requests)} requests); "
          f"poll with --mode fetch --batch-id {batch.id}")


def parse_scores(text: str) -> Dict[str, Optional[float]]:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}
    out = {}
    for k in TARGET_KEYS:
        v = obj.get(k)
        out[k] = float(v) if isinstance(v, (int, float)) else np.nan
    return out


def run_fetch(args) -> None:
    import anthropic
    client = anthropic.Anthropic()
    reg = json.loads((OUT_DIR / "batches.json").read_text())
    meta = reg[args.batch_id]
    batch = client.messages.batches.retrieve(args.batch_id)
    if batch.processing_status != "ended":
        print(f"batch {args.batch_id}: {batch.processing_status} — not done")
        return
    rows = []
    for result in client.messages.batches.results(args.batch_id):
        row = {"manifesto_id": result.custom_id,
               "result_type": result.result.type}
        if result.result.type == "succeeded":
            msg = result.result.message
            text = "".join(b.text for b in msg.content if b.type == "text")
            row["raw_output"] = text
            row["stop_reason"] = msg.stop_reason
            row.update(parse_scores(text))
        rows.append(row)
    tag = (f"{meta['model'].replace('-', '')}_{meta['variant']}"
           f"{'_masked' if meta['masked'] else ''}")
    path = OUT_DIR / f"scores_{tag}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    ok = sum(1 for r in rows if r["result_type"] == "succeeded")
    print(f"fetched {len(rows)} results ({ok} succeeded) -> {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", default="dry",
                        choices=["dry", "export-jsonl", "submit", "fetch"])
    parser.add_argument("--variant", default="zero", choices=["zero", "few"])
    parser.add_argument("--mask", action="store_true")
    parser.add_argument("--dataset", default="match_close")
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument("--subsample", default=None,
                        help="CSV with a manifesto_id column (obscure-party "
                             "probe)")
    parser.add_argument("--max-chars", type=int, default=None,
                        help="truncate manifesto text (needed only for "
                             "models with <500k-token context)")
    parser.add_argument("--n-samples", type=int, default=5)
    parser.add_argument("--batch-id", default=None)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level,
                        format="%(asctime)s %(levelname)s %(message)s")
    {"dry": run_dry, "export-jsonl": run_export_jsonl,
     "submit": run_submit, "fetch": run_fetch}[args.mode](args)


if __name__ == "__main__":
    main()
