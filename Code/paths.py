"""Project folder layout (one place to change if folders move).

    Data/Raw/             original inputs, never modified (CMP dataset, raw CHES
                          files, PartyFacts link, API key, hand-edited link fixes,
                          external benchmark downloads in Data/Raw/external/)
    Data/Processed/       files the pipeline builds (CHES stack, match_*.csv,
                          quasi-sentences, root data, benchmark_links.csv, ...)
    Data/Processed/rm/    generated features, predictions and Stage-3 outputs

Scripts run as `python Code/<script>.py` from the project root, so
`from paths import ...` resolves to this file. PPE_ROOT overrides the root
(same convention as the Argon jobs).
"""
import os
from pathlib import Path

ROOT = (Path(os.environ["PPE_ROOT"]).expanduser().resolve()
        if os.environ.get("PPE_ROOT") else Path(__file__).resolve().parent.parent)
RAW = ROOT / "Data" / "Raw"
PROCESSED = ROOT / "Data" / "Processed"
RM = PROCESSED / "rm"
