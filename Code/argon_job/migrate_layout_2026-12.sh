#!/bin/bash
# One-time move of the Argon copy to the standard project layout (2026-12-30).
#   source_data/  -> Data/Raw/ (original inputs) + Data/Processed/ (built files)
#   rm/           -> Data/Processed/rm/
#   code/, argon_job/ (old copies) -> deleted once the new Code/ is present
#
# Run on Argon AFTER rsyncing the new Code/ folder:
#   cd ~/party_position_estimation && bash Code/argon_job/migrate_layout_2026-12.sh
# Safe to re-run: every step checks first. Moves only (no data is deleted).
set -euo pipefail
cd "${PPE_ROOT:-$HOME/party_position_estimation}"

[ -f Code/paths.py ] || { echo "Code/paths.py not found: rsync the new Code/ folder first."; exit 1; }
[ -e Data/Processed/rm ] && [ -d rm ] && { echo "Both rm/ and Data/Processed/rm exist: resolve by hand."; exit 1; }

mkdir -p Data/Raw/external Data/Processed

if [ -d source_data ]; then
  for f in MPDataset_MPDS2025a.csv ches manifesto_apikey.txt master_party_link.rds \
           cmp_unmatched_fix_direct.csv cmp_unmatched_fix_direct.xlsx; do
    [ -e "source_data/$f" ] && mv -n "source_data/$f" Data/Raw/
  done
  if [ -d source_data/external/raw ]; then
    mv -n source_data/external/raw/* Data/Raw/external/ 2>/dev/null || true
    rmdir source_data/external/raw 2>/dev/null || true
  fi
  [ -e source_data/external/benchmark_links.csv ] && mv -n source_data/external/benchmark_links.csv Data/Processed/
  rmdir source_data/external 2>/dev/null || true
  for f in source_data/* ; do [ -e "$f" ] && mv -n "$f" Data/Processed/; done
  rmdir source_data 2>/dev/null || echo "WARNING: source_data/ not empty (name clash?) - check: ls source_data"
fi

[ -d rm ] && mv rm Data/Processed/rm

# Old code copies (case-sensitive filesystem: code/ and Code/ are different folders)
if [ -d code ] && ! [ code -ef Code ]; then rm -rf code && echo "removed old code/"; fi
[ -d argon_job ] && rm -rf argon_job && echo "removed old argon_job/"

echo "Done. Layout:"; ls; ls Data/Raw Data/Processed
