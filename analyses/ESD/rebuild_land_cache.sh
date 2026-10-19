#!/usr/bin/env bash
# Build tasmax land-only shared cache products.
# Does not overwrite all-point CSVs and does not generate figures.
#
# Writes:
#   cache/cc_signals_land_{alps,nz,sa}.csv
#   cache/cc_references_land_{alps,nz,sa}.csv
#   cache/bias_abs_mean_land_{alps,nz,sa}.csv
#
# Precipitation always stays on the all-point cache.
#
# Prerequisites:
#   - All-point shared cache already built (bias spatial maps for land bias)
#   - Land-sea masks in analyses/ESD/land-sea-mask/masks/
#   - config.yaml already edited (exclude / models)
#
# Usage:
#   bash analyses/ESD/rebuild_land_cache.sh
#   PYTHON=python3 bash analyses/ESD/rebuild_land_cache.sh
#   bash analyses/ESD/rebuild_land_cache.sh --force
set -euo pipefail

PYTHON="${PYTHON:-python}"
ESD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CACHE="$ESD/cache"
MASKS="$ESD/land-sea-mask/masks"
LOG="$ESD/rebuild_land_cache.log"
FORCE=()
for arg in "$@"; do
  if [[ "$arg" == "--force" ]]; then
    FORCE=(--force)
  fi
done

exec > >(tee -a "$LOG") 2>&1

echo "=== ESD land tasmax cache rebuild $(date -Is) ==="
echo "ESD=$ESD"
echo "PYTHON=$PYTHON ($(command -v "$PYTHON"))"
echo "config.yaml:"
"$PYTHON" - "$ESD/config.yaml" <<'PY'
import sys
from pathlib import Path

import yaml

cfg = yaml.safe_load(Path(sys.argv[1]).read_text()) or {}
print("  models :", cfg.get("models") or "(all catalog minus exclude)")
print("  exclude:", cfg.get("exclude") or "(none)")
PY

echo
echo "=== Preflight: land-sea masks ==="
missing=0
for domain in alps nz sa; do
  path="$MASKS/${domain}_landsea.nc"
  if [[ -s "$path" ]]; then
    echo "OK $path"
  else
    echo "MISSING $path"
    missing=1
  fi
done
if [[ "$missing" -ne 0 ]]; then
  echo "Build masks first: cd analyses/ESD/land-sea-mask && python generate_mask.py"
  exit 1
fi

run() {
  echo
  echo ">>> $*"
  "$@"
}

echo
echo "=== Land tasmax cache (build_cache.py --land-only) ==="
cd "$CACHE"
for domain in ALPS NZ SA; do
  run "$PYTHON" build_cache.py --land-only "${FORCE[@]}" --domain "$domain" &
done
wait

echo
echo "=== Done $(date -Is) ==="
echo "Land cache: $CACHE/cc_signals_land_*.csv  $CACHE/bias_abs_mean_land_*.csv"
echo "Log: $LOG"
echo "Plot land figures with: bash analyses/ESD/regenerate_land_figures.sh"
