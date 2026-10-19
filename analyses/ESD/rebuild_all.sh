#!/usr/bin/env bash
# Rebuild the shared ESD cache from analyses/ESD/config.yaml.
# Does not generate figures.
#
# Prerequisites:
#   - DetUNet-orog / spaGAN-orog staging dirs renamed to the catalog names
#   - catalog.json location fields updated to those dirs
#   - config.yaml already edited (exclude / models)
#
# Usage:
#   bash analyses/ESD/rebuild_all.sh
#   PYTHON=python3 bash analyses/ESD/rebuild_all.sh
set -euo pipefail

PYTHON="${PYTHON:-python}"
ESD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CACHE="$ESD/cache"
STAGING="$(cd "$ESD/../.." && pwd)/data/staging"
LOG="$ESD/rebuild_all.log"

exec > >(tee -a "$LOG") 2>&1

echo "=== ESD cache rebuild $(date -Is) ==="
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
echo "=== Preflight: orog folders must match catalog names ==="
missing=0
for name in DetUNet-orog spaGAN-orog; do
  if [[ ! -d "$STAGING/$name" ]]; then
    echo "MISSING $STAGING/$name"
    echo "  (still using underscore folder? rename it, and update catalog.json location)"
    missing=1
  else
    echo "OK $STAGING/$name"
  fi
done
if [[ "$missing" -ne 0 ]]; then
  echo "Fix staging dir names before rebuilding."
  exit 1
fi

run() {
  echo
  echo ">>> $*"
  "$@"
}

# Parallel by domain. --force required after config/path change.
# Per-domain jobs write shards; figures read shards. Do not omit --force.
echo
echo "=== Shared cache (build_cache.py --force) ==="
cd "$CACHE"
for domain in ALPS NZ SA; do
  run "$PYTHON" build_cache.py --force --domain "$domain" &
done
wait

echo
echo "=== Done $(date -Is) ==="
echo "Shared cache: $CACHE"
echo "Log: $LOG"
echo "Generate figures later: bash analyses/ESD/regenerate_figures.sh"
