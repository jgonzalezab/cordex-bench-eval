#!/usr/bin/env bash
# Run on screen cpu: land tasmax cache, then --grid land figures.
set -euo pipefail
ESD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$ESD/rebuild_land_cache.sh"
bash "$ESD/regenerate_land_figures.sh"
