#!/usr/bin/env bash
# Plot --grid land for ESD figures that use tasmax land / precip all-grid.
# Does not rebuild the shared cache — run rebuild_land_cache.sh first.
# Does not overwrite all-point PDFs.
#
# Order respects figure-local caches:
#   hist_future_metrics → agreement_biases → timeseries → spread_evolution
#
# Usage:
#   bash analyses/ESD/regenerate_land_figures.sh
#   PYTHON=python3 bash analyses/ESD/regenerate_land_figures.sh
set -euo pipefail

PYTHON="${PYTHON:-python}"
ESD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CACHE="$ESD/cache"
FIGURES="$ESD/figures"
LOG="$ESD/regenerate_land_figures.log"

exec > >(tee -a "$LOG") 2>&1

echo "=== ESD land figure regenerate $(date -Is) ==="
echo "ESD=$ESD"
echo "PYTHON=$PYTHON ($(command -v "$PYTHON"))"

echo
echo "=== Preflight: land tasmax cache from rebuild_land_cache.sh ==="
missing=0
for domain in alps nz sa; do
  if [[ ! -s "$CACHE/cc_signals_land_${domain}.csv" ]]; then
    echo "MISSING $CACHE/cc_signals_land_${domain}.csv"
    missing=1
  else
    echo "OK cc_signals_land_${domain}.csv"
  fi
  if [[ ! -s "$CACHE/bias_abs_mean_land_${domain}.csv" ]]; then
    echo "MISSING $CACHE/bias_abs_mean_land_${domain}.csv"
    missing=1
  else
    echo "OK bias_abs_mean_land_${domain}.csv"
  fi
done
if [[ "$missing" -ne 0 ]]; then
  echo "Build the land tasmax cache first: bash analyses/ESD/rebuild_land_cache.sh"
  exit 1
fi

run() {
  echo
  echo ">>> $*"
  "$@"
}

fig() {
  local name="$1"
  shift
  echo
  echo "=== $name --grid land ==="
  run "$PYTHON" "$FIGURES/$name/generate_figure.py" --grid land "$@"
}

# Cheap shared-cache figures (tasmax numbers change; precip unchanged).
fig cc_signal
fig tail-amplification
fig cc_signal_spatial
fig cc_signal_spatial_corr --force
fig hist_future_metrics --settings all perfect imperfect
fig orography_overall_comparison --force --per-domain

# Short-list tiles; needs hist_future_metrics/cache/short_line_models_land.csv.
fig agreement_biases

# Annual tasmax series are rebuilt over land (_land shards). Precipitation
# shards are left as all-grid. Monthly is not in the paper; replot only.
fig timeseries --freq annual --force
fig timeseries --freq monthly --plot-only
fig spread_evolution --force

# Predictor + RCM-target I/O (linear oracle). Sequential.
fig stationarity_assumption --force

# Paper split of the GLM 4-NN figure: temperature rows only (plot from cache),
# and precipitation by drying / wetting sub-domain (no --grid: precip is all-grid).
fig stationarity_assumption --pr-model glm --n-neighbours 4 --plot-only --variables tas
echo
echo "=== stationarity_subregions ==="
run "$PYTHON" "$FIGURES/stationarity_subregions/generate_figure.py"

# Staging I/O (tasmax only). Sequential to limit memory.
fig cc_signal_error_spread --force
fig ensemble_calibration --force

echo
echo "=== Done $(date -Is) ==="
echo "Land figures: $FIGURES/<name>/figs/*_land.pdf"
echo "Log: $LOG"
