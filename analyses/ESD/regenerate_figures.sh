#!/usr/bin/env bash
# Regenerate every ESD figure from the shared cache (and staging, where needed).
# Does not rebuild the shared cache — run rebuild_all.sh first.
#
# Order respects figure-local caches:
#   hist_future_metrics → agreement_biases → timeseries → spread_evolution
# --force is passed wherever a figure can reuse a stale local cache.
#
# Prerequisites:
#   - Shared ESD cache already built (analyses/ESD/rebuild_all.sh)
#   - config.yaml already edited (exclude / models)
#
# Usage:
#   bash analyses/ESD/regenerate_figures.sh
#   PYTHON=python3 bash analyses/ESD/regenerate_figures.sh
set -euo pipefail

PYTHON="${PYTHON:-python}"
ESD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CACHE="$ESD/cache"
FIGURES="$ESD/figures"
LOG="$ESD/regenerate_figures.log"

exec > >(tee -a "$LOG") 2>&1

echo "=== ESD figure regenerate $(date -Is) ==="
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
echo "=== Preflight: shared cache from rebuild_all.sh ==="
missing=0
has_signals=0
has_bias=0
for domain in alps nz sa; do
  if [[ -s "$CACHE/cc_signals_${domain}.csv" ]]; then
    has_signals=1
  fi
  if [[ -s "$CACHE/bias_abs_mean_${domain}.csv" ]]; then
    has_bias=1
  fi
done
if [[ -s "$CACHE/cc_signals.csv" ]]; then
  has_signals=1
fi
if [[ -s "$CACHE/bias_abs_mean.csv" ]]; then
  has_bias=1
fi
if [[ "$has_signals" -eq 0 ]]; then
  echo "MISSING area-mean cache (cc_signals.csv or cc_signals_{alps,nz,sa}.csv)"
  missing=1
else
  echo "OK area-mean cache"
fi
if [[ "$has_bias" -eq 0 ]]; then
  echo "MISSING bias cache (bias_abs_mean.csv or bias_abs_mean_{alps,nz,sa}.csv)"
  missing=1
else
  echo "OK bias abs-mean cache"
fi
if [[ ! -d "$CACHE/spatial" ]]; then
  echo "MISSING $CACHE/spatial"
  missing=1
else
  echo "OK $CACHE/spatial"
fi
if [[ "$missing" -ne 0 ]]; then
  echo "Build the shared cache first: bash analyses/ESD/rebuild_all.sh"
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
  echo "=== $name ==="
  run "$PYTHON" "$FIGURES/$name/generate_figure.py" "$@"
}

# Shared-cache figures (no figure-to-figure dependency).
fig experimental_design
fig cc_signal
fig cc_signal_spatial
fig cc_signal_spatial_corr --force
fig fig_supplemental_cc_signal
fig hist_future_metrics --settings all perfect imperfect
fig orography_overall_comparison --force --per-domain

# Short-list tiles; needs hist_future_metrics/cache/short_line_models.csv.
fig agreement_biases

# Area-mean series; default model set comes from agreement_counts.csv.
# Annual shards are also the input to spread_evolution.
fig timeseries --freq annual --force
fig timeseries --freq monthly --force
fig spread_evolution --force

# Predictor + RCM-target I/O (linear oracle). Sequential.
fig stationarity_assumption --force

# Staging I/O (all days × cells × ensembles). Sequential to limit memory.
fig cc_signal_error_spread --force
fig ensemble_calibration --force

echo
echo "=== Done $(date -Is) ==="
echo "Figures: $FIGURES/<name>/figs"
echo "Log: $LOG"
