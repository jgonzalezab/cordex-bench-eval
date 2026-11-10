#!/usr/bin/env bash
# Figures revised for the review round (2026-11-03).
set -u
cd /lustre/gmeteo/WORK/abadj/cordex-bench-eval/analyses/ESD/figures
export HDF5_USE_FILE_LOCKING=FALSE
LOG=/lustre/gmeteo/WORK/abadj/cordex-bench-eval/analyses/ESD/figures/stationarity_assumption/glm_diagnostics/logs/review_figs.log
{
  (cd experimental_design && python generate_figure.py)
  (cd cc_signal_spatial_corr && python generate_figure.py --perfect-overview)
  (cd tail_amplification && python generate_figure.py --grid land --combined)
  (cd orography_overall_comparison && python generate_figure.py --grid land --plot-only)
} > $LOG 2>&1
echo EXIT_DONE >> $LOG
