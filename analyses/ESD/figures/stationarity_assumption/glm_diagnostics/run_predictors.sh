#!/usr/bin/env bash
# Predictor treatment tests. Usage:
#   bash run_predictors.sh smoke   # NZ, stride 8, four variants
#   bash run_predictors.sh         # ALPS / NZ / SA in parallel, stride 4, all variants
set -u
cd "$(dirname "${BASH_SOURCE[0]}")"
export OMP_NUM_THREADS=5 HDF5_USE_FILE_LOCKING=FALSE
mkdir -p logs
if [[ "${1:-}" == "smoke" ]]; then
  rm -f logs/pred_smoke.done
  python predictor_tests.py --domains NZ --stride 8 --out-dir results_predictors_smoke \
    --variants G1_local4_q G2_local4_rh G3_pcs_combined_q R1_local4_raw > logs/pred_smoke.log 2>&1
  echo "EXIT=$?" > logs/pred_smoke.done
  exit 0
fi
if [[ "${1:-}" == "sa" ]]; then
  rm -f logs/pred_sa.done
  mkdir -p results_predictors/before_nan_fill
  cp results_predictors/signals_sa.csv results_predictors/attribution_sa.csv results_predictors/before_nan_fill/ 2>/dev/null
  python predictor_tests.py --domains SA --stride 4 > logs/pred_full_SA.log 2>&1
  echo "EXIT=$?" > logs/pred_sa.done
  python plot_predictor_tests.py >> logs/pred_full_SA.log 2>&1
  exit 0
fi
rm -f logs/pred_full.done
for d in ALPS NZ SA; do
  python predictor_tests.py --domains "$d" --stride 4 > "logs/pred_full_${d}.log" 2>&1 &
done
wait
echo ALLDONE > logs/pred_full.done
