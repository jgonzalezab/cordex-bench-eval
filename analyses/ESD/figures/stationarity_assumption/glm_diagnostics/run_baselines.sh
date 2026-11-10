#!/usr/bin/env bash
# Candidate linear references for the paper (see README, "Predictor treatment"):
#   tasmax: ridge, 4 NN, standardised predictors  (suffix nn4_std)
#   pr:     Bernoulli-Gamma GLM, 4 NN, RH for q   (suffix glm_nn4_rh)
# Writes new cache files and figures only; the glm_nn4 caches and PDFs are untouched.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")"
SA=../generate_figure.py
SUB=../../stationarity_subregions/generate_figure.py
PERDOM=cache_rh_by_domain
export HDF5_USE_FILE_LOCKING=FALSE
mkdir -p logs
rm -f logs/baselines.done

# Temperature: ridge only, cheap; all conditions, then imperfect from the perfect fit.
(
  export OMP_NUM_THREADS=1
  python "$SA" --n-neighbours 4 --standardise-ridge --grid land --variables tas --force &&
  python "$SA" --n-neighbours 4 --standardise-ridge --grid land --variables tas --apply-perfect-model
  echo "TAS_EXIT=$?"
) > logs/base_tas.log 2>&1 &

# Precipitation: perfect fit per domain in parallel, each in its own cache dir.
for d in ALPS NZ SA; do
  OMP_NUM_THREADS=5 python "$SA" --pr-model glm --n-neighbours 4 --humidity rh \
    --conditions perfect --domains "$d" --variables pr \
    --local-cache-dir "$PERDOM/$d" --output-dir "$PERDOM/$d/figs" \
    > "logs/base_pr_fit_$d.log" 2>&1 &
done
wait

export OMP_NUM_THREADS=5
{
  python merge_domain_caches.py --from-dir "$PERDOM" --suffix glm_nn4_rh &&
  python "$SA" --pr-model glm --n-neighbours 4 --humidity rh --variables pr --apply-perfect-model
  echo "PR_APPLY_EXIT=$?"
} > logs/base_pr_apply.log 2>&1

for d in ALPS NZ SA; do
  python "$SUB" --humidity rh --domains "$d" --no-plot --force > "logs/base_sub_$d.log" 2>&1 &
done
wait
python "$SUB" --humidity rh --plot-only > logs/base_sub_plot.log 2>&1
echo "SUB_EXIT=$?" >> logs/base_sub_plot.log
echo DONE > logs/baselines.done
