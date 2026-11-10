#!/usr/bin/env bash
# Run the GLM diagnostics for the three domains in parallel (one process each).
set -u
cd "$(dirname "${BASH_SOURCE[0]}")"
export OMP_NUM_THREADS=5 HDF5_USE_FILE_LOCKING=FALSE
rm -f logs/full_done.txt logs/full_.log
for d in ALPS NZ SA; do
  python glm_diagnostics.py --domains "$d" --stride 4 > "logs/full_${d}.log" 2>&1 &
done
wait
echo ALLDONE > logs/full_done.txt
