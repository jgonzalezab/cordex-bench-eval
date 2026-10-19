# Spatial CC-signal maps for representative DL models

Migrated from `ESD-analysis/figures/fig021_cc_signal`.

Ranks models from the shared area-mean cache; maps use shared spatial NetCDFs.

## Inputs

| Source | Path |
|--------|------|
| Area-mean | `../../cache/cc_signals.csv`, `cc_references.csv` |
| Spatial | `../../cache/spatial/{domain}_{metric}_{period}.nc` |

## Outputs

- `figs/cc_signal_spatial_{ALPS,NZ,SA}_{tas,pr}.pdf` (end-century)
- `selected_models.csv` (local)

Temperature (`_tas`) and precipitation (`_pr`) are written as separate PDFs.
Each PDF stacks the mean block above the extreme (`mean_tasmax`/`txx`,
`mean_pr`/`rx1day`).

## Run

```bash
cd analyses/ESD/cache && python build_cache.py   # once
cd ../figures/cc_signal_spatial
python generate_figure.py
python generate_figure.py --period mid_century --domains ALPS
python generate_figure.py --grid land   # tas ranking from land area-mean; no pr_land PDF
```
