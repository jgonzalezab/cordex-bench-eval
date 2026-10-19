# Spatial CC-signal correlation vs MAE

Migrated from `ESD-analysis/figures/fig022_cc_signal_spatial_corr`.

Scatter of spatial correlation vs MAE with Best1/Best2 maps. Uses the shared
ESD cache for spatial fields and area-mean metadata/outlier filtering.

## Inputs

| Source | Path |
|--------|------|
| Area-mean | `../../cache/cc_signals.csv`, `cc_references.csv` |
| Spatial | `../../cache/spatial/{domain}_{metric}_{period}.nc` |

## Outputs

- `figs/cc_signal_spatial_corr_{ALPS,NZ,SA}_{tas,pr}.pdf`
- `spatial_metrics.csv`, `selected_models.csv` (local)

Temperature (`_tas`) and precipitation (`_pr`) are written as separate PDFs.

## Run

```bash
cd analyses/ESD/cache && python build_cache.py   # once
cd ../figures/cc_signal_spatial_corr
python generate_figure.py
python generate_figure.py --domains ALPS --force
python generate_figure.py --grid land   # tasmax corr/MAE over land; no pr_land PDF
```
