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

`--perfect-overview` writes `figs/cc_signal_spatial_corr_perfect.{pdf,png}`: perfect
framework only, one column per domain (scatter, then RCM / Best 1 / Best 2 maps),
temperature on the left (land metrics from `spatial_metrics_land.csv`) and
precipitation on the right (`spatial_metrics.csv`). Run the two default modes first
so both metric caches exist.

## Run

```bash
cd analyses/ESD/cache && python build_cache.py   # once
cd ../figures/cc_signal_spatial_corr
python generate_figure.py
python generate_figure.py --domains ALPS --force
python generate_figure.py --grid land   # tasmax corr/MAE over land; no pr_land PDF
python generate_figure.py --perfect-overview   # paper figure: perfect only, all domains, tas (land) | pr
```
