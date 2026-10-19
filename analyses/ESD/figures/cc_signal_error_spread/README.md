# Rank histograms under extrapolation

Selects the **N generative ensembles with the best (most uniform) rank
histogram in Historical Perfect**, then plots rank histograms for those models
across four settings, **separately for each domain**.

## Geometry

- **Row blocks:** one block per domain (`ALPS`, `NZ`, `SA`)
- **Within a block:** rows = selected models; columns = settings  
  Hist Perf. | Hist Imperf. | End Perf. | End Imperf.
- Same models in every domain block (selection uses mean Hist Perf. χ²/dof
  over domains)
- Shared y-axis across all panels
- x = normalized rank in `[0, 1]`
- Dashed line = uniform (calibrated) level `1/(m+1)`

## Rank recipe

- Observation rank among ensemble members (ties broken randomly)
- **All days and all grid points** (no time/space stride). Time is only
  chunked internally for memory.
- Selection score = mean over domains of χ²/dof on **Hist Perf.** (lower = better)

## Inputs

| Source | Path |
|--------|------|
| Predictions | `data/staging/<model>/<DOM>_Domain/ESD_pseudo_reality/<period>/<condition>/…` |
| Truth | `data/target/<DOM>_domain/test/<period>/target/…` |
| Model filter | [`../../config.yaml`](../../config.yaml) (generative ensembles only) |

## Outputs

- `figs/cc_signal_error_spread.pdf` — tasmax
- `figs/cc_signal_error_spread_pr.pdf` — pr
- Local cache: `cache/rank_hist.csv`, `cache/flatness.csv`

## Run

```bash
cd analyses/ESD/figures/cc_signal_error_spread

# Full compute + plot (expensive: all days × cells × ensembles)
python generate_figure.py --force

# Smoke test
python generate_figure.py --force --domains ALPS --n-models 2 --variables tasmax

# Replot from local cache
python generate_figure.py --plot-only
```

Optional: `--n-models 4`, `--domains ALPS NZ SA`, `--variables tasmax pr`,
`--cache-dir`, `--output-dir`, `--data-root`, `--staging-root`,
`--grid all|land` (land: tasmax ranks over land only; no pr_land PDF).

Recompute with `--force` after changing the rank recipe (old caches used
subsampling / pooled domains for plotting).
