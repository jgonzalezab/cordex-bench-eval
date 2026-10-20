# Inter-model spread vs Hist Perfect bias percentile

Same domain × metric grid as [`hist_future_metrics`](../hist_future_metrics).
Each panel shows how inter-model spread of the mid- and end-century annual
area-mean series grows as more models (ranked by Historical Perfect
abs-mean bias) are included — with separate curves for Perfect and
Imperfect in each period.

## Geometry

One PDF (`figs/spread_evolution.pdf`):

| | ALPS | NZ | SA |
|---|---|---|---|
| **Mean** | … | … | … |
| **TXx** | … | … | … |
| *(spacer)* | | | |
| **SDII** | … | … | … |
| **Rx1day** | … | … | … |

Per panel:

- **X-axis:** percentile of Historical Perfect abs-mean bias (same ranking
  axis as `hist_future_metrics`)
- **Y-axis:** mean over years of the year-wise inter-model std of those
  models’ annual series
- Four curves (same model set at each percentile):
  - Mid Perfect (green `#1a9850`, solid)
  - Mid Imperfect (green, dashed)
  - End Perfect (red `#b2182b`, solid)
  - End Imperfect (red, dashed)
  Period colours and solid/dashed Perfect/Imperfect match
  [`experimental_design`](../experimental_design)
- Dotted vertical line at **P25** (lowest 25% Hist Perfect)

Left gutters: Tasmax [K] / Pr [mm/day]. Shared y-limits across domains
within each metric row.

## Model subset at percentile P

Per panel (domain × metric):

1. Load `bias_abs_mean_*.csv`
2. Drop Tukey outliers as in `hist_future_metrics --settings imperfect`
   (extent over Hist Perfect + Mid Imperfect + End Imperfect;
   fence = Q3 + 1.5·IQR)
3. Keep models present in **all four** timeseries shards
4. Threshold `t(P) = quantile(x_m, P/100)` of Hist Perfect bias
5. Selected set: `{m | x_m ≤ t(P)}` (cumulative); scored on every setting

Default P grid: `10, 15, …, 100`. Skip a point if fewer than 2 models.

## Spread recipe

From
`timeseries/cache/{domain}_{metric}_annual_{mid,end}_century_{perfect,imperfect}.nc`:

1. Ensemble mean over `member` (same as the `timeseries` line)
2. Stack annual values for the selected models
3. `std_t = nanstd(models, ddof=1)` at each year
4. `y(P) = nanmean(std_t)` over years

RCM is not included.

## Inputs

| Source | Path |
|--------|------|
| Abs-mean bias | [`../../cache/bias_abs_mean_*.csv`](../../cache/) |
| Timeseries annual shards | [`../timeseries/cache/`](../timeseries/cache/) |
| Model filter | [`../../config.yaml`](../../config.yaml) |

## Outputs

- `figs/spread_evolution.pdf`
- `cache/spread_vs_percentile.csv`
  (`domain, metric, period, condition, percentile, n_models, std`)

## Run

```bash
# Ensure timeseries annual cache exists (once)
cd analyses/ESD/figures/timeseries
python generate_figure.py --freq annual --force

cd ../spread_evolution
python generate_figure.py --force
python generate_figure.py --plot-only
python generate_figure.py --force --domains ALPS --percentiles 10 25 50 75 100
```

Optional: `--cache-dir`, `--local-cache-dir`, `--timeseries-cache`,
`--output-dir`, `--domains`, `--percentiles`, `--force`, `--plot-only`,
`--grid all|land`.

`--grid land` ranks tasmax by the land Hist-Perfect bias and reads the land
tasmax annual shards (`*_mean_tasmax_annual_*_land.nc`, `*_txx_annual_*_land.nc`).
Precipitation still uses the all-grid shards. Rebuild the land tasmax series
first:

```bash
cd analyses/ESD/figures/timeseries
python generate_figure.py --freq annual --force --grid land
```
