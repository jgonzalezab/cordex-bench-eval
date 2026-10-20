# Area-mean index time series

Plot **absolute** area-mean index time series (not climate-change signal) for
RCM truth and DL models across historical, mid-century, and end-century.

## Geometry

One PDF per domain (`timeseries_{freq}_{DOMAIN}.pdf`):

| | Perfect | Imperfect |
|---|---|---|
| **Mean** | hist \| mid \| end | hist \| mid \| end |
| **TXx** | … | … |
| *(spacer)* | | |
| **SDII** | … | … |
| **Rx1day** | … | … |

- Left gutters: Tasmax / Pr
- Left y-axis labels identify the index (Mean, TXx, SDII, Rx1day)
- RCM (black) is identical in both columns (truth has no perfect/imperfect)
- Periods are drawn as three gapped segments on a shared x-axis
- Legend at the bottom (RCM + models)

## Index recipes

Daily fields from staging/target → temporal aggregate → spatial area mean:

| Index | Variable | Aggregation |
|-------|----------|-------------|
| Mean | `tasmax` | monthly/annual mean |
| TXx | `tasmax` | monthly/annual max |
| SDII | `pr` | monthly/annual mean on wet days (`pr ≥ 1`) |
| Rx1day | `pr` | monthly/annual max |

- **Deterministic:** solid line
- **Generative:** dashed ensemble-mean line + min–max shadow over ≤5 members
  (fixed seed `0` if the file has more than 5 members)

## Model selection

| Flag | Behaviour |
|------|-----------|
| *(neither)* | **Default.** For each index, the top `--n-best` (default 4) models from [`../agreement_biases/cache/agreement_counts.csv`](../agreement_biases/cache/agreement_counts.csv), ranked by agreement sum (P + I) then name. The **same four models** are drawn in both Perfect and Imperfect (and in every domain PDF). |
| `--models A B C` | Same DL models in every panel (+ RCM) |
| `--best` / `--n-best N` | **Per panel** (domain × index × condition): top N by RMSE of area-mean series vs RCM, pooled over the three periods |

Agreement ranking is cross-domain, so ALPS / NZ / SA show the same models for a given index. Best-RMSE sets can differ across rows and Perfect/Imperfect columns.

Colours are assigned **per PDF** from the models that appear in that figure
(Lab-distinct palette; orog/v2 siblings are spread apart). The same model
may have a different colour in ALPS vs NZ vs SA.

## Inputs

| Source | Path |
|--------|------|
| Predictions | `data/staging/<model>/<DOM>_Domain/ESD_pseudo_reality/<period>/<condition>/…` |
| Truth | `data/target/<DOM>_domain/test/<period>/target/…` |
| Model filter | [`../../config.yaml`](../../config.yaml) |
| Agreement ranking | [`../agreement_biases/cache/agreement_counts.csv`](../agreement_biases/cache/agreement_counts.csv) |

## Outputs

- `figs/timeseries_{annual\|monthly}_{ALPS\|NZ\|SA}.pdf`
- Local cache shards: `cache/{domain}_{metric}_{freq}_{period}_{condition}.nc`
  (`rcm(time)`, `pred(model, member, time)`, `model_class(model)`).
  `--grid land` adds `_land` before `.nc` for `mean_tasmax` and `txx` only.

## Run

```bash
cd analyses/ESD/figures/timeseries

# Build local cache (expensive; once per freq)
python generate_figure.py --freq annual --force
python generate_figure.py --freq monthly --force

# Plot agreement top-4 per index (default if --models/--best omitted)
python generate_figure.py --freq annual --plot-only

# Per-panel RMSE top-4
python generate_figure.py --freq annual --plot-only --best --n-best 4

# Explicit models
python generate_figure.py --freq annual --plot-only \
  --models ResGAN-v2 EnScale DeepESD-IFCAv1 DetUNet-v2

# Smoke test
python generate_figure.py --freq annual --domains ALPS \
  --models ResGAN-v2 --force
```

Optional: `--domains`, `--cache-dir`, `--output-dir`, `--agreement-cache`,
`--data-root`, `--staging-root`, `--catalog-path`,
`--grid all|land`.

`--grid land` averages tasmax (Mean and TXx) over land grid points and writes
those shards with a `_land` suffix
(`{domain}_{metric}_{freq}_{period}_{condition}_land.nc`). Precipitation
shards are not rebuilt and stay all-grid. The PDF is
`timeseries_{freq}_{DOMAIN}_land.pdf`. Model selection uses
`agreement_counts_land.csv`. The all-grid shards are left in place.
