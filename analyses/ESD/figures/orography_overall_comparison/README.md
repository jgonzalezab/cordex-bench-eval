# Paired orography comparison of period abs-mean bias

Horizontal dumbbells for each catalog orography pair (no-orog → with-orog),
using the same four period-bias indices as
[`hist_future_metrics`](../hist_future_metrics). Domain-averaged by default.

Migrated in spirit from `ESD-analysis/figures/fig08_orography` panel (a);
elevation profiles are not included.

## Geometry

One PDF (`figs/orography_overall_comparison.pdf`):

| | Mid Imperfect | End Perfect | End Imperfect |
|---|---|---|---|
| **Bias Mean** | … | … | … |
| **Bias TXx** | … | … | … |
| *(spacer)* | | | |
| **Bias SDII** | … | … | … |
| **Bias Rx1day** | … | … | … |

- Left gutters: Tasmax [K] / Pr [mm/day]
- Right labels: Bias Mean / Bias TXx / Bias SDII / Bias Rx1day
- Y-axis: architecture family (deterministic then generative, then name);
  the same order in every panel except the tasmax omissions below
- X-axis: `Bias Mean [K]` / `Bias TXx [K]` / `Bias SDII [mm d⁻¹]` /
  `Bias Rx1day [mm d⁻¹]` — same quantity and label text as
  `cc.BIAS_METRICS.ylabel` / [`hist_future_metrics`](../hist_future_metrics);
  shared xlim within each metric row (starts at 0)
- Filled circle = no orography; open circle = with orography
- Marker colour = class (orange deterministic, green generative)
- Connector: blue if orography lowers |bias|, red if it raises it
- Tasmax rows omit `DeepESD-IFCAv1` (Bias Mean) and `ANN` (Bias TXx): high
  abs-mean bias in some settings would stretch the axis and hide the other pairs

`--per-domain` also writes `orography_overall_comparison_{ALPS,NZ,SA}.pdf`
with the same grid (no domain averaging).

No Tukey outlier drop: this is a paired architecture comparison.

## Pair recipe

1. Catalog models with a unique no-orog / with-orog sibling, grouped by family
   after `cc_lib.base_model_name` (then stripping leftover `-orog` / `_orog`,
   so `deepsensor_bas` / `deepsensor_orog_bas` pair).
2. Honour [`../../config.yaml`](../../config.yaml) (`models` / `exclude`).
3. For each pair × metric × setting: require both variants in **every**
   selected domain, then average abs-mean |bias| across those domains.
4. `delta` = orog − no-orog (negative ⇒ orography helps);
   `improvement_pct` = `(no − orog) / no × 100`.

| Metric | Variable | Index |
|--------|----------|-------|
| Bias Mean | tasmax | `mean` |
| Bias TXx | tasmax | `txx` |
| Bias SDII | pr | `sdii` |
| Bias Rx1day | pr | `rx1day` |

Member handling follows the shared bias cache (`mean` / `member_mean`).

## Inputs

| Source | Path |
|--------|------|
| Abs-mean bias | [`../../cache/bias_abs_mean_*.csv`](../../cache/) |
| Catalog / orog flag | `catalog/catalog.json` (`uses_orography`) |
| Model filter | [`../../config.yaml`](../../config.yaml) |

## Outputs

- `figs/orography_overall_comparison.pdf`
- `figs/orography_overall_comparison_{ALPS,NZ,SA}.pdf` (with `--per-domain`)
- `cache/pairs.csv` — per (pair, metric, setting, domain);
  `domain=overall` is the domain-mean
- `cache/pairs_summary.csv` — n, mean improvement %, Wilcoxon *p*

## Run

```bash
cd analyses/ESD/cache
python build_cache.py --bias-only          # once, if the bias cache is missing

cd ../figures/orography_overall_comparison
python generate_figure.py
python generate_figure.py --plot-only
python generate_figure.py --per-domain
python generate_figure.py --force --domains ALPS   # smoke / subset average
```

Optional: `--output-dir`, `--cache-dir`, `--local-cache-dir`, `--catalog-path`,
`--models`, `--grid all|land` (land: tasmax |bias| over land; precip unchanged).
