# Historical vs future period bias

Abs-mean spatial bias of period indices (not climate-change signals).

## Geometry

Same layout in every PDF: one vertical line per model.

- **X-axis:** historical perfect abs-mean bias
- **Y-axis:** abs-mean bias of the selected experiments
- Marker shapes encode those y-settings; a line joins them
- Dashed vertical line: 25th percentile of historical-perfect bias across all DL models
- Per panel, the 3 models at/left of that line with the shortest vertical
  evaluation-setting line are written to `cache/short_line_models.csv`

`--settings` chooses which experiments go on y (several names write several PDFs):

| `--settings` | Y-axis experiments | Output |
|---|---|---|
| `all` (default) | Hist I / Mid P / Mid I / End P / End I | `hist_future_metrics.pdf` |
| `perfect` | Mid P / End P | `hist_future_metrics_perfect.pdf` |
| `imperfect` | Mid I / End I | `hist_future_metrics_imperfect.pdf` |

Colour = generative / deterministic (same as `cc_signal`); open marker = orography.

Perfect and imperfect PDFs share axis limits on each matching panel (same
domain × metric), so the y-axis scale is comparable. The combined `all`
figure keeps independent per-panel limits.

## Bias formula

Uses the ml-benchmark evaluation stack (`evaluation.indices` + `diagnostics.bias_index`):

1. Index field on prediction and RCM truth
2. `bias = index(pred) − index(truth)`
3. Scalar = `mean(|bias|)` over grid points (`abs_mean`)

| Metric | Variable | Index | Member handling |
|--------|----------|-------|-----------------|
| Bias Mean | tasmax | `evaluation.indices.mean` | mean |
| Bias TXx | tasmax | `evaluation.indices.txx` | member_mean (n=5) |
| Bias SDII | pr | `evaluation.indices.sdii` | member_mean (n=5) |
| Bias Rx1day | pr | `evaluation.indices.rx1day` | member_mean (n=5) |

## Inputs

| Source | Path |
|--------|------|
| Abs-mean bias | `../../cache/bias_abs_mean.csv` or `bias_abs_mean_{domain}.csv` |

## Outputs

- `figs/hist_future_metrics.pdf`
- `figs/hist_future_metrics_perfect.pdf`
- `figs/hist_future_metrics_imperfect.pdf`
- `cache/short_line_models.csv` (top-3 shortest-line models per panel; updated
  on every run, merging by `--settings`)

## Run

```bash
cd analyses/ESD/cache
python build_cache.py --bias-only          # or full build_cache.py
# parallel:
python build_cache.py --bias-only --domain ALPS &
python build_cache.py --bias-only --domain NZ &
python build_cache.py --bias-only --domain SA &
wait

cd ../figures/hist_future_metrics
python generate_figure.py
python generate_figure.py --settings perfect imperfect
```

Optional: `--domains ALPS NZ`, `--cache-dir`, `--output-dir`,
`--grid all|land` (land: tasmax |bias| over land; precip unchanged;
writes `*_land.pdf`). Model subset via [`../../config.yaml`](../../config.yaml).
