# Stationarity of the predictor–predictand link

Per-grid-point regression from the benchmark predictors to daily RCM
`tasmax`/`pr`. `tasmax` is always a ridge regression. Precipitation is the
same ridge by default, or a Bernoulli–Gamma GLM (`--pr-model glm`). The
historically trained map is the extrapolation oracle; a refit on the
end-century period tests whether intercepts are stationary in the
pseudo-reality. Contributed DL predictions are not opened: model dots come
from the shared area-mean cache.

Formulae, the wet-day threshold, the deterministic prediction rule, and the
four-neighbour predictor option are in [`METHODS.md`](METHODS.md).

- If the oracle recovers the RCM climate-change signal, these predictors
  contain a stationary-enough linear map and remaining DL error is a
  model/extrapolation issue.
- If the refitted intercepts move, the link itself is non-stationary
  and no historically trained model can recover the signal from these
  predictors.

Perfect = coarsened-RCM predictors. Imperfect = raw GCM predictors.

## Geometry

**`stationarity_assumption.pdf`** — same 4×3 layout as `cc_signal`
(metric rows × ALPS/NZ/SA). RCM reference is the black period-spanning
hline. The oracle is a purple diamond at each Perfect/Imperfect
× mid/end position. The legend says "Linear model" for the default ridge
and "GLM (Bernoulli-Gamma)" when `--pr-model glm` (tasmax in that run is
still the ridge). A 4-neighbour run appends "4 NN".

**`stationarity_coefficients.pdf`** — hexbin of intercept
(end-century vs train), 1:1 line; perfect (blue) and imperfect (orange).
The default has two rows, tasmax [K] then pr [mm d⁻¹]. `--pr-model glm`
has three: tasmax, occurrence intercept [logit], amount intercept
[log mm d⁻¹].

Other model settings add a suffix (`_glm`, `_nn4`, `_glm_nn4`, `_sim`)
before `_land` and `.pdf`. `--grid land` restricts tasmax cells to land
(precip unchanged).

## Regression model

Ridge with intercept at every target grid cell, native units, all numeric
time-varying predictors in the NetCDF (drop `time_bnds` / static; drop a
variable if missing fraction > 1%). Precipitation predictions from the
ridge are clipped at 0. With `--n-neighbours 1` (the default) predictors
are copied when the grids match and bilinearly interpolated when they do
not. `--n-neighbours 4` does not interpolate: each target cell is predicted
from the four nearest predictor-grid nodes, for tasmax and precipitation.

`--pr-model glm` replaces only the precipitation ridge with a
Bernoulli–Gamma GLM (wet day ≥ 1 mm d⁻¹, deterministic VALUE/`downscaleR`
prediction). `--glm-simulate` draws one stochastic series instead. See
[`METHODS.md`](METHODS.md).

| Setting | Training X | Training y | Apply |
|---------|------------|------------|--------|
| Perfect | coarsened RCM, 1961–1980 | RCM 1961–1980 | perfect predictors, 1981–2000 and future |
| Imperfect | GCM 1961–1980 if present, else historical GCM 1981–2000 | matching RCM target | imperfect predictors, 1981–2000 and future |

The imperfect 1981–2000 fallback is used when
`train/ESD_pseudo_reality/predictors/imperfect/` is absent (the documented
train file is coarsened-RCM only). The source is recorded in
`cache/oracle_meta.csv`.

`--apply-perfect-model` does not train on imperfect predictors. Figure A then
uses the perfect-predictor fit (1961–1980, the ESD deep-learning training
period) for both Perfect and Imperfect markers. The occurrence cutoff stays
the one from that fit. Coefficient files and the intercept figure stay the
separate perfect and imperfect fits. The previous imperfect-fitted signals
are kept as `cache/oracle_signals[_land]_<suffix>_imperfectfit.csv`.

Climate-change indices match `cc_lib` (mean and annual-max extremes;
precip relative %). Historical baseline is always 1981–2000.

## Inputs

- Shared cache: `../../cache/cc_signals.csv`, `../../cache/cc_references.csv`
- Predictors: `data/target/<DOM>_domain/{train,test}/.../predictors/...`
- RCM targets: `data/target/<DOM>_domain/{train,test}/.../target/pr_tasmax_*.nc`
- Training-target fallback: `ml-benchmark/data/<DOM>/...` (same as quantile-clipping)

## Outputs

Default (linear precipitation, one predictor node):

- `figs/stationarity_assumption.pdf`
- `figs/stationarity_coefficients.pdf`
- Local cache: `cache/oracle_signals.csv`, `cache/oracle_signals_land.csv`,
  `cache/oracle_meta.csv`, `cache/coefficients_{domain}_{condition}.nc`

GLM and/or four-neighbour runs use the same names with a suffix
(`_glm`, `_nn4`, `_glm_nn4`, `_sim`, and `_land` on the PDFs). They do not
overwrite the default cache. `oracle_meta.csv` is shared; rows are keyed by
domain, condition, `pr_model`, `n_neighbours`, and `glm_simulate`.

Land PDFs use the `_land` stem (`cc.pdf_stem`). Both all-grid and land
oracle CSVs are written in one fit pass.

## Run

```bash
cd analyses/ESD/figures/stationarity_assumption
python generate_figure.py
```

Bernoulli–Gamma precipitation, and the four nearest predictor nodes.
The GLM fit is batched across cells and uses the normal BLAS threads;
`--n-jobs` only parallelises cells that have missing days:

```bash
python generate_figure.py --pr-model glm --n-jobs 8
python generate_figure.py --pr-model glm --n-neighbours 4 --n-jobs 8
```

Apply the perfect-trained model to imperfect predictors and redraw Figure A
(no refit). Repeat `--pr-model` and `--n-neighbours` of the cached perfect fit:

```bash
python generate_figure.py --pr-model glm --n-neighbours 4 --apply-perfect-model --grid land
python generate_figure.py --pr-model glm --n-neighbours 4 --grid all --plot-only
```

Replot from cache. Repeat the same `--pr-model`, `--n-neighbours`, and
`--glm-simulate` flags that were used to fit:

```bash
python generate_figure.py --plot-only
python generate_figure.py --pr-model glm --n-neighbours 4 --plot-only
```

Optional: `--domains`, `--cache-dir`, `--local-cache-dir`, `--data-root`,
`--mlbenchmark-root`, `--force`, `--no-outlier-filter`,
`--pr-model {linear,glm}`, `--glm-simulate`, `--n-neighbours {1,4}`,
`--apply-perfect-model`,
`--n-jobs`, `--grid all|land` (land: tasmax over land only; precip unchanged;
writes `figs/stationarity_assumption_land.pdf` and
`figs/stationarity_coefficients_land.pdf`, plus any model suffix).
