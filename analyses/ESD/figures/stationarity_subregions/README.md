# Precipitation signal by drying / wetting sub-domain

Companion to [`stationarity_assumption`](../stationarity_assumption): the same
precipitation panels (Δmean pr, ΔRx1day; models, RCM reference, linear model;
Perfect / Imperfect at mid- and end-century), but averaged separately over two
sub-domains per domain so that drying and wetting regions do not cancel in the
domain mean.

## Division

One straight line per domain in lon/lat (straight on the PlateCarree maps),
defined in [`subregions.py`](subregions.py):

| Domain | Line (lon, lat) → (lon, lat) | A = drying | B = wetting |
|--------|------------------------------|------------|-------------|
| ALPS | (0.25, 47.0) → (20.5, 40.0) | south | north |
| NZ | (166.0, −35.75) → (179.75, −43.0) | north | south |
| SA | (23.0, −34.25) → (32.25, −22.5) | west | east |

The drying side is the side that contains `drying_point`. The same division
is used for mid- and end-century. The run prints the RCM end-century Δmean pr
of each sub-domain as a check (drying < 0 < wetting).

## Geometry

`figs/stationarity_subregions_pr_<suffix>.pdf` (+ `.png`):

- Top row: RCM mid- and end-century Δmean pr per domain, side by side (BrBG, shared colour scale),
  dividing line, sub-domain A hatched, A/B labels.
- Block A (drying): Δmean pr and ΔRx1day rows × ALPS / NZ / SA.
- Block B (wetting): same rows.
- Panels are drawn by `stationarity_assumption.plot_signal_panel` (same
  outlier rule, markers, violins and legend as Figure A there).

## Signal recipe

Sub-domain value = mean over the sub-domain cells of the grid-point relative
signal field `cc.cc_signal_field` (cells with a historical index ≤ 0.1 are
NaN; precipitation uses land and sea, as in the domain-mean figure).

| Source | Field |
|--------|-------|
| RCM | `../../cache/spatial/{dom}_{metric}_{period}.nc` → `truth_signal` |
| Generative ensembles | `../../cache/spatial_members/…` — sub-domain mean per member, then mean over members (as `cc.cc_signal_delta`) |
| Other models (incl. DeepESDcrps-IFCAv2, no member axis in the member cache) | `../../cache/spatial/…` → `pred_{perfect,imperfect}` |
| Linear model | perfect-predictor training fit (`../stationarity_assumption/cache/coefficients_{dom}_perfect_<suffix>.nc`) applied to the perfect and imperfect predictors of 1981–2000 and both future periods; no refit |

Default linear model: Bernoulli–Gamma GLM, four nearest predictor nodes
(`_glm_nn4`), as in the paper.

The run also recomputes whole-domain values with the same routine and compares
them with the cached Figure 2 values (`domain_consistency_<suffix>.csv`). The
linear model recomputed with the unmasked formula must match
`oracle_signals_land_<suffix>.csv`. Differences for the RCM and models come
only from the ≤ 0.1 historical mask of the spatial fields.

## Outputs

- `figs/stationarity_subregions_pr_<suffix>.{pdf,png}`
- `cache/oracle_pr_index_{dom}_{condition}_<suffix>.nc` (linear-model pr mean
  and Rx1day fields, historical / mid / end)
- `cache/subregion_{signals,references,oracle}_<suffix>.csv`
- `cache/domain_consistency_<suffix>.csv`

## Run

```bash
cd analyses/ESD/figures/stationarity_subregions

# Linear-model fields per domain (parallel), then the figure
python generate_figure.py --domains ALPS --no-plot &
python generate_figure.py --domains NZ --no-plot &
python generate_figure.py --domains SA --no-plot &
wait
python generate_figure.py --plot-only
```

Optional: `--pr-model {linear,glm}`, `--n-neighbours {1,4}` (must match a
cached perfect fit in `stationarity_assumption`), `--force`, `--n-jobs`,
`--no-outlier-filter`, `--output-dir`, `--local-cache-dir`.
