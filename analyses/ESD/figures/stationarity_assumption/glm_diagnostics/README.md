# Why the precipitation GLM overestimates the climate-change signal

`glm_diagnostics.py` refits the Bernoulli–Gamma GLM of the stationarity figure
(4 nearest predictor nodes, perfect predictors 1961–1980) on every 4th target
cell in each direction (1024 cells per domain) and writes, per domain:

- `results/signals_{dom}.csv`: end-century minus 1981–2000 change (%) of mean
  precipitation, Rx1day, wet-day frequency and wet-day intensity, plus the
  1981–2000 bias (%) against the RCM, for the RCM and every variant, under
  perfect and imperfect predictors.
- `results/attribution_{dom}.csv` (baseline only): mean change of the
  occurrence (logit) and amount (log) linear predictors split by predictor
  group (t, q, z, u, v), and the fraction of future wet days / annual-maximum
  days whose amount linear predictor exceeds its 1961–1980 maximum.

Variants: `baseline`, ridge penalty ×100 / ×1000 / ×10000 (`lambda_1e-1`,
`lambda_1`, `lambda_10`), predictor subsets (`no_t`, `no_q`, `dyn_only` =
z, u, v), `nearest_node` (one node instead of four) and `pooled_hist_end`
(fit on 1961–1980 + 2080–2099 RCM, then applied as usual).

Signals are domain means of grid-point % changes over cells whose historical
index exceeds a small floor (0.1 mm/day; 0.005 for wet-day frequency).

```bash
bash run_all.sh          # three domains in parallel, ~50 min on cpu1
```
