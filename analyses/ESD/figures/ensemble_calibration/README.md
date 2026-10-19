# Spread–skill of generative ensembles

Companion to [`cc_signal_error_spread`](../cc_signal_error_spread): rank
histograms show whether the RCM is equally likely among members; this figure
shows whether **member spread tracks ensemble-mean error** under unseen
conditions.

Restricted to catalog **generative** models with a `member` dimension.

## Geometry

One PDF (`figs/ensemble_calibration.pdf`), three domain rows × two variable
columns:

| | Tasmax | Pr |
|---|---|---|
| **ALPS** | | |
| **NZ** | | |
| **SA** | | |

Each generative model is a coloured trajectory of four settings (marker
encodes the setting):

Hist Perf. (`o`) → Hist Imperf. (`s`) → End Perf. (`^`) → End Imperf. (`D`)

- **x:** Corrected RMS spread [K] / [mm/day] — \(\sqrt{\langle s^{2}\rangle}\,\sqrt{(m+1)/m}\)
- **y:** Ensemble-mean RMSE [K] / [mm/day]
- Solid 1:1 line = calibrated (spread matches error); not in the legend
- Colour identifies the model (legend); orography versions use open markers
- x-axis label on every panel
- Independent equal-aspect limits per panel (ALPS imperfect error is not
  averaged with NZ / SA)
- SA tasmax: Tukey outliers (UiBCorrDiff-orog end-imperfect RMSE ≈ 275 K
  and a few other imperfect points) are clipped to the panel edge as
  outward triangles so the remaining trajectories are readable

Read a trajectory as: up = error grew faster than spread (underdispersive);
right = spread grew faster than error (overdispersive); along 1:1 = UQ
adapted.

## Spread–skill recipe

Daily fields, all days and grid points (time chunked only for memory). RMSE
and spread are compared as **RMS quantities**:

1. Align prediction and RCM on calendar day (same as `cc_signal_error_spread`)
2. Per cell/day: `s` = sample std across members (`ddof=1`);
   `err²` = (ensemble mean − RCM)²
3. `spread = √(mean of s²)`
4. `RMSE = √(mean of err²)`
5. `spread_corrected = spread × √((m+1)/m)` (Fortin et al. 2014; calibrated ⇒
   RMSE ≈ corrected spread)

No member subsampling. tasmax converted from K when needed; SA precipitation
truth converted from kg m⁻² s⁻¹ when needed.

`--force` is required after changing the spread definition (mean of `s` →
RMS of `s`); old `spread_error.csv` files are not comparable.

## Notable trajectories

From the per-domain cache (recomputed RMS spread may shift the numbers
slightly):

- **Spread ≈ 0 K** (`spaGAN`, `spaGAN-orog`): near-deterministic “generative”
  ensembles (candidate for mode collapse). On ALPS tasmax they also exceed
  6 K imperfect RMSE.
- **tasmax imperfect RMSE > 6 K:** those two models, ALPS only.
- **pr imperfect RMSE > 10 mm/day:** `ResGAN-v2` (ALPS, NZ), `ResGAN-v2-orog`
  (NZ). On SA almost every generative model exceeds this under end-century
  imperfect predictors (decorrelated weather; compare `timeseries_SA`).

The generator prints these lists and their overlap with `cc_signal` Tukey
outliers on every plot, including `--plot-only`.

## Inputs

| Source | Path |
|--------|------|
| Predictions | `data/staging/<model>/<DOM>_Domain/ESD_pseudo_reality/<period>/<condition>/…` |
| Truth | `data/target/<DOM>_domain/test/<period>/target/…` |
| Model filter | [`../../config.yaml`](../../config.yaml) (generative ensembles only) |
| CC-signal overlap | [`../../cache`](../../cache) (`cc_signals*.csv`) |

## Outputs

- `figs/ensemble_calibration.pdf` (all grid points)
- `figs/ensemble_calibration_land.pdf` (`--grid land`: tasmax land cells;
  precip unchanged)
- Local cache: `cache/spread_error.csv` / `cache_land/spread_error.csv`
  (`model, domain, variable, setting, n_members, spread, rmse, spread_corrected, …`)

## Run

```bash
cd analyses/ESD/figures/ensemble_calibration

# Full compute + plot (expensive: all days × cells × ensembles)
python generate_figure.py --force

# Land tasmax (requires the all-grid cache for precip)
python generate_figure.py --force --grid land

# Smoke test
python generate_figure.py --force --domains ALPS --models EnScale --variables tasmax

# Replot from local cache
python generate_figure.py --plot-only
```

Optional: `--domains ALPS NZ SA`, `--variables tasmax pr`, `--models …`,
`--cache-dir`, `--output-dir`, `--data-root`, `--staging-root`,
`--grid all|land`.
