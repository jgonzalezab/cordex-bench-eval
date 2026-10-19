# Tail amplification of extremes vs the mean

Scatter of the area-mean extreme climate-change signal against the
area-mean mean signal, **end-century only**. The 1:1 line is the locus
where the tail shifts with the mean (no change in distribution shape);
the RCM is a single reference point (no perfect/imperfect split).

Requires the shared area-mean cache from [`../../cache/build_cache.py`](../../cache/build_cache.py).

## Geometry

Two PDFs (`perfect` | `imperfect`), columns = domains (ALPS, NZ, SA):

| Row | x | y |
|-----|---|---|
| 1 | Δmean tasmax [K] | ΔTXx [K] |
| 2 | Δmean pr [%] | ΔRx1day [%] |

Each panel shows every model once. Colour is generative / deterministic
(same as `cc_signal`); open marker = orography. The RCM is a black star
with the Δextreme/Δmean ratio labelled when both have the same sign.
Equal-aspect axes, origin included, 1:1 line through the origin.
Matching perfect/imperfect panels share axis limits.

Per-panel Tukey fence (`cc._robust_limits`) plus `OUTLIER_MIN_DELTA` on
the mean and the extreme vs the RCM; omitted models are noted in-panel
and marked as triangles at the axis edge.

## Inputs

- `../../cache/cc_signals.csv` (or `cc_signals_{domain}.csv` shards)
- `../../cache/cc_references.csv` (or `cc_references_{domain}.csv` shards)

## Outputs

- `figs/tail_amplification_perfect.pdf`
- `figs/tail_amplification_imperfect.pdf`

## Run

```bash
cd analyses/ESD/cache && python build_cache.py   # once
cd ../figures/tail-amplification && python generate_figure.py
```

Optional flags: `--domains`, `--cache-dir`, `--no-outlier-filter`,
`--settings perfect` / `--settings imperfect` (default: both),
`--grid all|land` (land: tasmax over land only; precip unchanged;
writes `figs/tail_amplification_{perfect,imperfect}_land.pdf`).
