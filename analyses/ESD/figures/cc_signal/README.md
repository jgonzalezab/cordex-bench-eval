# CC-signal fidelity across periods

Migrated from `ESD-analysis/figures/fig02_cc_signal`.

Requires the shared area-mean cache from [`../../cache/build_cache.py`](../../cache/build_cache.py).

## Inputs

- `../../cache/cc_signals.csv`
- `../../cache/cc_references.csv`

## Outputs

- `figs/cc_signal.pdf`

## Run

```bash
cd analyses/ESD/cache && python build_cache.py   # once
cd ../figures/cc_signal && python generate_figure.py
```

Optional flags: `--domains`, `--cache-dir`, `--no-outlier-filter`,
`--grid all|land` (land: tasmax over land only; precip unchanged;
writes `figs/cc_signal_land.pdf`).
