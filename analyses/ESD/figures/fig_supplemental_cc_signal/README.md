# Supplemental all-model CC-signal maps

Plot-only companion figures: climate-change signal maps for **every** model
(plus an emphasized RCM reference panel), for the paper supplement.

## Geometry

- **48 PDFs:** domain × metric × period × mode  
  domains = `ALPS`, `NZ`, `SA`  
  metrics = `mean_tasmax`, `txx`, `mean_pr`, `rx1day`  
  periods = `mid_century`, `end_century`  
  modes = `perfect`, `imperfect`
- **One domain per PDF** (no stacked multi-domain figure)
- **No figure-level title**
- **Layout:** continuous grid (default 4 columns)  
  - **RCM** first, spanning 2 columns, thicker frame + larger label  
  - remaining cells = DL models (generative first, then deterministic;
    alphabetical within class)
- Shared horizontal colourbar (temperature: positive `Reds`; precip:
  diverging `BrBG`), matching `cc_signal_spatial`

## Inputs

| Source | Path |
|--------|------|
| Spatial CC signals | `../../cache/spatial/{domain}_{metric}_{period}.nc` |
| Model filter | [`../../config.yaml`](../../config.yaml) |

No new cache is written. Missing NetCDFs fail with a pointer to
`analyses/ESD/cache/build_cache.py`.

## Outputs

```
figs/supplemental_cc_signal_{metric}_{period}_{mode}_{domain}.pdf
```

## Run

```bash
cd analyses/ESD/figures/fig_supplemental_cc_signal

# Full 48-PDF set
python generate_figure.py

# Smoke test
python generate_figure.py \
  --metrics mean_tasmax --periods end_century --modes perfect \
  --domains ALPS
```

Optional: `--cache-dir`, `--output-dir`, `--models`, `--n-cols`, `--n-levels`.
