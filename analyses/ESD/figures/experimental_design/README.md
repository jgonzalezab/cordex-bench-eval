# Experimental design + predictor-space shift

Migrated from `ESD-analysis/figures/fig01_experimental_design`.

## Inputs

- Predictor NetCDFs under `data/target/<DOM>_domain/` (train + test, perfect/imperfect).
- Training GCM per domain from `cordex_bench_eval.mappings.GCM_TRAIN`.

## Outputs

- `figs/experimental_design.pdf`
- Shared cache: `../../cache/experimental_design_domain_stats.csv`

## Run

```bash
cd analyses/ESD/figures/experimental_design
python generate_figure.py
```

Optional flags: `--data-root`, `--output-dir`, `--cache-dir`.
