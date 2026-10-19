# ESD land–sea masks

Binary land–sea mask on the predictand grid (128×128) for ALPS, NZ, and SA.

## Rule

`1` = land, `0` = sea.

- **Default (all domains):** Natural Earth land polygons (50 m). A cell is
  land if its centre sits on land. This avoids ALADIN orography oscillating
  around zero over the Mediterranean (`orog > 0` checkerboards the sea).
- **`--method orog`:** `land = orog > 0` (threshold via `--threshold`).

```bash
python generate_mask.py                  # Natural Earth on ALPS, NZ, SA
python generate_mask.py --method orog    # orography threshold instead
```

## Inputs

```
data/target/<DOM>_domain/train/ESD_pseudo_reality/predictors/Static_fields.nc
data/target/<DOM>_domain/train/ESD_pseudo_reality/predictors/static.nc
```

The first file that exists is used. Path root comes from `configs/config.json`
(`groundtruth_path`).

## Outputs

- `masks/{alps,nz,sa}_landsea.nc` — `landsea` plus `orog` when available
- `figs/land_sea_mask.pdf` — quick orography preview from `generate_mask.py`
- `land_sea_mask_{ALPS,NZ,SA}.pdf` and `land_sea_mask_all.pdf` — Cartopy maps
  written in this folder by `plot_masks.py`

## Run

```bash
cd analyses/ESD/land-sea-mask
python generate_mask.py
python plot_masks.py
```

Optional:

```bash
python generate_mask.py --threshold 0 --domains ALPS NZ SA
python generate_mask.py --data-root /path/to/data/target
python plot_masks.py --domains ALPS
```
