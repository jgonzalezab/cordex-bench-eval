# Cross-domain agreement of short-listed bias models

Tiles the models selected in [`hist_future_metrics`](../hist_future_metrics)
and colours each Perfect / Imperfect half by how many domains put that model
on the short list.

## Geometry

Four columns, grouped as Tasmax | Pr (same metrics as `hist_future_metrics`):

| Group | Column | Metric |
|-------|--------|--------|
| Tasmax [K] | Bias Mean | `mean_tasmax` |
| Tasmax [K] | Bias TXx | `txx` |
| Pr [mm/day] | Bias SDII | `sdii` |
| Pr [mm/day] | Bias Rx1day | `rx1day` |

Each column is a top-aligned stack of squares (one per unique model on that
metric's short list). Stacks can differ in length.

Every square is split on the bottom-left → top-right diagonal:

- **P** (upper-left): Perfect evaluation
- **I** (lower-right): Imperfect evaluation

Fill is a discrete **Agreement** scale: the number of domains (ALPS, NZ, SA)
in which the model appears in that setting's short list. White = 0 (selected
for the other setting, or not selected here). Models are ordered by the sum
of the two halves (P + I), then by name. Model names and tile edges follow
the ESD class colours: orange = deterministic, green = generative.

The **Agreement** legend sits in the unused space under Bias TXx (the shortest
stack), stacked tightly as: title, colour scale, P → Perfect / I → Imperfect,
then class colours. Within each variable block the two metric columns are
close; the gap between Tasmax and Pr is kept.

## Short list

The short list is **not** recomputed here. It is the cache written by
`hist_future_metrics`:

- per domain × metric × settings (`perfect` / `imperfect`)
- the 3 models at/left of the historical-Perfect 25th-percentile bias
- with the shortest vertical evaluation-setting line

## Inputs

| Source | Path |
|--------|------|
| Short-list models | [`../hist_future_metrics/cache/short_line_models.csv`](../hist_future_metrics/cache/short_line_models.csv) |

## Outputs

- `figs/agreement_biases.pdf`
- `cache/agreement_counts.csv` (per metric × model: Perfect / Imperfect domain counts)

## Run

```bash
cd analyses/ESD/figures/hist_future_metrics
python generate_figure.py --settings perfect imperfect   # writes the short list

cd ../agreement_biases
python generate_figure.py
```

Optional: `--domains ALPS NZ`, `--selection-cache`, `--output-dir`,
`--grid all|land` (land: tasmax short list from `short_line_models_land.csv`;
writes `agreement_biases_land.pdf`).
