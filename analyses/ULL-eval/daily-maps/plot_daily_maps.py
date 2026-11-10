#!/usr/bin/env python3
"""Random daily maps for the ULL-SD35 and ULL-SDXL submissions.

Each --other name is an extra column beside ground truth and the ULL
submission(s). Defaults match the DownViT maps: ALPS, Emulator_hist_future,
precipitation. Both models cover every domain and both training experiments.

Run on the cluster (opens NetCDF):

    cd /lustre/gmeteo/WORK/abadj/cordex-bench-eval/analyses/ULL-eval/daily-maps
    python plot_daily_maps.py --other ResGAN FlowMatching-v1
    python plot_daily_maps.py --model ULL_SD35 --domain NZ --training ESD_pseudo_reality --variable tasmax --other RCMGEM-mv-orog
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib import colors as mcolors

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cordex_bench_eval import (  # noqa: E402
    GroundTruthDataLoader,
    SubmissionCatalog,
    SubmissionDataLoader,
)
from cordex_bench_eval.config import load_config_file  # noqa: E402
from cordex_bench_eval.mappings import EVAL_SETTINGS  # noqa: E402

NEW_MODELS = ("ULL_SD35", "ULL_SDXL")
DOMAINS = ("ALPS_Domain", "NZ_Domain", "SA_Domain")
TRAININGS = ("Emulator_hist_future", "ESD_pseudo_reality")
VARIABLES = ("pr", "tasmax")
MEMBER_DIMS = ("member", "realization", "ensemble", "sample")
EVALUATIONS = tuple(sorted(set().union(*(EVAL_SETTINGS[name] for name in TRAININGS))))
N_LEVELS = 10
PLATE = ccrs.PlateCarree()


def _day_key(value) -> str:
    if hasattr(value, "strftime"):
        return value.strftime("%Y-%m-%d")
    return str(np.datetime_as_string(np.datetime64(value), unit="D"))


def _day_index(data_array: xr.DataArray) -> dict[str, int]:
    index: dict[str, int] = {}
    for i, value in enumerate(data_array["time"].values):
        index.setdefault(_day_key(value), i)
    return index


def _member_dim(data_array: xr.DataArray) -> str | None:
    for name in MEMBER_DIMS:
        if name in data_array.dims:
            return name
    return None


def _reduce_member(data_array: xr.DataArray, how: str, rng: np.random.Generator) -> tuple[xr.DataArray, str]:
    dim = _member_dim(data_array)
    if dim is None:
        return data_array, ""
    if how == "mean":
        return data_array.mean(dim), "ens. mean"
    if how == "random":
        idx = int(rng.integers(data_array.sizes[dim]))
    else:
        idx = int(how)
        if idx < 0 or idx >= data_array.sizes[dim]:
            raise IndexError(f"{dim} index {idx} is outside 0..{data_array.sizes[dim] - 1}.")
    return data_array.isel({dim: idx}, drop=True), f"{dim} {idx}"


def _spatial_field(data_array: xr.DataArray) -> xr.DataArray:
    data_array = data_array.squeeze(drop=True)
    if data_array.ndim != 2:
        raise ValueError(f"Expected a 2D field, got dims {data_array.dims}.")
    y_dim = next((dim for dim in data_array.dims if any(key in dim.lower() for key in ("lat", "y"))), data_array.dims[0])
    x_dim = next((dim for dim in data_array.dims if dim != y_dim), data_array.dims[1])
    return data_array.transpose(y_dim, x_dim)


def _lon_lat(data_array: xr.DataArray) -> tuple[np.ndarray, np.ndarray] | None:
    lon_name = next((name for name in ("lon", "longitude") if name in data_array.coords), None)
    lat_name = next((name for name in ("lat", "latitude") if name in data_array.coords), None)
    if lon_name is None or lat_name is None:
        return None
    return np.asarray(data_array[lon_name].values), np.asarray(data_array[lat_name].values)


def _coords_match(values: np.ndarray, lon: np.ndarray, lat: np.ndarray) -> bool:
    if lon.ndim == 2 or lat.ndim == 2:
        return values.shape == lon.shape == lat.shape
    return values.ndim == 2 and values.shape == (lat.size, lon.size)


def _nice_vmax(value: float) -> float:
    if value <= 10:
        return float(math.ceil(value))
    step = 5.0 if value <= 50 else 10.0
    return float(math.ceil(value / step) * step)


def _discrete_scale(values: np.ndarray, variable: str) -> tuple[mcolors.Colormap, mcolors.BoundaryNorm, np.ndarray, str]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise SystemExit("Selected days are entirely missing.")
    if variable == "pr":
        vmax = _nice_vmax(max(float(np.nanpercentile(finite, 99)), 1.0))
        boundaries = np.linspace(0.0, vmax, N_LEVELS + 1)
        cmap = plt.get_cmap("turbo", N_LEVELS)
        unit = "mm/day"
    else:
        low = float(np.nanpercentile(finite, 1))
        high = float(np.nanpercentile(finite, 99))
        if high <= low:
            high = low + 1.0
        boundaries = np.linspace(low, high, N_LEVELS + 1)
        cmap = plt.get_cmap("coolwarm", N_LEVELS)
        unit = "degC"
    norm = mcolors.BoundaryNorm(boundaries, ncolors=cmap.N, clip=True)
    return cmap, norm, boundaries, unit


def _to_display_units(field: xr.DataArray, variable: str) -> xr.DataArray:
    if variable != "tasmax":
        return field
    units = str(field.attrs.get("units", "")).lower()
    convert = units in {"k", "kelvin"}
    if not convert:
        sample = field.isel(time=0) if "time" in field.dims else field
        try:
            convert = float(sample.max(skipna=True).values) > 150.0
        except (TypeError, ValueError, RuntimeError):
            convert = False
    if not convert:
        return field
    out = field - 273.15
    out.attrs["units"] = "degC"
    return out


def _draw_map(ax, values: np.ndarray, lon: np.ndarray, lat: np.ndarray,
              cmap: mcolors.Colormap, norm: mcolors.BoundaryNorm):
    mesh = ax.pcolormesh(lon, lat, values, cmap=cmap, norm=norm, transform=PLATE, shading="auto")
    ax.coastlines(resolution="50m", color="black", linewidth=0.5)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, edgecolor="gray")
    ax.set_extent([float(np.nanmin(lon)), float(np.nanmax(lon)),
                   float(np.nanmin(lat)), float(np.nanmax(lat))], crs=PLATE)
    ax.set_xticks([])
    ax.set_yticks([])
    return mesh


def _load(loader: SubmissionDataLoader, gt_loader: GroundTruthDataLoader, name: str | None,
          domain: str, training: str, evaluation: str, variable: str) -> xr.DataArray:
    # Keep lat/lon. Passing variable=... drops them when they are stored as data variables.
    if name is None:
        dataset = gt_loader.load_test_target(domain=domain,
                                             training_experiment=training,
                                             evaluation_experiment=evaluation)
    else:
        dataset = loader.load_dataset(submission_name=name,
                                      domain=domain,
                                      training_experiment=training,
                                      evaluation_experiment=evaluation)
    spatial = [coord for coord in ("lat", "lon", "latitude", "longitude") if coord in dataset.data_vars]
    if spatial:
        dataset = dataset.set_coords(spatial)
    if variable not in dataset.data_vars:
        raise KeyError(f"Variable '{variable}' not found for {name or 'ground truth'}.")
    return _to_display_units(dataset[variable], variable)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--other", nargs="+", required=True,
                        help="Catalog model(s) to add as extra columns, left to right.")
    parser.add_argument("--model", nargs="+", default=list(NEW_MODELS), choices=NEW_MODELS,
                        help="ULL submission(s). Default: both.")
    parser.add_argument("--domain", default="ALPS", choices=["ALPS", "NZ", "SA", *DOMAINS])
    parser.add_argument("--training", default="Emulator_hist_future", choices=TRAININGS)
    parser.add_argument("--variable", default="pr", choices=VARIABLES)
    parser.add_argument("--evaluation", default="Perfect_cross_validation", choices=EVALUATIONS)
    parser.add_argument("--n-days", type=int, default=4)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--member", default="random",
                        help="Ensemble reduction when a member dimension exists: mean, random, or an index.")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.n_days < 1:
        raise SystemExit("--n-days must be at least 1.")

    domain = args.domain if args.domain.endswith("_Domain") else f"{args.domain}_Domain"
    if args.evaluation not in EVAL_SETTINGS[args.training]:
        valid = ", ".join(sorted(EVAL_SETTINGS[args.training]))
        raise SystemExit(f"{args.evaluation} is not an evaluation of {args.training}. Choose from: {valid}")

    config = load_config_file(ROOT / "configs" / "config.json")
    catalog = SubmissionCatalog(config.catalog_path)
    names = list(dict.fromkeys([*args.model, *args.other]))
    missing = [name for name in names if catalog.get(name) is None]
    if missing:
        raise SystemExit(f"Not in catalog: {', '.join(missing)}")

    loader = SubmissionDataLoader(catalog)
    gt_loader = GroundTruthDataLoader(config.groundtruth_path)
    columns: list[tuple[str, xr.DataArray]] = [
        ("Truth", _load(loader, gt_loader, None, domain, args.training, args.evaluation, args.variable))
    ]
    for name in names:
        columns.append((name, _load(loader, gt_loader, name, domain, args.training, args.evaluation, args.variable)))

    day_maps = [_day_index(field) for _, field in columns]
    common = sorted(set.intersection(*(set(mapping) for mapping in day_maps)))
    if not common:
        raise SystemExit("No overlapping days across truth and the selected models.")

    rng = np.random.default_rng(args.seed)
    n_days = min(args.n_days, len(common))
    chosen = sorted(rng.choice(common, size=n_days, replace=False).tolist())

    reduced: list[tuple[str, xr.DataArray]] = []
    for label, field in columns:
        field, note = _reduce_member(field, args.member, rng)
        if note:
            label = f"{label}\n({note})"
        reduced.append((label, field))
    day_maps = [_day_index(field) for _, field in reduced]

    panels: list[list[xr.DataArray]] = []
    for day in chosen:
        row = []
        for (_, field), mapping in zip(reduced, day_maps):
            row.append(_spatial_field(field.isel(time=mapping[day]).load()))
        panels.append(row)

    reference = next((coords for row in panels for field in row if (coords := _lon_lat(field)) is not None), None)
    if reference is None:
        raise SystemExit("None of the loaded fields have lat/lon coordinates, so coastlines cannot be drawn.")
    lon, lat = reference

    n_cols = len(reduced)
    fig, axes = plt.subplots(n_days, n_cols, figsize=(3.4 * n_cols, 3.2 * n_days),
                             subplot_kw={"projection": PLATE}, squeeze=False, constrained_layout=True)
    for row, day in enumerate(chosen):
        values = []
        for field in panels[row]:
            array = np.asarray(field.values)
            if not _coords_match(array, lon, lat):
                raise SystemExit(f"{day}: field shape {array.shape} does not match the lat/lon grid {lat.shape} / {lon.shape}.")
            values.append(array)
        cmap, norm, boundaries, unit = _discrete_scale(
            np.concatenate([array.ravel() for array in values]), args.variable)
        mesh = None
        for col, (label, _) in enumerate(reduced):
            ax = axes[row, col]
            mesh = _draw_map(ax, values[col], lon, lat, cmap, norm)
            if row == 0:
                ax.set_title(label, fontsize=10)
            if col == 0:
                ax.text(-0.08, 0.5, day, transform=ax.transAxes, rotation=90,
                        va="center", ha="right", fontsize=9, clip_on=False)
        colorbar = fig.colorbar(mesh, ax=axes[row, :].tolist(), ticks=boundaries, fraction=0.046, pad=0.02)
        colorbar.ax.set_yticklabels([f"{tick:g}" for tick in boundaries])
        colorbar.set_label(unit)

    fig.suptitle(f"{domain.split('_')[0]}  {args.variable}  {args.training}  {args.evaluation}", fontsize=12)
    output = args.output
    if output is None:
        tag = "_".join([
            domain.split("_")[0],
            args.variable,
            args.training,
            "-".join(args.model) + "_vs_" + "-".join(args.other),
            args.evaluation,
        ])
        output = HERE / "figs" / f"{tag}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {output}")
    print("Days: " + ", ".join(chosen))


if __name__ == "__main__":
    main()
