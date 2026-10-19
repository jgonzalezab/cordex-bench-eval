#!/usr/bin/env python3
"""Build a land–sea mask for each ESD domain.

Default: a grid cell is land if its centre lies inside Natural Earth
land polygons (50 m). Orography is stored alongside for reference.
`--method orog` restores land = orog > threshold.

See README.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # land-sea-mask -> ESD -> analyses -> repo root

DOMAINS = ("ALPS", "NZ", "SA")
EXPERIMENT = "ESD_pseudo_reality"
STATIC_FILENAMES = ("Static_fields.nc", "static.nc")
FILL_THRESHOLD = 1e19

OROG_NAMES = ("orog", "orography", "elevation")
LANDFRAC_NAMES = ("sftlf", "land_area_fraction", "sftlf_fx", "lsm")


def default_data_root() -> Path:
    config_path = ROOT / "configs" / "config.json"
    with config_path.open() as fh:
        cfg = json.load(fh)
    return Path(cfg["groundtruth_path"])


def static_path(data_root: Path, domain: str) -> Path:
    base = data_root / f"{domain}_domain" / "train" / EXPERIMENT / "predictors"
    tried: list[Path] = []
    for name in STATIC_FILENAMES:
        path = base / name
        tried.append(path)
        if path.is_file():
            return path
    listed = ", ".join(str(p) for p in tried)
    raise FileNotFoundError(
        f"No static orography file for {domain}. Looked for:\n  {listed}",
    )


def _find_var(ds: xr.Dataset, names: tuple[str, ...]) -> str | None:
    lower = {name.lower(): name for name in ds.data_vars}
    for candidate in names:
        if candidate.lower() in lower:
            return lower[candidate.lower()]
    return None


def _squeeze_spatial(da: xr.DataArray) -> xr.DataArray:
    extra = [
        dim for dim in da.dims
        if dim not in {"lat", "lon", "latitude", "longitude", "y", "x"}
    ]
    if extra:
        indexers = {dim: 0 for dim in extra if da.sizes[dim] == 1}
        if indexers:
            da = da.isel(indexers)
        da = da.squeeze(drop=True)
    return da


def _mask_fill(da: xr.DataArray) -> xr.DataArray:
    if np.issubdtype(da.dtype, np.floating):
        return da.where(da < FILL_THRESHOLD)
    return da


def _land_from_fraction(da: xr.DataArray) -> tuple[xr.DataArray, str]:
    vmax = float(da.max(skipna=True))
    if vmax <= 1.5:
        threshold = 0.5
        rule = f"{da.name} > 0.5 (fraction in [0, 1])"
    else:
        threshold = 50.0
        rule = f"{da.name} > 50 (percent)"
    land = (da > threshold).astype("uint8")
    return land, rule


def _plot_coords(da: xr.DataArray) -> tuple[np.ndarray, np.ndarray]:
    lon_name = next((n for n in ("lon", "longitude") if n in da.coords), None)
    lat_name = next((n for n in ("lat", "latitude") if n in da.coords), None)
    if lon_name is not None and lat_name is not None:
        return np.asarray(da[lon_name].values), np.asarray(da[lat_name].values)
    y_name = next((n for n in ("y", "lat") if n in da.dims), da.dims[-2])
    x_name = next((n for n in ("x", "lon") if n in da.dims), da.dims[-1])
    return np.asarray(da[x_name].values), np.asarray(da[y_name].values)


def _lonlat_grids(da: xr.DataArray) -> tuple[np.ndarray, np.ndarray]:
    lon, lat = _plot_coords(da)
    if lon.ndim == 1 and lat.ndim == 1:
        lon, lat = np.meshgrid(lon, lat)
    if lon.shape != da.shape:
        raise ValueError(
            f"lon/lat shape {lon.shape} does not match field {da.shape}",
        )
    return lon, lat


def land_from_natural_earth(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Land = grid-point centre inside Natural Earth land polygons."""
    import cartopy.io.shapereader as shpreader
    from shapely.geometry import box
    from shapely.ops import unary_union

    shpfile = shpreader.natural_earth(
        resolution="50m", category="physical", name="land",
    )
    land = unary_union(list(shpreader.Reader(shpfile).geometries()))
    clip = box(
        float(np.nanmin(lon)) - 1.0,
        float(np.nanmin(lat)) - 1.0,
        float(np.nanmax(lon)) + 1.0,
        float(np.nanmax(lat)) + 1.0,
    )
    land = land.intersection(clip)
    try:
        from shapely import contains_xy
        inside = contains_xy(land, lon, lat)
    except Exception:
        from shapely.geometry import Point

        inside = np.fromiter(
            (land.contains(Point(x, y)) for x, y in zip(lon.ravel(), lat.ravel())),
            dtype=bool,
            count=lon.size,
        ).reshape(lon.shape)
    return np.asarray(inside, dtype=np.uint8)


def resolve_method(domain: str, method: str) -> str:
    if method != "auto":
        return method
    return "natural_earth"


def build_domain_mask(
    data_root: Path,
    domain: str,
    *,
    orog_threshold: float,
    method: str,
) -> xr.Dataset:
    path = static_path(data_root, domain)
    with xr.open_dataset(path) as raw:
        ds = raw.drop_vars("time_bnds", errors="ignore").load()

    orog_name = _find_var(ds, OROG_NAMES)
    frac_name = _find_var(ds, LANDFRAC_NAMES)
    if orog_name is None and frac_name is None:
        raise KeyError(
            f"{path}: no orography or land-fraction variable "
            f"(data_vars={list(ds.data_vars)})",
        )

    orog = None
    if orog_name is not None:
        orog = _mask_fill(_squeeze_spatial(ds[orog_name]))

    chosen = resolve_method(domain, method)
    if frac_name is not None and chosen != "natural_earth":
        frac = _mask_fill(_squeeze_spatial(ds[frac_name]))
        landsea, rule = _land_from_fraction(frac)
        source_var = frac_name
    elif chosen == "natural_earth":
        ref = orog if orog is not None else _squeeze_spatial(ds[frac_name])
        lon, lat = _lonlat_grids(ref)
        landsea = xr.DataArray(
            land_from_natural_earth(lon, lat),
            coords=ref.coords,
            dims=ref.dims,
        )
        rule = "Natural Earth land polygons (50m)"
        source_var = "natural_earth_land"
    else:
        assert orog is not None
        landsea = (orog > orog_threshold).astype("uint8")
        rule = f"{orog_name} > {orog_threshold:g}"
        source_var = orog_name

    n_land = int(landsea.values.sum())
    n_total = int(np.isfinite(np.asarray(landsea.values, dtype=float)).sum())
    land_frac = 100.0 * n_land / n_total if n_total else float("nan")

    landsea.name = "landsea"
    landsea.attrs = {
        "long_name": "land-sea mask",
        "flag_values": np.array([0, 1], dtype=np.uint8),
        "flag_meanings": "sea land",
        "units": "1",
        "rule": rule,
        "source_variable": source_var,
        "source_file": str(path),
        "domain": domain,
    }

    out_vars: dict[str, xr.DataArray] = {"landsea": landsea}
    if orog is not None:
        orog = orog.rename("orog")
        orog.attrs.setdefault("long_name", "surface altitude")
        out_vars["orog"] = orog

    out = xr.Dataset(out_vars)
    out.attrs = {
        "title": f"ESD land-sea mask ({domain})",
        "domain": domain,
        "rule": rule,
        "land_fraction_percent": f"{land_frac:.2f}",
        "n_land": n_land,
        "n_cells": n_total,
        "source_file": str(path),
    }
    print(
        f"{domain}: {rule}  land={n_land}/{n_total} ({land_frac:.1f}%)  "
        f"from {path.name}",
        flush=True,
    )
    return out


def plot_preview(datasets: dict[str, xr.Dataset], output_path: Path) -> None:
    n = len(datasets)
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n, 4.2), squeeze=False)
    for ax, (domain, ds) in zip(axes[0], datasets.items()):
        field = ds["orog"] if "orog" in ds else ds["landsea"].astype(float)
        lon, lat = _plot_coords(field)
        mesh = ax.pcolormesh(
            lon, lat, np.asarray(field.values),
            cmap="terrain", shading="auto",
        )
        ax.contour(
            lon, lat, np.asarray(ds["landsea"].values),
            levels=[0.5], colors="k", linewidths=0.7,
        )
        land_pct = ds.attrs.get("land_fraction_percent", "?")
        ax.set_title(f"{domain}  ({land_pct}% land)", fontsize=11)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("lon")
        ax.set_ylabel("lat")
        fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04, label="orog [m]")

    fig.suptitle("ESD land–sea mask (black contour = land edge)", fontsize=12)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {output_path}", flush=True)


def write_mask(ds: xr.Dataset, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoding = {"landsea": {"dtype": "uint8", "zlib": True}}
    if "orog" in ds:
        encoding["orog"] = {"zlib": True}
    ds.to_netcdf(path, encoding=encoding)
    print(f"Wrote {path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument(
        "--mask-dir", type=Path, default=HERE / "masks",
        help="Directory for per-domain NetCDFs (default: ./masks)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=HERE / "figs",
        help="Directory for the preview PDF (default: ./figs)",
    )
    parser.add_argument(
        "--domains", nargs="+", choices=DOMAINS, default=None,
    )
    parser.add_argument(
        "--threshold", type=float, default=0.0,
        help="Orography threshold used when sftlf is absent (default: 0)",
    )
    parser.add_argument(
        "--method",
        choices=("auto", "orog", "natural_earth"),
        default="auto",
        help="auto: Natural Earth land polygons for every domain",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = args.data_root or default_data_root()
    if not data_root.exists():
        raise FileNotFoundError(f"Data root not found: {data_root}")

    domains = tuple(args.domains) if args.domains else DOMAINS
    datasets: dict[str, xr.Dataset] = {}
    for domain in domains:
        ds = build_domain_mask(
            data_root, domain,
            orog_threshold=args.threshold,
            method=args.method,
        )
        write_mask(ds, args.mask_dir / f"{domain.lower()}_landsea.nc")
        datasets[domain] = ds

    plot_preview(datasets, args.output_dir / "land_sea_mask.pdf")
    print("Done.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
