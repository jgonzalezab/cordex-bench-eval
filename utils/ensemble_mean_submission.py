#!/usr/bin/env python3
"""Replace ensemble members with their mean.

Reads every NetCDF under the source submission and writes the same relative
path under the destination. Variables that have a member dimension are
averaged over it. The member dimension is removed. Other variables and
coordinates are copied unchanged.

Run on the cluster (opens NetCDF):

    cd /lustre/gmeteo/WORK/abadj/cordex-bench-eval
    python utils/ensemble_mean_submission.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "data" / "staging" / "ViT-CRPS-Carlota"
DEFAULT_DEST = ROOT / "data" / "staging" / "ViT-CRPS-mean-Carlota"
MEMBER_DIMS = ("member", "members", "realization", "ensemble", "sample")
TIME_CHUNK = 64


def _member_dim(dataset: xr.Dataset) -> str:
    for name in MEMBER_DIMS:
        if name in dataset.dims:
            return name
    raise ValueError(
        "No member dimension found. Looked for: " + ", ".join(MEMBER_DIMS) + "."
    )


def _mean_over_member(data_array: xr.DataArray, member_dim: str) -> xr.DataArray:
    """Average members in time blocks so the whole series is not loaded at once."""
    if "time" not in data_array.dims:
        reduced = data_array.mean(member_dim, keep_attrs=True)
        reduced.attrs = dict(data_array.attrs)
        return reduced

    pieces = []
    n_time = int(data_array.sizes["time"])
    for start in range(0, n_time, TIME_CHUNK):
        chunk = data_array.isel(time=slice(start, start + TIME_CHUNK))
        pieces.append(chunk.mean(member_dim, keep_attrs=True).load())
    reduced = xr.concat(pieces, dim="time")
    reduced.attrs = dict(data_array.attrs)
    return reduced


def _encoding(source: xr.Dataset, output: xr.Dataset) -> dict:
    encoding = {}
    for name in output.data_vars:
        if name not in source:
            continue
        original = source[name].encoding
        kept = {
            key: original[key]
            for key in ("zlib", "complevel", "shuffle", "dtype", "_FillValue")
            if key in original
        }
        if kept:
            encoding[name] = kept
    return encoding


def ensemble_mean(dataset: xr.Dataset) -> tuple[xr.Dataset, str, int]:
    member_dim = _member_dim(dataset)
    n_members = int(dataset.sizes[member_dim])
    data_vars = {}
    for name, data_array in dataset.data_vars.items():
        if member_dim in data_array.dims:
            data_vars[name] = _mean_over_member(data_array, member_dim)
        else:
            data_vars[name] = data_array.load()
    coords = {
        name: coord
        for name, coord in dataset.coords.items()
        if name != member_dim and member_dim not in coord.dims
    }
    reduced = xr.Dataset(data_vars, coords=coords, attrs=dict(dataset.attrs))
    reduced.attrs["ensemble_reduction"] = f"mean over {member_dim} ({n_members})"
    return reduced, member_dim, n_members


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    source = args.source.expanduser().resolve()
    dest = args.dest.expanduser().resolve()
    if not source.is_dir():
        raise SystemExit(f"Source submission not found: {source}")
    if source == dest:
        raise SystemExit("Source and destination must be different directories.")

    files = sorted(source.rglob("*.nc"))
    if not files:
        raise SystemExit(f"No NetCDF files under {source}")

    for path in files:
        relative = path.relative_to(source)
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with xr.open_dataset(path) as dataset:
            reduced, member_dim, n_members = ensemble_mean(dataset)
            encoding = _encoding(dataset, reduced)
        reduced.to_netcdf(target, encoding=encoding or None)
        reduced.close()
        print(f"{relative}: mean of {n_members} {member_dim} -> {target}")

    print(f"Wrote {len(files)} file(s) under {dest}")


if __name__ == "__main__":
    main()
