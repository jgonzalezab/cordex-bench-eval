"""Drying / wetting sub-domains for the ESD precipitation signal.

Each domain is split by one straight line in lon/lat, which is a straight line
on the PlateCarree maps of ``cc_signal_spatial``. The side that contains
``drying_point`` is the drying sub-domain (RCM end-century mean precipitation
decreases there); the other side is the wetting sub-domain.

Endpoints were read off the hand-drawn division on the end-century RCM
Δmean pr maps (fractions of each map's lon/lat extent) and rounded to 0.25°.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import xarray as xr

SUBREGIONS = ("drying", "wetting")
SUBREGION_TITLES = {
    "drying": "Drying sub-domain",
    "wetting": "Wetting sub-domain",
}
SUBREGION_LETTERS = {"drying": "A", "wetting": "B"}


@dataclass(frozen=True)
class DividingLine:
    start: tuple[float, float]  # (lon, lat)
    end: tuple[float, float]  # (lon, lat)
    drying_point: tuple[float, float]  # (lon, lat) on the drying side
    drying_name: str
    wetting_name: str


LINES: dict[str, DividingLine] = {
    "ALPS": DividingLine(
        start=(0.25, 47.0), end=(20.5, 40.0),
        drying_point=(8.0, 38.0), drying_name="south", wetting_name="north",
    ),
    "NZ": DividingLine(
        start=(166.0, -35.75), end=(179.75, -43.0),
        drying_point=(170.0, -35.0), drying_name="north", wetting_name="south",
    ),
    "SA": DividingLine(
        start=(23.0, -34.25), end=(32.25, -22.5),
        drying_point=(21.0, -24.0), drying_name="west", wetting_name="east",
    ),
}


def _side(lon: np.ndarray, lat: np.ndarray, line: DividingLine) -> np.ndarray:
    (x0, y0), (x1, y1) = line.start, line.end
    return np.sign((x1 - x0) * (lat - y0) - (y1 - y0) * (lon - x0))


def latlon_2d(field: xr.DataArray) -> tuple[np.ndarray, np.ndarray]:
    """(lon, lat) on the field's (y, x) grid, both 2-D."""
    lon_name = next(n for n in ("lon", "longitude") if n in field.coords)
    lat_name = next(n for n in ("lat", "latitude") if n in field.coords)
    lon = np.asarray(field[lon_name].values, dtype=float)
    lat = np.asarray(field[lat_name].values, dtype=float)
    if lon.ndim == 1 and lat.ndim == 1:
        lon, lat = np.meshgrid(lon, lat)
    return lon, lat


def subregion_masks(field: xr.DataArray, domain: str) -> dict[str, np.ndarray]:
    """Boolean (y, x) masks for the drying and wetting sub-domains.

    ``field`` must be canonical (..., y, x) with lat/lon coordinates; cells on
    the line itself go to the wetting side.
    """
    line = LINES[domain]
    lon, lat = latlon_2d(field)
    side = _side(lon, lat, line)
    drying_sign = _side(
        np.asarray(line.drying_point[0]), np.asarray(line.drying_point[1]), line,
    )
    drying = side == drying_sign
    return {"drying": drying, "wetting": ~drying}


def region_mean(values: np.ndarray, mask: np.ndarray) -> float:
    """Mean of the finite values of a (y, x) field inside ``mask``."""
    vals = np.asarray(values, dtype=float)[mask]
    vals = vals[np.isfinite(vals)]
    return float(np.mean(vals)) if vals.size else float("nan")
