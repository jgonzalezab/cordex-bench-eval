#!/usr/bin/env python3
"""
Stationarity of the predictor–predictand link in the RCM.

Per-grid-point model from the benchmark predictors to daily tasmax/pr, trained
on 1961–1980 (perfect: coarsened RCM; imperfect: GCM, with a historical
fallback if 1961–1980 GCM predictors are absent). The historically trained
map is applied to historical and future predictors to get an oracle
climate-change signal. The same model is refit on the end-century period to
test intercept stationarity.

tasmax is always a ridge regression. Precipitation is a ridge regression by
default, or a Bernoulli–Gamma GLM (``--pr-model glm``). ``--n-neighbours 4``
replaces the single co-located/interpolated predictor value with the four
nearest predictor-grid points. ``--apply-perfect-model`` recomputes the
imperfect climate-change signals with the perfect-predictor training fit,
without refitting. See METHODS.md and README.md.

Figure A duplicates cc_signal with the oracle as an extra marker.
Figure B shows end-century vs train intercepts.

Does not open contributed model predictions; model dots come from the shared
area-mean cache.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.patches import Patch

# ---------------------------------------------------------------------------
# Project / shared cache imports
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
SHARED_CACHE = HERE.parents[1] / "cache"  # analyses/ESD/cache
ROOT = HERE.parents[3]  # cordex-bench-eval repo root
LOCAL_CACHE = HERE / "cache"

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SHARED_CACHE))
sys.path.insert(0, str(HERE))

import cc_lib as cc  # noqa: E402
import pr_glm  # noqa: E402
from cordex_bench_eval.mappings import GCM_TRAIN, PERIOD_DATES, TRAIN_PERIODS  # noqa: E402

DOMAINS = cc.DOMAINS
FUTURE_PERIODS = cc.FUTURE_PERIODS
CONDITIONS = cc.CONDITIONS
METRICS = cc.METRICS
MetricSpec = cc.MetricSpec
EXPERIMENT = cc.EXPERIMENT
APPLY_PERIODS = ("historical",) + FUTURE_PERIODS
TARGET_VARS = ("tasmax", "pr")
FIT_LABELS = ("train", "end_century")

COLOR_GEN = "#1b7837"
COLOR_DET = "#d95f0e"
COLOR_REF = "#111111"
COLOR_ORACLE = "#6a3d9a"
COLOR_PERFECT = "#2166ac"
COLOR_IMPERFECT = "#e66101"

X_POSITIONS = {
    ("mid_century", "perfect"): 0.0,
    ("mid_century", "imperfect"): 1.0,
    ("end_century", "perfect"): 3.0,
    ("end_century", "imperfect"): 4.0,
}
PERIOD_X_SPAN = {
    "mid_century": (-0.45, 1.45),
    "end_century": (2.55, 4.45),
}

FILL_THRESHOLD = 1e19
MISSING_FRAC = 0.01
LAMBDA_SCALE = 1e-3
CHUNK = 20
CHUNK_NN4 = 8
MIN_SAMPLES_PAD = 2
GLM_SIM_SEED = 0
EARTH_RADIUS_KM = 6371.0
HUMIDITY_CHOICES = ("q", "rh")

# Predictor options, set once by configure_predictors(). Module-level so that
# the sub-domain figure, which reuses _open_predictors/predict_fields, builds
# predictors the same way as the fit it applies.
HUMIDITY = "q"
STANDARDISE_RIDGE = False

CACHE_ORACLE = "oracle_signals.csv"
CACHE_ORACLE_LAND = "oracle_signals_land.csv"
CACHE_META = "oracle_meta.csv"
ORACLE_FIELDS = ("domain", "metric", "period", "condition", "signal")
META_FIELDS = (
    "domain", "condition", "train_source", "n_predictors", "predictors",
    "pr_model", "n_neighbours", "glm_simulate", "humidity", "ridge_standardised",
)

SPATIAL_DIM_PAIRS = (
    ("y", "x"),
    ("rlat", "rlon"),
    ("lat", "lon"),
    ("latitude", "longitude"),
)
GEO_LAT_NAMES = ("lat", "latitude")
GEO_LON_NAMES = ("lon", "longitude")


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
def training_target_path(data_root: Path, mlbenchmark_root: Path, domain: str) -> Path:
    gcm = GCM_TRAIN[domain]
    train_tag = TRAIN_PERIODS[EXPERIMENT]
    candidates = (
        data_root / f"{domain}_domain/train/{EXPERIMENT}/target" / f"pr_tasmax_{gcm}_{train_tag}.nc",
        mlbenchmark_root / "data" / domain / f"{domain}_domain/train/{EXPERIMENT}/target"
        / f"pr_tasmax_{gcm}_{train_tag}.nc",
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Training target not found. Tried:\n  " + "\n  ".join(str(p) for p in candidates)
    )


def _train_predictor_candidates(
    data_root: Path, mlbenchmark_root: Path, domain: str, condition: str,
) -> list[Path]:
    gcm = GCM_TRAIN[domain]
    train_tag = TRAIN_PERIODS[EXPERIMENT]
    bases = (
        data_root / f"{domain}_domain",
        mlbenchmark_root / "data" / domain / f"{domain}_domain",
    )
    paths: list[Path] = []
    for base in bases:
        pred_dir = base / "train" / EXPERIMENT / "predictors"
        if condition == "perfect":
            paths.append(pred_dir / f"{gcm}_{train_tag}.nc")
        else:
            paths.append(pred_dir / "imperfect" / f"{gcm}_{train_tag}.nc")
    return paths


def test_predictor_path(data_root: Path, domain: str, period: str, condition: str) -> Path:
    gcm = GCM_TRAIN[domain]
    dates = PERIOD_DATES[period]
    return (
        data_root / f"{domain}_domain/test/{period}/predictors/{condition}"
        / f"{gcm}_{dates}.nc"
    )


def resolve_train_predictors(
    data_root: Path,
    mlbenchmark_root: Path,
    domain: str,
    condition: str,
) -> tuple[Path, Path, str]:
    """Return (predictor_path, target_path, train_source)."""
    target = training_target_path(data_root, mlbenchmark_root, domain)
    for path in _train_predictor_candidates(data_root, mlbenchmark_root, domain, condition):
        if path.is_file():
            return path, target, "train_1961-1980"
    if condition == "perfect":
        tried = _train_predictor_candidates(data_root, mlbenchmark_root, domain, condition)
        raise FileNotFoundError(
            f"Perfect train predictors not found for {domain}. Tried:\n  "
            + "\n  ".join(str(p) for p in tried)
        )
    hist_pred = test_predictor_path(data_root, domain, "historical", "imperfect")
    hist_tgt = cc.truth_path(data_root, domain, "historical")
    if not hist_pred.is_file():
        raise FileNotFoundError(
            f"Imperfect train predictors missing for {domain} "
            f"(no 1961–1980 GCM file and no {hist_pred})"
        )
    if not hist_tgt.is_file():
        raise FileNotFoundError(f"Historical target not found: {hist_tgt}")
    return hist_pred, hist_tgt, "historical_imperfect_1981-2000"


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------
def _spatial_dims(obj: xr.Dataset | xr.DataArray) -> tuple[str, str]:
    """Return dimension names, not 2-D lat/lon coordinate names."""
    dims = set(obj.dims)
    for y_name, x_name in SPATIAL_DIM_PAIRS:
        if y_name in dims and x_name in dims:
            return y_name, x_name
    raise ValueError(f"Cannot infer spatial dims from {tuple(obj.dims)}")


def _coord_name(obj: xr.Dataset | xr.DataArray, candidates: tuple[str, ...]) -> str | None:
    for name in candidates:
        if name in obj.coords or name in obj.dims:
            return name
    return None


def _geo_arrays(
    obj: xr.Dataset | xr.DataArray,
) -> tuple[xr.DataArray | None, xr.DataArray | None]:
    lat_name = _coord_name(obj, GEO_LAT_NAMES)
    lon_name = _coord_name(obj, GEO_LON_NAMES)
    if lat_name is None or lon_name is None:
        return None, None
    return obj[lat_name], obj[lon_name]


def _attach_target_geo(pred_ds: xr.Dataset, target: xr.DataArray) -> xr.Dataset:
    assign: dict[str, xr.DataArray] = {}
    t_y, t_x = _spatial_dims(target)
    for name in (*GEO_LAT_NAMES, *GEO_LON_NAMES, t_y, t_x):
        if name in target.coords:
            assign[name] = target.coords[name]
    if not assign:
        return pred_ds
    return pred_ds.assign_coords(assign)


def configure_predictors(humidity: str = "q", standardise_ridge: bool = False) -> None:
    """Humidity variable (q, or rh derived from q and t) and ridge scaling."""
    global HUMIDITY, STANDARDISE_RIDGE
    if humidity not in HUMIDITY_CHOICES:
        raise ValueError(f"humidity must be one of {HUMIDITY_CHOICES}, got {humidity!r}")
    HUMIDITY = humidity
    STANDARDISE_RIDGE = bool(standardise_ridge)


def relative_humidity(q: xr.DataArray, t: xr.DataArray, p_hpa: float) -> xr.DataArray:
    """RH (fraction) from specific humidity (kg/kg) and temperature (K), Bolton (1980)."""
    p = p_hpa * 100.0
    e = q * p / (0.622 + 0.378 * q)
    es = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    return (e / es).astype(np.float32)


def _humidity_name(name: str) -> str:
    """``q_<level>`` becomes ``rh_<level>`` when HUMIDITY is rh."""
    if HUMIDITY == "rh" and name.startswith("q_") and name[2:].isdigit():
        return f"rh_{name[2:]}"
    return name


def humidity_to_rh(ds: xr.Dataset) -> xr.Dataset:
    """Replace each ``q_<level>`` by ``rh_<level>``, keeping the variable order."""
    out: dict[str, xr.DataArray] = {}
    for name, da in ds.data_vars.items():
        new = _humidity_name(name)
        if new == name:
            out[name] = da
            continue
        level = name[2:]
        if f"t_{level}" not in ds:
            raise KeyError(f"RH at {level} hPa needs t_{level}")
        out[new] = relative_humidity(da, ds[f"t_{level}"], float(level))
        out[new].attrs = {"units": "1", "long_name": f"relative humidity at {level} hPa"}
    return xr.Dataset(out, coords=ds.coords, attrs=ds.attrs)


def load_predictor(path: Path) -> xr.Dataset:
    ds = xr.open_dataset(path)
    ds = ds.drop_vars("time_bnds", errors="ignore")
    for var in list(ds.data_vars):
        da = ds[var]
        if np.issubdtype(da.dtype, np.floating):
            ds[var] = da.where(da < FILL_THRESHOLD)
    if HUMIDITY == "rh":
        ds = humidity_to_rh(ds)
    return ds


def open_target(path: Path, variable: str, domain: str) -> xr.DataArray:
    with xr.open_dataset(path) as ds:
        da = ds[variable].load()
    return cc._normalise_units(da, variable, domain=domain, is_truth=True)


def select_predictor_vars(ds: xr.Dataset, y_dim: str, x_dim: str) -> tuple[str, ...]:
    names: list[str] = []
    expected = {"time", y_dim, x_dim}
    for name, da in ds.data_vars.items():
        if name == "time_bnds":
            continue
        if "time" not in da.dims:
            continue
        if set(da.dims) != expected:
            extra = set(da.dims) - expected
            if extra:
                continue
        if not np.issubdtype(da.dtype, np.floating):
            continue
        frac = float(np.asarray(da.isnull().mean()))
        if frac > MISSING_FRAC:
            print(f"    drop {name}: missing {frac:.1%}", flush=True)
            continue
        names.append(name)
    return tuple(names)


def list_predictor_var_names(path: Path) -> tuple[str, ...]:
    with xr.open_dataset(path) as ds:
        names: list[str] = []
        for name, da in ds.data_vars.items():
            if name == "time_bnds":
                continue
            if "time" not in da.dims:
                continue
            if not np.issubdtype(da.dtype, np.floating):
                continue
            names.append(_humidity_name(name))
        return tuple(names)


def regrid_predictors(pred_ds: xr.Dataset, target: xr.DataArray) -> xr.Dataset:
    """Put predictors on the target grid.

    RCM targets often have 2-D lat/lon on (y, x). Predictors typically have
    1-D lat/lon dimensions. Same-shaped arrays are treated as the same grid
    (rename dims); otherwise interpolate onto the target lat/lon.
    """
    p_y, p_x = _spatial_dims(pred_ds)
    t_y, t_x = _spatial_dims(target)
    same_size = (
        int(pred_ds.sizes[p_y]) == int(target.sizes[t_y])
        and int(pred_ds.sizes[p_x]) == int(target.sizes[t_x])
    )
    if same_size:
        if (p_y, p_x) != (t_y, t_x):
            pred_ds = pred_ds.rename({p_y: t_y, p_x: t_x})
        return _attach_target_geo(pred_ds, target)

    src_lat = _coord_name(pred_ds, GEO_LAT_NAMES)
    src_lon = _coord_name(pred_ds, GEO_LON_NAMES)
    tgt_lat, tgt_lon = _geo_arrays(target)
    if (
        src_lat is None
        or src_lon is None
        or tgt_lat is None
        or tgt_lon is None
        or src_lat not in pred_ds.dims
        or src_lon not in pred_ds.dims
        or np.ndim(pred_ds[src_lat].values) != 1
        or np.ndim(pred_ds[src_lon].values) != 1
    ):
        raise ValueError(
            "Cannot interpolate predictors onto the target grid: "
            f"predictor dims {tuple(pred_ds.dims)} sizes "
            f"{p_y}={pred_ds.sizes[p_y]}, {p_x}={pred_ds.sizes[p_x]}; "
            f"target dims {tuple(target.dims)} sizes "
            f"{t_y}={target.sizes[t_y]}, {t_x}={target.sizes[t_x]}"
        )
    print(
        f"    interpolating predictors ({p_y}={pred_ds.sizes[p_y]}, "
        f"{p_x}={pred_ds.sizes[p_x]}) → target "
        f"({t_y}={target.sizes[t_y]}, {t_x}={target.sizes[t_x]})",
        flush=True,
    )
    out = pred_ds.interp({src_lat: tgt_lat, src_lon: tgt_lon})
    return _attach_target_geo(out, target)


def _time_keys(da: xr.DataArray | xr.Dataset) -> np.ndarray:
    values = da["time"].values
    keys = []
    for item in values:
        text = str(item)
        keys.append(text[:10] if len(text) >= 10 else text)
    return np.asarray(keys)


def align_time(pred_ds: xr.Dataset, target: xr.DataArray) -> tuple[xr.Dataset, xr.DataArray]:
    try:
        exclude = list(_spatial_dims(target))
        pred_al, tgt_al = xr.align(pred_ds, target, join="inner", exclude=exclude)
        if pred_al.sizes.get("time", 0) > 0:
            return pred_al, tgt_al
    except (ValueError, TypeError, KeyError):
        pass
    pred_keys = _time_keys(pred_ds)
    tgt_keys = _time_keys(target)
    common = np.intersect1d(pred_keys, tgt_keys, assume_unique=False)
    if common.size == 0:
        raise ValueError("No overlapping dates between predictors and target")
    pred_mask = np.isin(pred_keys, common)
    tgt_mask = np.isin(tgt_keys, common)
    pred_idx = np.where(pred_mask)[0]
    tgt_idx = np.where(tgt_mask)[0]
    # Keep dates that exist on both, in predictor order.
    order = {k: i for i, k in enumerate(pred_keys[pred_idx])}
    tgt_sel = [i for i in tgt_idx if tgt_keys[i] in order]
    tgt_sel.sort(key=lambda i: order[tgt_keys[i]])
    pred_sel = [i for i in pred_idx if pred_keys[i] in {tgt_keys[j] for j in tgt_sel}]
    pred_sel.sort(key=lambda i: order[pred_keys[i]])
    return pred_ds.isel(time=pred_sel), target.isel(time=tgt_sel)


def _da_like(values: np.ndarray, time: xr.DataArray, spatial: xr.DataArray) -> xr.DataArray:
    y_dim, x_dim = _spatial_dims(spatial)
    coords: dict[str, object] = {"time": time}
    for name in (y_dim, x_dim, *GEO_LAT_NAMES, *GEO_LON_NAMES):
        if name in spatial.coords:
            coords[name] = spatial[name]
    return xr.DataArray(values, dims=("time", y_dim, x_dim), coords=coords)


# ---------------------------------------------------------------------------
# Ridge
# ---------------------------------------------------------------------------
def fit_ridge_batch(
    x: np.ndarray,
    y: np.ndarray,
    lambda_scale: float | None = None,
    n_jobs: int = 1,
    standardise: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """x: (T, L, P), y: (T, L) → intercept (L,), beta (L, P).

    The default call (``lambda_scale is None``, ``n_jobs=1``) is the historical
    ridge: predictors are centred but not scaled, and the penalty is
    ``LAMBDA_SCALE`` times the mean diagonal of the centred Gram matrix.
    With ``standardise`` each column is also divided by its training standard
    deviation (penalty ``LAMBDA_SCALE * n``, as in the GLM), and the
    coefficients are mapped back to the original units.
    """
    _, n_loc, n_pred = x.shape
    intercept = np.full(n_loc, np.nan, dtype=np.float64)
    beta = np.full((n_loc, n_pred), np.nan, dtype=np.float64)
    min_samples = n_pred + MIN_SAMPLES_PAD
    eye = np.arange(n_pred)
    scale = LAMBDA_SCALE if lambda_scale is None else float(lambda_scale)

    def solve_loc(loc: int) -> tuple[float, np.ndarray]:
        xi = np.asarray(x[:, loc, :], dtype=np.float64)
        yi = np.asarray(y[:, loc], dtype=np.float64)
        missing = np.nan
        coef = np.full(n_pred, np.nan, dtype=np.float64)
        ok = np.isfinite(yi) & np.all(np.isfinite(xi), axis=1)
        if int(ok.sum()) < min_samples:
            return missing, coef
        xv = xi[ok]
        yv = yi[ok]
        x_mean = xv.mean(axis=0)
        y_mean = float(yv.mean())
        xc = xv - x_mean
        yc = yv - y_mean
        sd = None
        if standardise:
            sd = xc.std(axis=0)
            sd = np.where(sd > 0, sd, 1.0)
            xc = xc / sd
        gram = xc.T @ xc
        diag_mean = float(np.mean(np.diag(gram)))
        lam = scale * diag_mean if np.isfinite(diag_mean) and diag_mean > 0 else scale
        gram[eye, eye] += lam
        rhs = xc.T @ yc
        try:
            solved = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            solved, *_ = np.linalg.lstsq(gram, rhs, rcond=None)
        if sd is not None:
            solved = solved / sd
        return y_mean - x_mean @ solved, solved

    if n_jobs <= 1 or n_loc <= 1:
        for loc in range(n_loc):
            intercept[loc], beta[loc] = solve_loc(loc)
    else:
        workers = min(int(n_jobs), n_loc)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for loc, (icept, coef) in enumerate(pool.map(solve_loc, range(n_loc))):
                intercept[loc] = icept
                beta[loc] = coef
    return intercept, beta


def _ridge_relative_change(x: np.ndarray, y: np.ndarray, factor: float = 10.0) -> float:
    """Relative slope change when the ridge penalty is multiplied by ``factor``."""
    _, base = fit_ridge_batch(x, y, lambda_scale=LAMBDA_SCALE)
    _, alt = fit_ridge_batch(x, y, lambda_scale=LAMBDA_SCALE * factor)
    mask = np.isfinite(base) & np.isfinite(alt)
    if not np.any(mask):
        return float("nan")
    denom = float(np.linalg.norm(base[mask]))
    if denom == 0.0:
        return float("nan")
    return float(np.linalg.norm(base[mask] - alt[mask]) / denom)


def predict_batch(
    x: np.ndarray,
    intercept: np.ndarray,
    beta: np.ndarray,
    *,
    clip_min: float | None,
) -> np.ndarray:
    yhat = intercept + np.einsum("tlp,lp->tl", x, beta, optimize=True)
    bad = ~np.all(np.isfinite(x), axis=2)
    yhat = np.where(bad, np.nan, yhat)
    if clip_min is not None:
        yhat = np.where(np.isfinite(yhat), np.maximum(yhat, clip_min), yhat)
    return yhat


def _spatial_slices(n_y: int, n_x: int, chunk: int = CHUNK) -> list[tuple[slice, slice]]:
    out: list[tuple[slice, slice]] = []
    for i0 in range(0, n_y, chunk):
        for j0 in range(0, n_x, chunk):
            out.append((slice(i0, min(i0 + chunk, n_y)), slice(j0, min(j0 + chunk, n_x))))
    return out


def extract_X(
    pred_ds: xr.Dataset,
    var_names: tuple[str, ...],
    y_dim: str,
    x_dim: str,
    ysl: slice,
    xsl: slice,
) -> np.ndarray:
    parts = []
    for name in var_names:
        da = pred_ds[name].isel({y_dim: ysl, x_dim: xsl})
        da = da.transpose("time", y_dim, x_dim)
        parts.append(np.asarray(da.values, dtype=np.float32))
    return np.stack(parts, axis=-1)


def chunk_size_for(n_neighbours: int) -> int:
    return CHUNK_NN4 if int(n_neighbours) == 4 else CHUNK


def coef_variables(pr_model: str) -> tuple[str, ...]:
    if pr_model == "glm":
        return ("tasmax", "pr_occ", "pr_amt")
    return TARGET_VARS


def neighbour_feature_names(var_names: tuple[str, ...], n_neighbours: int) -> tuple[str, ...]:
    if int(n_neighbours) == 1:
        return var_names
    return tuple(
        f"{name}@{rank}"
        for name in var_names
        for rank in range(1, int(n_neighbours) + 1)
    )


def variant_suffix(
    pr_model: str,
    n_neighbours: int,
    simulate: bool,
    *,
    humidity: str = "q",
    standardise_ridge: bool = False,
) -> str:
    """Filename suffix. Empty for the historical linear, one-neighbour oracle."""
    parts: list[str] = []
    if pr_model == "glm":
        parts.append("glm")
    if int(n_neighbours) == 4:
        parts.append("nn4")
    if simulate:
        parts.append("sim")
    if humidity == "rh":
        parts.append("rh")
    if standardise_ridge:
        parts.append("std")
    return "_".join(parts)


def oracle_legend_label(
    pr_model: str,
    n_neighbours: int,
    simulate: bool,
    *,
    humidity: str = "q",
    standardise_ridge: bool = False,
) -> str:
    extras: list[str] = []
    if int(n_neighbours) == 4:
        extras.append("4 NN")
    if pr_model == "glm":
        label = "GLM (Bernoulli-Gamma)"
        if simulate:
            extras.append("stochastic")
        if humidity == "rh":
            extras.append("RH")
        if extras:
            label = f"{label}, {', '.join(extras)}"
        return label
    if humidity == "rh":
        extras.append("RH")
    # standardise_ridge stays out of the label (it is a fitting detail, kept in the suffix).
    if extras:
        return f"Linear model ({', '.join(extras)})"
    return "Linear model"


def _latlon_grid(obj: xr.Dataset | xr.DataArray) -> tuple[np.ndarray, np.ndarray]:
    """Latitude and longitude on the object's spatial grid, both shaped (y, x)."""
    y_dim, x_dim = _spatial_dims(obj)
    lat_name = _coord_name(obj, GEO_LAT_NAMES)
    lon_name = _coord_name(obj, GEO_LON_NAMES)
    if lat_name is None or lon_name is None:
        raise ValueError(f"No lat/lon coordinates on dims {tuple(obj.dims)}")
    lat = obj[lat_name]
    lon = obj[lon_name]
    if lat.ndim == 2 and lon.ndim == 2:
        if y_dim not in lat.dims or x_dim not in lat.dims:
            raise ValueError(
                f"2-D lat dims {lat.dims} do not match spatial dims {(y_dim, x_dim)}",
            )
        lat = lat.transpose(y_dim, x_dim)
        lon = lon.transpose(y_dim, x_dim)
        return (
            np.asarray(lat.values, dtype=np.float64),
            np.asarray(lon.values, dtype=np.float64),
        )
    if lat.ndim == 1 and lon.ndim == 1:
        lat_v = np.asarray(lat.values, dtype=np.float64)
        lon_v = np.asarray(lon.values, dtype=np.float64)
        if lat.dims == (y_dim,) and lon.dims == (x_dim,):
            return np.meshgrid(lat_v, lon_v, indexing="ij")
        if y_dim in GEO_LAT_NAMES and x_dim in GEO_LON_NAMES:
            return np.meshgrid(
                np.asarray(obj[y_dim].values, dtype=np.float64),
                np.asarray(obj[x_dim].values, dtype=np.float64),
                indexing="ij",
            )
    raise ValueError(
        f"Cannot build a lat/lon grid from lat dims {lat.dims} and lon dims {lon.dims}",
    )


def _same_latlon(a_lat: np.ndarray, a_lon: np.ndarray, b_lat: np.ndarray, b_lon: np.ndarray) -> bool:
    if a_lat.shape != b_lat.shape or a_lon.shape != b_lon.shape:
        return False
    return bool(
        np.allclose(a_lat, b_lat, equal_nan=True) and np.allclose(a_lon, b_lon, equal_nan=True),
    )


def _predictor_latlon(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with xr.open_dataset(path) as ds:
        return _latlon_grid(ds)


def nearest_predictor_indices(
    pred_lat: np.ndarray,
    pred_lon: np.ndarray,
    tgt_lat: np.ndarray,
    tgt_lon: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Indices of the ``k`` nearest predictor nodes for every target cell.

    Returns ``iy``, ``ix`` and chord distance in km, each shaped ``(*target, k)``.
    Neighbours are ordered by distance, then by flat predictor index. Cells with
    no finite target coordinate get ``iy = ix = -1``.
    """
    try:
        from scipy.spatial import cKDTree
    except ImportError as exc:
        raise ImportError(
            "scipy is required for --n-neighbours 4 (scipy.spatial.cKDTree).",
        ) from exc

    def xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        lat_r = np.deg2rad(lat.astype(np.float64, copy=False))
        lon_r = np.deg2rad(lon.astype(np.float64, copy=False))
        cos_lat = np.cos(lat_r)
        return np.column_stack([
            (cos_lat * np.cos(lon_r)).ravel(),
            (cos_lat * np.sin(lon_r)).ravel(),
            np.sin(lat_r).ravel(),
        ])

    src = xyz(pred_lat, pred_lon)
    src_ok = np.isfinite(src).all(axis=1)
    if int(src_ok.sum()) < k:
        raise ValueError(f"Need at least {k} finite predictor nodes, found {int(src_ok.sum())}")
    tree = cKDTree(src[src_ok])
    tgt = xyz(tgt_lat, tgt_lon)
    tgt_ok = np.isfinite(tgt).all(axis=1)
    n_tgt = tgt.shape[0]
    flat = np.full((n_tgt, k), -1, dtype=np.int64)
    dist = np.full((n_tgt, k), np.inf, dtype=np.float64)
    if np.any(tgt_ok):
        dist_q, idx_q = tree.query(tgt[tgt_ok], k=k)
        dist_q = np.reshape(np.asarray(dist_q, dtype=np.float64), (-1, k))
        idx_q = np.reshape(np.asarray(idx_q, dtype=np.int64), (-1, k))
        valid_idx = np.flatnonzero(src_ok)
        flat[tgt_ok] = valid_idx[idx_q]
        dist[tgt_ok] = dist_q
        for row in np.flatnonzero(tgt_ok):
            # Round only the sort key so nodes at the same geographic distance
            # break ties by flat index rather than by floating-point noise.
            order = np.lexsort((flat[row], np.round(dist[row], decimals=8)))
            flat[row] = flat[row, order]
            dist[row] = dist[row, order]
    n_x = int(pred_lat.shape[1])
    safe = np.where(flat >= 0, flat, 0)
    iy, ix = np.divmod(safe, n_x)
    invalid = flat < 0
    iy = np.where(invalid, -1, iy)
    ix = np.where(invalid, -1, ix)
    chord = 2.0 * np.arcsin(np.clip(dist / 2.0, 0.0, 1.0)) * EARTH_RADIUS_KM
    shape = tgt_lat.shape + (k,)
    return (
        iy.reshape(shape).astype(np.int32, copy=False),
        ix.reshape(shape).astype(np.int32, copy=False),
        chord.reshape(shape),
    )


def gather_neighbours(
    pred_ds: xr.Dataset,
    var_names: tuple[str, ...],
    iy: np.ndarray,
    ix: np.ndarray,
    ysl: slice,
    xsl: slice,
) -> np.ndarray:
    """Predictor values at neighbour nodes, shaped (T, cy, cx, P * K).

    Column order is variable-major, then neighbour rank (nearest first):
    ``var0@1, var0@2, ..., var1@1, ...``.
    """
    sub_iy = iy[ysl, xsl]
    sub_ix = ix[ysl, xsl]
    cy, cx, k = sub_iy.shape
    y_dim, x_dim = _spatial_dims(pred_ds)
    valid = (sub_iy >= 0) & (sub_ix >= 0)
    t_len = int(pred_ds.sizes["time"])
    n_feat = len(var_names) * k
    if not np.any(valid):
        return np.full((t_len, cy, cx, n_feat), np.nan, dtype=np.float32)
    y0 = int(sub_iy[valid].min())
    y1 = int(sub_iy[valid].max()) + 1
    x0 = int(sub_ix[valid].min())
    x1 = int(sub_ix[valid].max()) + 1
    loc_y = np.where(valid, sub_iy - y0, 0)
    loc_x = np.where(valid, sub_ix - x0, 0)
    parts = []
    for name in var_names:
        block = np.asarray(
            pred_ds[name].isel({y_dim: slice(y0, y1), x_dim: slice(x0, x1)})
            .transpose("time", y_dim, x_dim)
            .values,
            dtype=np.float32,
        )
        gathered = block[:, loc_y, loc_x]
        gathered[:, ~valid] = np.nan
        parts.append(gathered)
    stacked = np.stack(parts, axis=3)
    return np.ascontiguousarray(stacked.reshape(t_len, cy, cx, n_feat))


def design_matrix(
    pred_ds: xr.Dataset,
    var_names: tuple[str, ...],
    y_dim: str,
    x_dim: str,
    ysl: slice,
    xsl: slice,
    neighbours: tuple[np.ndarray, np.ndarray] | None,
) -> np.ndarray:
    if neighbours is None:
        return extract_X(pred_ds, var_names, y_dim, x_dim, ysl, xsl)
    return gather_neighbours(pred_ds, var_names, neighbours[0], neighbours[1], ysl, xsl)


def _empty_glm_extras(n_y: int, n_x: int) -> dict[str, np.ndarray]:
    return {
        "phi": np.full((n_y, n_x), np.nan, dtype=np.float64),
        "cutoff": np.full((n_y, n_x), np.nan, dtype=np.float64),
    }


def _log_glm_stats(stats: list[pr_glm.GlmBatchResult], n_cells: int) -> None:
    if not stats:
        return
    occ_skip = sum(item.n_occ_skipped for item in stats)
    amt_skip = sum(item.n_amt_skipped for item in stats)
    occ_unc = sum(item.n_occ_unconverged for item in stats)
    amt_unc = sum(item.n_amt_unconverged for item in stats)
    wet = [item.median_abs_wet_freq_error for item in stats]
    cond_occ = [item.median_cond_occ for item in stats]
    cond_amt = [item.median_cond_amt for item in stats]
    wet_m = float(np.nanmedian(wet)) if np.any(np.isfinite(wet)) else float("nan")
    c_occ = float(np.nanmedian(cond_occ)) if np.any(np.isfinite(cond_occ)) else float("nan")
    c_amt = float(np.nanmedian(cond_amt)) if np.any(np.isfinite(cond_amt)) else float("nan")
    print(
        f"    pr GLM: occurrence fit {n_cells - occ_skip}/{n_cells} cells "
        f"({occ_unc} unconverged), amount fit {n_cells - amt_skip}/{n_cells} "
        f"({amt_unc} unconverged), median |wet-frequency error|={wet_m:.4f}, "
        f"median cond occ={c_occ:.3e} amt={c_amt:.3e}",
        flush=True,
    )


def fit_fields(
    pred_ds: xr.Dataset,
    targets: dict[str, xr.DataArray],
    var_names: tuple[str, ...],
    y_dim: str,
    x_dim: str,
    *,
    pr_model: str = "linear",
    n_jobs: int = 1,
    neighbours: tuple[np.ndarray, np.ndarray] | None = None,
    chunk: int = CHUNK,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Fit tasmax (always ridge) and precipitation (ridge or Bernoulli–Gamma).

    With ``neighbours`` set, ``y_dim``/``x_dim`` are the target-grid dimensions
    and the predictors stay on their own grid. Otherwise predictors have already
    been placed on the target grid and the historical one-value extraction is used.
    """
    n_y = int(targets["tasmax"].sizes[y_dim])
    n_x = int(targets["tasmax"].sizes[x_dim])
    if neighbours is None and (
        int(pred_ds.sizes[y_dim]) != n_y or int(pred_ds.sizes[x_dim]) != n_x
    ):
        raise ValueError(
            "Predictor and target grids differ; use --n-neighbours 4 or regrid first "
            f"(predictor {pred_ds.sizes[y_dim]}x{pred_ds.sizes[x_dim]}, "
            f"target {n_y}x{n_x})",
        )
    n_feat = len(var_names) if neighbours is None else len(var_names) * neighbours[0].shape[-1]
    variables = coef_variables(pr_model)
    intercepts = {v: np.full((n_y, n_x), np.nan, dtype=np.float64) for v in variables}
    betas = {v: np.full((n_feat, n_y, n_x), np.nan, dtype=np.float64) for v in variables}
    extras = _empty_glm_extras(n_y, n_x)
    y_tas = np.asarray(targets["tasmax"].transpose("time", y_dim, x_dim).values, dtype=np.float32)
    y_pr = np.asarray(targets["pr"].transpose("time", y_dim, x_dim).values, dtype=np.float32)
    slices = _spatial_slices(n_y, n_x, chunk)
    glm_stats: list[pr_glm.GlmBatchResult] = []
    for chunk_i, (ysl, xsl) in enumerate(slices):
        if chunk_i % 10 == 0:
            print(f"    fit chunk {chunk_i + 1}/{len(slices)}", flush=True)
        x = design_matrix(pred_ds, var_names, y_dim, x_dim, ysl, xsl, neighbours)
        t_len, ny, nx, _ = x.shape
        x_flat = x.reshape(t_len, ny * nx, n_feat)
        y_tas_flat = y_tas[:, ysl, xsl].reshape(t_len, ny * nx)
        icept, beta = fit_ridge_batch(
            x_flat, y_tas_flat, n_jobs=n_jobs, standardise=STANDARDISE_RIDGE,
        )
        intercepts["tasmax"][ysl, xsl] = icept.reshape(ny, nx)
        betas["tasmax"][:, ysl, xsl] = np.moveaxis(beta.reshape(ny, nx, n_feat), 2, 0)
        y_pr_flat = y_pr[:, ysl, xsl].reshape(t_len, ny * nx)
        if pr_model == "linear":
            icept, beta = fit_ridge_batch(
                x_flat, y_pr_flat, n_jobs=n_jobs, standardise=STANDARDISE_RIDGE,
            )
            intercepts["pr"][ysl, xsl] = icept.reshape(ny, nx)
            betas["pr"][:, ysl, xsl] = np.moveaxis(beta.reshape(ny, nx, n_feat), 2, 0)
        else:
            fitted = pr_glm.fit_glm_batch(
                x_flat, y_pr_flat,
                lambda_scale=LAMBDA_SCALE,
                min_samples_pad=MIN_SAMPLES_PAD,
                n_jobs=n_jobs,
            )
            glm_stats.append(fitted)
            intercepts["pr_occ"][ysl, xsl] = fitted.occ_intercept.reshape(ny, nx)
            intercepts["pr_amt"][ysl, xsl] = fitted.amt_intercept.reshape(ny, nx)
            betas["pr_occ"][:, ysl, xsl] = np.moveaxis(
                fitted.occ_beta.reshape(ny, nx, n_feat), 2, 0,
            )
            betas["pr_amt"][:, ysl, xsl] = np.moveaxis(
                fitted.amt_beta.reshape(ny, nx, n_feat), 2, 0,
            )
            extras["phi"][ysl, xsl] = fitted.phi.reshape(ny, nx)
            extras["cutoff"][ysl, xsl] = fitted.cutoff.reshape(ny, nx)
    if pr_model == "glm":
        _log_glm_stats(glm_stats, n_y * n_x)
    return intercepts, betas, extras


def _chunk_loc_ids(ysl: slice, xsl: slice, n_x: int) -> np.ndarray:
    iy = np.arange(ysl.start, ysl.stop)
    ix = np.arange(xsl.start, xsl.stop)
    grid_y, grid_x = np.meshgrid(iy, ix, indexing="ij")
    return (grid_y * n_x + grid_x).ravel()


def predict_fields(
    pred_ds: xr.Dataset,
    intercepts: dict[str, np.ndarray],
    betas: dict[str, np.ndarray],
    var_names: tuple[str, ...],
    y_dim: str,
    x_dim: str,
    spatial_like: xr.DataArray,
    *,
    pr_model: str = "linear",
    n_jobs: int = 1,
    neighbours: tuple[np.ndarray, np.ndarray] | None = None,
    chunk: int = CHUNK,
    simulate: bool = False,
    phi: np.ndarray | None = None,
    cutoff: np.ndarray | None = None,
) -> dict[str, xr.DataArray]:
    n_y = int(spatial_like.sizes[y_dim])
    n_x = int(spatial_like.sizes[x_dim])
    n_time = int(pred_ds.sizes["time"])
    n_feat = len(var_names) if neighbours is None else len(var_names) * neighbours[0].shape[-1]
    out_vars = TARGET_VARS
    yhats = {v: np.full((n_time, n_y, n_x), np.nan, dtype=np.float32) for v in out_vars}
    n_nonfinite = 0
    for ysl, xsl in _spatial_slices(n_y, n_x, chunk):
        x = design_matrix(pred_ds, var_names, y_dim, x_dim, ysl, xsl, neighbours)
        t_len, ny, nx, _ = x.shape
        x_flat = x.reshape(t_len, ny * nx, n_feat)
        icept = intercepts["tasmax"][ysl, xsl].reshape(ny * nx)
        beta = np.moveaxis(betas["tasmax"][:, ysl, xsl], 0, 2).reshape(ny * nx, n_feat)
        yhats["tasmax"][:, ysl, xsl] = predict_batch(
            x_flat, icept, beta, clip_min=None,
        ).reshape(t_len, ny, nx)
        if pr_model == "linear":
            icept = intercepts["pr"][ysl, xsl].reshape(ny * nx)
            beta = np.moveaxis(betas["pr"][:, ysl, xsl], 0, 2).reshape(ny * nx, n_feat)
            yhats["pr"][:, ysl, xsl] = predict_batch(
                x_flat, icept, beta, clip_min=0.0,
            ).reshape(t_len, ny, nx)
        else:
            if phi is None or cutoff is None:
                raise ValueError("GLM prediction requires phi and cutoff")
            yhat, n_bad = pr_glm.predict_glm_batch(
                x_flat,
                intercepts["pr_occ"][ysl, xsl].reshape(ny * nx),
                np.moveaxis(betas["pr_occ"][:, ysl, xsl], 0, 2).reshape(ny * nx, n_feat),
                intercepts["pr_amt"][ysl, xsl].reshape(ny * nx),
                np.moveaxis(betas["pr_amt"][:, ysl, xsl], 0, 2).reshape(ny * nx, n_feat),
                cutoff[ysl, xsl].reshape(ny * nx),
                phi[ysl, xsl].reshape(ny * nx),
                simulate=simulate,
                seed=GLM_SIM_SEED,
                loc_ids=_chunk_loc_ids(ysl, xsl, n_x),
                n_jobs=n_jobs if simulate else 1,
            )
            n_nonfinite += n_bad
            yhats["pr"][:, ysl, xsl] = yhat.reshape(t_len, ny, nx)
    if pr_model == "glm":
        print(f"    pr GLM non-finite predictions: {n_nonfinite}", flush=True)
    return {v: _da_like(yhats[v], pred_ds["time"], spatial_like) for v in out_vars}


def report_collinearity(
    pred_ds: xr.Dataset,
    targets: dict[str, xr.DataArray],
    var_names: tuple[str, ...],
    y_dim: str,
    x_dim: str,
    *,
    pr_model: str,
    neighbours: tuple[np.ndarray, np.ndarray] | None,
    chunk: int,
) -> None:
    """Penalty sensitivity on the first spatial chunk (diagnostic only)."""
    n_y = int(targets["tasmax"].sizes[y_dim])
    n_x = int(targets["tasmax"].sizes[x_dim])
    ysl, xsl = _spatial_slices(n_y, n_x, chunk)[0]
    x = design_matrix(pred_ds, var_names, y_dim, x_dim, ysl, xsl, neighbours)
    t_len, ny, nx, n_feat = x.shape
    take = min(16, ny * nx)
    x_s = x.reshape(t_len, ny * nx, n_feat)[:, :take, :]
    y_tas = np.asarray(
        targets["tasmax"].transpose("time", y_dim, x_dim).values[:, ysl, xsl],
        dtype=np.float32,
    ).reshape(t_len, ny * nx)[:, :take]
    y_pr = np.asarray(
        targets["pr"].transpose("time", y_dim, x_dim).values[:, ysl, xsl],
        dtype=np.float32,
    ).reshape(t_len, ny * nx)[:, :take]
    tas_rel = _ridge_relative_change(x_s, y_tas)
    print(
        f"    collinearity sample ({take} cells): tasmax ridge "
        f"relative slope change at 10x lambda = {tas_rel:.3f}",
        flush=True,
    )
    if pr_model == "glm":
        occ_rel, amt_rel = pr_glm.lambda_sensitivity(
            x_s, y_pr,
            lambda_scale=LAMBDA_SCALE,
            min_samples_pad=MIN_SAMPLES_PAD,
        )
        print(
            f"    collinearity sample: pr GLM relative slope change at 10x lambda "
            f"occurrence={occ_rel:.3f} amount={amt_rel:.3f}",
            flush=True,
        )
    else:
        pr_rel = _ridge_relative_change(x_s, y_pr)
        print(
            f"    collinearity sample: pr ridge relative slope change at "
            f"10x lambda = {pr_rel:.3f}",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Local cache
# ---------------------------------------------------------------------------
def coef_path(
    cache_dir: Path,
    domain: str,
    condition: str,
    suffix: str = "",
) -> Path:
    stem = f"coefficients_{domain.lower()}_{condition}"
    if suffix:
        stem = f"{stem}_{suffix}"
    return cache_dir / f"{stem}.nc"


def oracle_csv_path(cache_dir: Path, grid: str, suffix: str = "") -> Path:
    name = CACHE_ORACLE_LAND if grid == cc.GRID_LAND else CACHE_ORACLE
    if suffix:
        name = name.replace(".csv", f"_{suffix}.csv")
    return cache_dir / name


def read_csv_rows(path: Path) -> list[dict]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    with path.open(newline="") as fh:
        return [dict(row) for row in csv.DictReader(fh)]


def read_oracle_csv(path: Path) -> list[dict]:
    rows: list[dict] = []
    for row in read_csv_rows(path):
        row["signal"] = float(row["signal"])
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def upsert_rows(
    existing: list[dict],
    new_rows: list[dict],
    domains: tuple[str, ...],
) -> list[dict]:
    skip = set(domains)
    kept = [row for row in existing if row["domain"] not in skip]
    return kept + list(new_rows)


def replace_condition_rows(
    existing: list[dict],
    new_rows: list[dict],
    domains: tuple[str, ...],
    condition: str,
) -> list[dict]:
    """Replace one condition. Other conditions, including perfect, stay as they are."""
    selected = set(domains)
    kept = [
        row for row in existing
        if not (row["domain"] in selected and row["condition"] == condition)
    ]
    return kept + list(new_rows)


def _signal_map(rows: list[dict]) -> dict[tuple[str, str, str, str], float]:
    return {
        (row["domain"], row["metric"], row["period"], row["condition"]): float(row["signal"])
        for row in rows
    }


def _assert_perfect_unchanged(
    before: list[dict],
    after: list[dict],
    domains: tuple[str, ...],
) -> None:
    old = _signal_map(before)
    new = _signal_map(after)
    selected = set(domains)
    for key, value in old.items():
        if key[0] not in selected or key[3] != "perfect":
            continue
        if key not in new or new[key] != value:
            raise RuntimeError(f"Perfect signal row changed: {key}")


def oracle_dict(rows: list[dict]) -> dict[tuple[str, str, str, str], float]:
    return {
        (row["domain"], row["metric"], row["period"], row["condition"]): row["signal"]
        for row in rows
    }


def cache_is_complete(
    cache_dir: Path,
    domains: tuple[str, ...],
    suffix: str = "",
) -> bool:
    all_rows = read_oracle_csv(oracle_csv_path(cache_dir, cc.GRID_ALL, suffix))
    land_rows = read_oracle_csv(oracle_csv_path(cache_dir, cc.GRID_LAND, suffix))
    expected = {
        (domain, metric.key, period, condition)
        for domain in domains
        for metric in METRICS
        for period in FUTURE_PERIODS
        for condition in CONDITIONS
    }
    have_all = {(r["domain"], r["metric"], r["period"], r["condition"]) for r in all_rows}
    have_land = {(r["domain"], r["metric"], r["period"], r["condition"]) for r in land_rows}
    if not expected <= have_all or not expected <= have_land:
        return False
    for domain in domains:
        for condition in CONDITIONS:
            if not coef_path(cache_dir, domain, condition, suffix).is_file():
                return False
    return True


def write_coefficients(
    path: Path,
    intercepts: dict[str, dict[str, np.ndarray]],
    betas: dict[str, dict[str, np.ndarray]],
    pred_names: tuple[str, ...],
    spatial_like: xr.DataArray,
    *,
    pr_model: str,
    extras: dict[str, dict[str, np.ndarray]] | None = None,
    n_neighbours: int = 1,
    simulate: bool = False,
) -> None:
    y_dim, x_dim = _spatial_dims(spatial_like)
    variables = coef_variables(pr_model)
    intercept = np.stack(
        [
            np.stack([intercepts[fit][var] for var in variables], axis=0)
            for fit in FIT_LABELS
        ],
        axis=0,
    )
    beta = np.stack(
        [
            np.stack([betas[fit][var] for var in variables], axis=0)
            for fit in FIT_LABELS
        ],
        axis=0,
    )
    coords: dict[str, object] = {
        "fit": list(FIT_LABELS),
        "variable": list(variables),
        "predictor": list(pred_names),
    }
    for name in (y_dim, x_dim, *GEO_LAT_NAMES, *GEO_LON_NAMES):
        if name in spatial_like.coords:
            coords[name] = spatial_like[name]
    data_vars: dict[str, tuple] = {
        "intercept": (("fit", "variable", y_dim, x_dim), intercept),
        "beta": (("fit", "variable", "predictor", y_dim, x_dim), beta),
    }
    if pr_model == "glm":
        if extras is None:
            raise ValueError("GLM coefficients require phi and cutoff")
        data_vars["phi"] = (
            ("fit", y_dim, x_dim),
            np.stack([extras[fit]["phi"] for fit in FIT_LABELS], axis=0),
        )
        data_vars["cutoff"] = (
            ("fit", y_dim, x_dim),
            np.stack([extras[fit]["cutoff"] for fit in FIT_LABELS], axis=0),
        )
    ds = xr.Dataset(data_vars, coords=coords)
    ds.attrs["pr_model"] = pr_model
    ds.attrs["n_neighbours"] = int(n_neighbours)
    ds.attrs["glm_simulate"] = int(bool(simulate))
    ds.attrs["humidity"] = HUMIDITY
    ds.attrs["ridge_standardised"] = int(STANDARDISE_RIDGE)
    if pr_model == "glm":
        ds.attrs["wet_threshold_mm"] = float(pr_glm.WET_THRESHOLD_MM)
        ds.attrs["pr_occ_link"] = "logit"
        ds.attrs["pr_amt_link"] = "log"
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path)
    ds.close()


def meta_key(row: dict) -> tuple[str, ...]:
    return (
        str(row.get("domain", "")),
        str(row.get("condition", "")),
        str(row.get("pr_model") or "linear"),
        str(row.get("n_neighbours") or "1"),
        str(row.get("glm_simulate") or "0"),
        str(row.get("humidity") or "q"),
        str(row.get("ridge_standardised") or "0"),
    )


def upsert_meta(existing: list[dict], new_rows: list[dict]) -> list[dict]:
    new_keys = {meta_key(row) for row in new_rows}
    kept = [row for row in existing if meta_key(row) not in new_keys]
    return kept + list(new_rows)


# ---------------------------------------------------------------------------
# Compute
# ---------------------------------------------------------------------------
def _index_pair(yhat: xr.DataArray) -> dict[str, xr.DataArray]:
    return {
        "mean": cc.spatial_index(yhat, index_kind="mean"),
        "extreme": cc.spatial_index(yhat, index_kind="extreme"),
    }


def _cc_pair(
    hist_index: xr.DataArray,
    fut_index: xr.DataArray,
    metric: MetricSpec,
    domain: str,
) -> tuple[float, float]:
    all_grid = cc.cc_signal_delta(
        hist_index, fut_index, relative=metric.relative, land_mask=None,
    )
    if metric.key in cc.TASMAX_METRIC_KEYS:
        land = cc.land_mask_for_field(hist_index, domain)
        land_grid = cc.cc_signal_delta(
            hist_index, fut_index, relative=metric.relative, land_mask=land,
        )
    else:
        land_grid = all_grid
    return all_grid, land_grid


def _print_grid_sizes(pred_ds: xr.Dataset, target: xr.DataArray) -> None:
    p_y, p_x = _spatial_dims(pred_ds)
    t_y, t_x = _spatial_dims(target)
    print(
        f"    predictor grid {p_y}={int(pred_ds.sizes[p_y])}, "
        f"{p_x}={int(pred_ds.sizes[p_x])}; "
        f"target grid {t_y}={int(target.sizes[t_y])}, "
        f"{t_x}={int(target.sizes[t_x])}",
        flush=True,
    )


def _build_neighbours(
    pred_ds: xr.Dataset,
    target: xr.DataArray,
    k: int,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    pred_lat, pred_lon = _latlon_grid(pred_ds)
    tgt_lat, tgt_lon = _latlon_grid(target)
    iy, ix, dist = nearest_predictor_indices(pred_lat, pred_lon, tgt_lat, tgt_lon, k)
    nearest = dist[..., 0]
    farthest = dist[..., -1]
    finite = np.isfinite(nearest)
    if np.any(finite):
        print(
            f"    {k} nearest predictor nodes: median distance "
            f"neighbour 1 = {float(np.median(nearest[finite])):.1f} km, "
            f"neighbour {k} = {float(np.median(farthest[finite])):.1f} km "
            f"({int((~finite).sum())} target cells without coordinates)",
            flush=True,
        )
    return (iy, ix), (pred_lat, pred_lon)


def _assert_predictor_grids(reference: tuple[np.ndarray, np.ndarray], paths: dict[str, Path]) -> None:
    ref_lat, ref_lon = reference
    for period, path in paths.items():
        lat, lon = _predictor_latlon(path)
        if not _same_latlon(ref_lat, ref_lon, lat, lon):
            raise ValueError(
                f"Predictor grid for {period} ({path.name}) does not match the "
                "training predictor grid, so the 4-neighbour index cannot be reused.",
            )


def _open_predictors(
    path: Path,
    spatial_like: xr.DataArray,
    n_neighbours: int,
) -> xr.Dataset:
    raw = load_predictor(path)
    if int(n_neighbours) == 1:
        return regrid_predictors(raw, spatial_like)
    return raw


def compute_domain_condition(
    data_root: Path,
    mlbenchmark_root: Path,
    domain: str,
    condition: str,
    local_cache: Path,
    *,
    pr_model: str,
    n_neighbours: int,
    simulate: bool,
    n_jobs: int,
    suffix: str,
) -> tuple[list[dict], list[dict], dict]:
    train_pred_path, train_tgt_path, train_source = resolve_train_predictors(
        data_root, mlbenchmark_root, domain, condition,
    )
    print(
        f"  {domain} {condition}: train={train_source} ({train_pred_path.name}) "
        f"pr_model={pr_model} n_neighbours={n_neighbours} "
        f"glm_simulate={int(simulate)}",
        flush=True,
    )

    spatial_ref = open_target(train_tgt_path, "tasmax", domain)

    apply_paths = {
        period: test_predictor_path(data_root, domain, period, condition)
        for period in APPLY_PERIODS
    }
    missing = [f"{period}: {path}" for period, path in apply_paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing predictor files:\n  " + "\n  ".join(missing))

    train_ds_probe = load_predictor(train_pred_path)
    try:
        p_lat, p_lon = _spatial_dims(train_ds_probe)
        train_vars = select_predictor_vars(train_ds_probe, p_lat, p_lon)
        _print_grid_sizes(train_ds_probe, spatial_ref)
    finally:
        train_ds_probe.close()
    apply_sets = [set(list_predictor_var_names(path)) for path in apply_paths.values()]
    var_names = tuple(
        name for name in train_vars if all(name in names for names in apply_sets)
    )
    if not var_names:
        raise RuntimeError(f"No common predictor variables for {domain} {condition}")
    feature_names = neighbour_feature_names(var_names, n_neighbours)
    print(
        f"    predictors ({len(var_names)}): {', '.join(var_names)}"
        + (f" → {len(feature_names)} features" if n_neighbours != 1 else ""),
        flush=True,
    )

    train_ds = _open_predictors(train_pred_path, spatial_ref, n_neighbours)
    neighbours = None
    if int(n_neighbours) == 4:
        neighbours, reference_grid = _build_neighbours(train_ds, spatial_ref, 4)
        _assert_predictor_grids(reference_grid, apply_paths)
    train_targets = {
        "tasmax": spatial_ref,
        "pr": open_target(train_tgt_path, "pr", domain),
    }
    aligned_targets: dict[str, xr.DataArray] = {}
    train_aligned = train_ds
    for var in TARGET_VARS:
        train_aligned, aligned_targets[var] = align_time(train_aligned, train_targets[var])
    # Re-align tasmax onto the (possibly tighter) pr-aligned predictor time.
    train_aligned, aligned_targets["tasmax"] = align_time(train_aligned, aligned_targets["tasmax"])
    train_aligned, aligned_targets["pr"] = align_time(train_aligned, aligned_targets["pr"])
    y_dim, x_dim = _spatial_dims(aligned_targets["tasmax"])
    chunk = chunk_size_for(n_neighbours)
    if pr_model == "glm" or int(n_neighbours) == 4:
        report_collinearity(
            train_aligned, aligned_targets, var_names, y_dim, x_dim,
            pr_model=pr_model, neighbours=neighbours, chunk=chunk,
        )

    intercepts_train, betas_train, extras_train = fit_fields(
        train_aligned, aligned_targets, var_names, y_dim, x_dim,
        pr_model=pr_model, n_jobs=n_jobs, neighbours=neighbours, chunk=chunk,
    )
    train_ds.close()
    train_aligned.close()

    indices: dict[str, dict[str, dict[str, xr.DataArray]]] = {}
    for period, path in apply_paths.items():
        print(f"    apply {period}", flush=True)
        pred_ds = _open_predictors(path, aligned_targets["tasmax"], n_neighbours)
        yhat = predict_fields(
            pred_ds, intercepts_train, betas_train, var_names, y_dim, x_dim,
            aligned_targets["tasmax"],
            pr_model=pr_model, n_jobs=n_jobs, neighbours=neighbours, chunk=chunk,
            simulate=simulate,
            phi=extras_train["phi"],
            cutoff=extras_train["cutoff"],
        )
        indices[period] = {var: _index_pair(yhat[var]) for var in TARGET_VARS}
        pred_ds.close()
        del yhat

    rows_all: list[dict] = []
    rows_land: list[dict] = []
    hist = indices["historical"]
    for period in FUTURE_PERIODS:
        for metric in METRICS:
            hist_field = hist[metric.variable][metric.index_kind]
            fut_field = indices[period][metric.variable][metric.index_kind]
            signal_all, signal_land = _cc_pair(hist_field, fut_field, metric, domain)
            rec = {
                "domain": domain,
                "metric": metric.key,
                "period": period,
                "condition": condition,
            }
            rows_all.append({**rec, "signal": signal_all})
            rows_land.append({**rec, "signal": signal_land})

    print("    refit end-century", flush=True)
    end_tgt_path = cc.truth_path(data_root, domain, "end_century")
    end_pred_ds = _open_predictors(
        apply_paths["end_century"], aligned_targets["tasmax"], n_neighbours,
    )
    end_targets = {var: open_target(end_tgt_path, var, domain) for var in TARGET_VARS}
    end_aligned = end_pred_ds
    aligned_end_targets: dict[str, xr.DataArray] = {}
    for var in TARGET_VARS:
        end_aligned, aligned_end_targets[var] = align_time(end_aligned, end_targets[var])
    end_aligned, aligned_end_targets["tasmax"] = align_time(end_aligned, aligned_end_targets["tasmax"])
    end_aligned, aligned_end_targets["pr"] = align_time(end_aligned, aligned_end_targets["pr"])
    intercepts_end, betas_end, extras_end = fit_fields(
        end_aligned, aligned_end_targets, var_names, y_dim, x_dim,
        pr_model=pr_model, n_jobs=n_jobs, neighbours=neighbours, chunk=chunk,
    )
    end_pred_ds.close()
    end_aligned.close()

    write_coefficients(
        coef_path(local_cache, domain, condition, suffix),
        {"train": intercepts_train, "end_century": intercepts_end},
        {"train": betas_train, "end_century": betas_end},
        feature_names,
        aligned_targets["tasmax"],
        pr_model=pr_model,
        extras={"train": extras_train, "end_century": extras_end},
        n_neighbours=n_neighbours,
        simulate=simulate,
    )
    meta = {
        "domain": domain,
        "condition": condition,
        "train_source": train_source,
        "n_predictors": len(feature_names),
        "predictors": " ".join(feature_names),
        "pr_model": pr_model,
        "n_neighbours": str(n_neighbours),
        "glm_simulate": "1" if simulate else "0",
        "humidity": HUMIDITY,
        "ridge_standardised": "1" if STANDARDISE_RIDGE else "0",
    }
    return rows_all, rows_land, meta


def feature_base_names(feature_names: tuple[str, ...], n_neighbours: int) -> tuple[str, ...]:
    """Recover predictor variables from a coefficient file's ``predictor`` axis.

    Four-neighbour names are ``<variable>@k`` in variable-major order. The
    design matrix has to be built in that order, not the order of an imperfect
    predictor file.
    """
    if int(n_neighbours) == 1:
        return feature_names
    bases: list[str] = []
    for name in feature_names:
        base, sep, rank = name.rpartition("@")
        if sep != "@" or not rank.isdigit():
            raise ValueError(f"Expected a <variable>@rank feature name, got {name!r}")
        if not bases or bases[-1] != base:
            bases.append(base)
    expected = neighbour_feature_names(tuple(bases), n_neighbours)
    if feature_names != expected:
        raise ValueError(
            "Coefficient predictor axis is not variable-major neighbour order."
        )
    return tuple(bases)


def _spatial_template(sample: xr.DataArray) -> xr.DataArray:
    loaded = sample.load().copy(deep=True)
    return loaded.copy(data=np.zeros(loaded.shape, dtype=np.float32))


def load_perfect_train_fit(
    path: Path,
    *,
    pr_model: str,
    n_neighbours: int,
    simulate: bool,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    np.ndarray | None,
    np.ndarray | None,
    tuple[str, ...],
    xr.DataArray,
]:
    """Load ``fit=train`` coefficients from the perfect-predictor model."""
    if not path.is_file():
        raise FileNotFoundError(f"Perfect coefficient file not found: {path}")
    variables = coef_variables(pr_model)
    with xr.open_dataset(path) as ds:
        stored_model = str(ds.attrs.get("pr_model", "linear"))
        stored_nn = int(ds.attrs.get("n_neighbours", 1))
        stored_sim = int(ds.attrs.get("glm_simulate", 0))
        if (
            stored_model != pr_model
            or stored_nn != int(n_neighbours)
            or stored_sim != int(bool(simulate))
        ):
            raise ValueError(
                f"{path.name} is pr_model={stored_model}, n_neighbours={stored_nn}, "
                f"glm_simulate={stored_sim}; requested pr_model={pr_model}, "
                f"n_neighbours={n_neighbours}, glm_simulate={int(bool(simulate))}"
            )
        stored_humidity = str(ds.attrs.get("humidity", "q"))
        if stored_humidity != HUMIDITY:
            raise ValueError(
                f"{path.name} was fitted with humidity={stored_humidity}; "
                f"predictors are being built with humidity={HUMIDITY}"
            )
        feature_names = tuple(str(value) for value in ds["predictor"].values)
        intercepts: dict[str, np.ndarray] = {}
        betas: dict[str, np.ndarray] = {}
        for var in variables:
            intercepts[var] = np.asarray(
                ds["intercept"].sel(fit="train", variable=var).load().values,
                dtype=np.float64,
            )
            betas[var] = np.asarray(
                ds["beta"].sel(fit="train", variable=var).load().values,
                dtype=np.float64,
            )
        phi = cutoff = None
        if pr_model == "glm":
            phi = np.asarray(ds["phi"].sel(fit="train").load().values, dtype=np.float64)
            cutoff = np.asarray(ds["cutoff"].sel(fit="train").load().values, dtype=np.float64)
        spatial = _spatial_template(ds["intercept"].sel(fit="train", variable=variables[0]))
    var_names = feature_base_names(feature_names, n_neighbours)
    n_feat = int(betas[variables[0]].shape[0])
    if n_feat != len(feature_names):
        raise ValueError(
            f"{path.name}: beta has {n_feat} predictors, file lists {len(feature_names)}"
        )
    return intercepts, betas, phi, cutoff, var_names, spatial


def _imperfect_signal_rows(
    indices: dict[str, dict[str, dict[str, xr.DataArray]]],
    domain: str,
) -> tuple[list[dict], list[dict]]:
    rows_all: list[dict] = []
    rows_land: list[dict] = []
    hist = indices["historical"]
    for period in FUTURE_PERIODS:
        for metric in METRICS:
            hist_field = hist[metric.variable][metric.index_kind]
            fut_field = indices[period][metric.variable][metric.index_kind]
            signal_all, signal_land = _cc_pair(hist_field, fut_field, metric, domain)
            rec = {
                "domain": domain,
                "metric": metric.key,
                "period": period,
                "condition": "imperfect",
            }
            rows_all.append({**rec, "signal": signal_all})
            rows_land.append({**rec, "signal": signal_land})
    return rows_all, rows_land


def apply_perfect_model_domain(
    data_root: Path,
    mlbenchmark_root: Path,
    domain: str,
    *,
    pr_model: str,
    n_neighbours: int,
    simulate: bool,
    n_jobs: int,
    suffix: str,
    local_cache: Path,
) -> tuple[list[dict], list[dict]]:
    """Predict imperfect periods with the perfect-predictor training fit."""
    coef_file = coef_path(local_cache, domain, "perfect", suffix)
    intercepts, betas, phi, cutoff, var_names, spatial = load_perfect_train_fit(
        coef_file, pr_model=pr_model, n_neighbours=n_neighbours, simulate=simulate,
    )
    y_dim, x_dim = _spatial_dims(spatial)
    apply_paths = {
        period: test_predictor_path(data_root, domain, period, "imperfect")
        for period in APPLY_PERIODS
    }
    missing = [f"{period}: {path}" for period, path in apply_paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing imperfect predictor files:\n  " + "\n  ".join(missing))
    for period, path in apply_paths.items():
        present = set(list_predictor_var_names(path))
        absent = [name for name in var_names if name not in present]
        if absent:
            raise RuntimeError(
                f"{domain} {period} imperfect predictors lack {absent}, "
                "which the perfect-trained model uses"
            )
    train_pred, _, train_source = resolve_train_predictors(
        data_root, mlbenchmark_root, domain, "perfect",
    )
    imperfect_lat, imperfect_lon = _predictor_latlon(apply_paths["historical"])
    _assert_predictor_grids((imperfect_lat, imperfect_lon), apply_paths)
    perfect_lat, perfect_lon = _predictor_latlon(train_pred)
    same_grid = _same_latlon(perfect_lat, perfect_lon, imperfect_lat, imperfect_lon)
    print(
        f"  {domain} imperfect: applying perfect-train coefficients "
        f"({train_source}, {len(var_names)} variables, "
        f"n_neighbours={n_neighbours}, pr_model={pr_model})",
        flush=True,
    )
    print(
        f"    imperfect predictor grid matches perfect training grid: {same_grid}",
        flush=True,
    )

    chunk = chunk_size_for(n_neighbours)
    neighbours = None
    indices: dict[str, dict[str, dict[str, xr.DataArray]]] = {}
    for period, path in apply_paths.items():
        print(f"    apply {period}", flush=True)
        pred_ds = _open_predictors(path, spatial, n_neighbours)
        if int(n_neighbours) == 4 and neighbours is None:
            neighbours, _reference = _build_neighbours(pred_ds, spatial, 4)
        yhat = predict_fields(
            pred_ds, intercepts, betas, var_names, y_dim, x_dim, spatial,
            pr_model=pr_model, n_jobs=n_jobs, neighbours=neighbours, chunk=chunk,
            simulate=simulate, phi=phi, cutoff=cutoff,
        )
        indices[period] = {var: _index_pair(yhat[var]) for var in TARGET_VARS}
        pred_ds.close()
        del yhat
    return _imperfect_signal_rows(indices, domain)


def backup_oracle_csv(path: Path) -> None:
    """Keep the pre-transfer signals. A later run must not overwrite that copy."""
    backup = path.with_name(f"{path.stem}_imperfectfit{path.suffix}")
    if backup.is_file():
        print(f"Keeping existing imperfect-fit backup {backup}", flush=True)
        return
    if not path.is_file():
        raise FileNotFoundError(f"Signal cache to back up does not exist: {path}")
    shutil.copy2(path, backup)
    print(f"Backed up {path.name} -> {backup.name}", flush=True)


def apply_perfect_model(
    data_root: Path,
    mlbenchmark_root: Path,
    domains: tuple[str, ...],
    local_cache: Path,
    *,
    pr_model: str,
    n_neighbours: int,
    simulate: bool,
    n_jobs: int,
    suffix: str,
) -> None:
    new_all: list[dict] = []
    new_land: list[dict] = []
    for domain in domains:
        all_rows, land_rows = apply_perfect_model_domain(
            data_root, mlbenchmark_root, domain,
            pr_model=pr_model, n_neighbours=n_neighbours, simulate=simulate,
            n_jobs=n_jobs, suffix=suffix, local_cache=local_cache,
        )
        new_all.extend(all_rows)
        new_land.extend(land_rows)
    expected = {
        (domain, metric.key, period, "imperfect")
        for domain in domains
        for metric in METRICS
        for period in FUTURE_PERIODS
    }
    for label, rows in (("all-grid", new_all), ("land", new_land)):
        got = {(row["domain"], row["metric"], row["period"], row["condition"]) for row in rows}
        if got != expected:
            raise RuntimeError(f"Incomplete {label} imperfect signals: {expected - got}")

    all_path = oracle_csv_path(local_cache, cc.GRID_ALL, suffix)
    land_path = oracle_csv_path(local_cache, cc.GRID_LAND, suffix)
    backup_oracle_csv(all_path)
    backup_oracle_csv(land_path)
    existing_all = read_oracle_csv(all_path)
    existing_land = read_oracle_csv(land_path)
    merged_all = replace_condition_rows(existing_all, new_all, domains, "imperfect")
    merged_land = replace_condition_rows(existing_land, new_land, domains, "imperfect")
    _assert_perfect_unchanged(existing_all, merged_all, domains)
    _assert_perfect_unchanged(existing_land, merged_land, domains)
    write_csv(all_path, merged_all, ORACLE_FIELDS)
    write_csv(land_path, merged_land, ORACLE_FIELDS)
    print(
        f"Replaced imperfect signal rows in {all_path.name} and {land_path.name} "
        "using the perfect-predictor training fit",
        flush=True,
    )
    old_all = _signal_map(existing_all)
    for row in new_all:
        key = (row["domain"], row["metric"], row["period"], row["condition"])
        previous = old_all.get(key, float("nan"))
        print(
            f"    {row['domain']} {row['metric']} {row['period']}: "
            f"{previous:.6g} -> {float(row['signal']):.6g}",
            flush=True,
        )


def compute_all(
    data_root: Path,
    mlbenchmark_root: Path,
    domains: tuple[str, ...],
    local_cache: Path,
    *,
    pr_model: str,
    n_neighbours: int,
    simulate: bool,
    n_jobs: int,
    suffix: str,
    conditions: tuple[str, ...] = CONDITIONS,
) -> tuple[list[dict], list[dict], list[dict]]:
    rows_all: list[dict] = []
    rows_land: list[dict] = []
    meta_rows: list[dict] = []
    for domain in domains:
        for condition in conditions:
            all_i, land_i, meta = compute_domain_condition(
                data_root, mlbenchmark_root, domain, condition, local_cache,
                pr_model=pr_model, n_neighbours=n_neighbours, simulate=simulate,
                n_jobs=n_jobs, suffix=suffix,
            )
            rows_all.extend(all_i)
            rows_land.extend(land_i)
            meta_rows.append(meta)
    return rows_all, rows_land, meta_rows


# ---------------------------------------------------------------------------
# Figure A (cc_signal clone + oracle)
# ---------------------------------------------------------------------------
def _panel_outlier_keys(
    grouped: dict[tuple[str, str], list[dict]],
    ref_by_period: dict[str, float],
    *,
    metric_key: str,
) -> tuple[set[tuple[str, str, str]], set[str]]:
    all_signals = [
        entry["signal"]
        for entries in grouped.values()
        for entry in entries
    ]
    bounds = cc._robust_limits(all_signals)

    deviations = []
    for (period, _condition), entries in grouped.items():
        ref = ref_by_period.get(period, float("nan"))
        for entry in entries:
            signal = entry["signal"]
            if not np.isfinite(signal):
                continue
            deviations.append(abs(signal - ref) if np.isfinite(ref) else abs(signal))
    median_abs_dev = float(np.median(deviations)) if deviations else 0.0
    min_delta = cc.OUTLIER_MIN_DELTA[metric_key]

    outlier_keys: set[tuple[str, str, str]] = set()
    for (period, condition), entries in grouped.items():
        ref = ref_by_period.get(period, float("nan"))
        for entry in entries:
            signal = entry["signal"]
            if not np.isfinite(signal):
                continue
            dev = abs(signal - ref) if np.isfinite(ref) else abs(signal)
            tukey = bounds is not None and (signal < bounds[0] or signal > bounds[1])
            large_vs_ref = dev >= max(3.0 * median_abs_dev, min_delta)
            if tukey and large_vs_ref:
                outlier_keys.add((entry["model"], period, condition))

    omitted_models = sorted({model for model, _, _ in outlier_keys})
    return outlier_keys, omitted_models


def _panel_values(
    rows: list[dict],
    references: dict[tuple[str, str, str], float],
    *,
    domain: str,
    metric: MetricSpec,
) -> tuple[dict[tuple[str, str], list[dict]], dict[str, float]]:
    grouped: dict[tuple[str, str], list[dict]] = {
        (p, c): [] for p in FUTURE_PERIODS for c in CONDITIONS
    }
    for row in rows:
        if row["domain"] != domain or row["metric"] != metric.key:
            continue
        grouped[(row["period"], row["condition"])].append(row)

    ref_by_period = {
        period: references[(domain, metric.key, period)]
        for period in FUTURE_PERIODS
        if (domain, metric.key, period) in references
    }
    return grouped, ref_by_period


def _jitter_x(base_x: float, model: str, period: str, condition: str, *, width: float = 0.11) -> float:
    seed = hash((model, period, condition)) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    return base_x + rng.uniform(-width, width)


def plot_violin(ax: plt.Axes, values: list[float], x: float, color: str, *, width: float = 0.24) -> None:
    clean = [v for v in values if np.isfinite(v)]
    if len(clean) < 2:
        return
    parts = ax.violinplot(
        clean,
        positions=[x],
        widths=width,
        showmeans=False,
        showmedians=True,
        showextrema=False,
    )
    for body in parts["bodies"]:
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.18)
        body.set_linewidth(0.8)
    if "cmedians" in parts:
        parts["cmedians"].set_color(color)
        parts["cmedians"].set_linewidth(1.0)


def plot_signal_panel(
    ax: plt.Axes,
    rows: list[dict],
    references: dict[tuple[str, str, str], float],
    oracle: dict[tuple[str, str, str, str], float],
    *,
    domain: str,
    metric: MetricSpec,
    show_ylabel: bool,
    filter_outliers: bool = True,
) -> set[str]:
    grouped, ref_by_period = _panel_values(rows, references, domain=domain, metric=metric)

    outlier_keys: set[tuple[str, str, str]] = set()
    omitted_models: set[str] = set()
    if filter_outliers:
        outlier_keys, omitted_models_list = _panel_outlier_keys(
            grouped, ref_by_period, metric_key=metric.key,
        )
        omitted_models = set(omitted_models_list)

    for period in FUTURE_PERIODS:
        x0, x1 = PERIOD_X_SPAN[period]
        ref = ref_by_period.get(period, float("nan"))
        if np.isfinite(ref):
            ax.hlines(ref, x0, x1, colors=COLOR_REF, linewidth=1.4, zorder=1)

    for (period, condition), entries in grouped.items():
        base_x = X_POSITIONS[(period, condition)]
        by_class = {"generative": [], "deterministic": []}
        for entry in entries:
            key = (entry["model"], period, condition)
            if key in outlier_keys:
                continue
            by_class[entry["model_class"]].append(entry)

        for mclass, color, offset in (
            ("generative", COLOR_GEN, -0.17),
            ("deterministic", COLOR_DET, 0.17),
        ):
            values = [item["signal"] for item in by_class[mclass]]
            plot_violin(ax, values, base_x + offset, color)

            for item in by_class[mclass]:
                x = _jitter_x(base_x, item["model"], period, condition)
                ax.scatter(
                    x, item["signal"],
                    s=12 if item["uses_orography"] else 14,
                    c=color if not item["uses_orography"] else "none",
                    edgecolors=color,
                    linewidths=0.7 if item["uses_orography"] else 0.0,
                    alpha=0.85,
                    zorder=3,
                )

    if filter_outliers and outlier_keys:
        ax.autoscale(axis="y")
        ylo, yhi = ax.get_ylim()
        for (period, condition), entries in grouped.items():
            base_x = X_POSITIONS[(period, condition)]
            for entry in entries:
                key = (entry["model"], period, condition)
                if key not in outlier_keys:
                    continue
                signal = entry["signal"]
                if not np.isfinite(signal):
                    continue
                color = COLOR_GEN if entry["model_class"] == "generative" else COLOR_DET
                clip_y = yhi if signal > yhi else ylo
                marker = "^" if signal > yhi else "v"
                x = _jitter_x(base_x, entry["model"], period, condition, width=0.08)
                ax.scatter(
                    x, clip_y,
                    s=22,
                    marker=marker,
                    c="none",
                    edgecolors=color,
                    linewidths=0.9,
                    alpha=0.9,
                    zorder=4,
                )

    for period in FUTURE_PERIODS:
        for condition in CONDITIONS:
            val = oracle.get((domain, metric.key, period, condition), float("nan"))
            if not np.isfinite(val):
                continue
            ax.scatter(
                [X_POSITIONS[(period, condition)]],
                [val],
                marker="D",
                s=42,
                c=COLOR_ORACLE,
                edgecolors="#111111",
                linewidths=0.5,
                zorder=5,
            )

    if omitted_models:
        label = "Omitted: " + ", ".join(sorted(omitted_models))
        if len(label) > 42:
            shown = sorted(omitted_models)[:2]
            label = f"Omitted: {', '.join(shown)}, +{len(omitted_models) - 2}"
        ax.text(
            0.98, 0.02, label,
            transform=ax.transAxes,
            ha="right", va="bottom",
            fontsize=5.5, color="#555555",
            clip_on=False,
        )

    ax.set_xlim(-0.7, 4.7)
    ax.set_xticks([0.0, 1.0, 3.0, 4.0])
    ax.set_xticklabels(["Perfect", "Imperfect", "Perfect", "Imperfect"], fontsize=7)
    ax.tick_params(axis="x", labelbottom=True)
    ax.tick_params(axis="y", labelsize=8, labelleft=True)
    ax.grid(axis="y", color="#dddddd", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)

    if show_ylabel:
        ax.set_ylabel(metric.ylabel, fontsize=9)

    ax.text(0.23, 1.03, "Mid-century", transform=ax.transAxes, ha="center", va="bottom", fontsize=8)
    ax.text(0.77, 1.03, "End-century", transform=ax.transAxes, ha="center", va="bottom", fontsize=8)
    return omitted_models


VARIABLE_CHOICES = ("all", "tas", "pr")


def metrics_for_variables(variables: str) -> tuple[MetricSpec, ...]:
    """Metric rows of Figure A: all four, or the two of one variable."""
    if variables == "all":
        return METRICS
    if variables == "tas":
        return tuple(m for m in METRICS if m.variable == "tasmax")
    if variables == "pr":
        return tuple(m for m in METRICS if m.variable == "pr")
    raise ValueError(f"Unknown --variables {variables!r}; choose from {VARIABLE_CHOICES}")


def generate_signal_figure(
    rows: list[dict],
    references: dict[tuple[str, str, str], float],
    oracle: dict[tuple[str, str, str, str], float],
    output_dir: Path,
    *,
    domains: tuple[str, ...],
    filter_outliers: bool = True,
    grid: str = cc.GRID_ALL,
    suffix: str = "",
    oracle_label: str = "Linear model",
    variables: str = "all",
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = metrics_for_variables(variables)
    ncols = len(domains)
    if variables == "all":
        metric_gs_rows = (0, 1, 3, 4)
        fig = plt.figure(figsize=(4.2 * ncols + 0.4, 11.0))
        gs = fig.add_gridspec(
            5, ncols,
            height_ratios=[1.0, 1.0, 0.28, 1.0, 1.0],
            hspace=0.28,
            wspace=0.28,
            left=0.08,
            right=0.98,
            top=0.96,
            bottom=0.08,
        )
    else:
        # One variable: its two metric rows, no spacer, same panel size.
        metric_gs_rows = (0, 1)
        fig = plt.figure(figsize=(4.2 * ncols + 0.4, 5.9))
        gs = fig.add_gridspec(
            2, ncols,
            hspace=0.30,
            wspace=0.28,
            left=0.08,
            right=0.98,
            top=0.92,
            bottom=0.15,
        )
    axes = np.empty((len(metrics), ncols), dtype=object)
    for row_idx, gs_row in enumerate(metric_gs_rows):
        for col_idx in range(ncols):
            sharex = axes[0, 0] if (row_idx, col_idx) != (0, 0) else None
            axes[row_idx, col_idx] = fig.add_subplot(gs[gs_row, col_idx], sharex=sharex)

    all_omitted: set[str] = set()
    for row_idx, metric in enumerate(metrics):
        for col_idx, domain in enumerate(domains):
            ax = axes[row_idx, col_idx]
            omitted = plot_signal_panel(
                ax, rows, references, oracle,
                domain=domain,
                metric=metric,
                show_ylabel=(col_idx == 0),
                filter_outliers=filter_outliers,
            )
            all_omitted |= omitted
            if row_idx == 0:
                ax.set_title(domain, fontweight="bold", fontsize=10, pad=16)

    legend_handles = [
        plt.Line2D([0], [0], color=COLOR_REF, linewidth=1.4, label="RCM reference"),
        plt.Line2D(
            [0], [0], marker="D", color="w", markerfacecolor=COLOR_ORACLE,
            markeredgecolor="#111111", markersize=7, linestyle="None",
            label=oracle_label,
        ),
        Patch(facecolor=COLOR_DET, edgecolor=COLOR_DET, label="Deterministic"),
        Patch(facecolor=COLOR_GEN, edgecolor=COLOR_GEN, label="Generative"),
        plt.Line2D(
            [0], [0], marker="o", color="w", markerfacecolor="none",
            markeredgecolor="#666666", markersize=6, label="With orography",
        ),
    ]
    if filter_outliers:
        legend_handles.append(
            plt.Line2D(
                [0], [0], marker="^", color="w", markerfacecolor="none",
                markeredgecolor="#666666", markersize=6, linestyle="None",
                label="Outlier omitted",
            ),
        )
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=len(legend_handles),
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, 0.01),
    )

    if filter_outliers and all_omitted:
        print(f"Omitted outlier models: {', '.join(sorted(all_omitted))}")

    figure_name = "stationarity_assumption" if not suffix else f"stationarity_assumption_{suffix}"
    if variables != "all":
        figure_name = f"{figure_name}_{variables}"
    stem = cc.pdf_stem(output_dir / figure_name, grid)
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {stem}.pdf")


# ---------------------------------------------------------------------------
# Figure B (coefficients)
# ---------------------------------------------------------------------------
def _flat_masked(values: np.ndarray, land: np.ndarray | None) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if land is not None:
        arr = np.where(land, arr, np.nan)
    return arr.ravel()


def _intercept_limits(xs: list[np.ndarray], ys: list[np.ndarray]) -> tuple[float, float]:
    chunks = [arr[np.isfinite(arr)] for arr in xs + ys if np.size(arr)]
    chunks = [arr for arr in chunks if arr.size]
    if not chunks:
        return 0.0, 1.0
    pts = np.concatenate(chunks)
    if pts.size == 0:
        return 0.0, 1.0
    lo, hi = float(np.min(pts)), float(np.max(pts))
    if lo == hi:
        return lo - 1.0, hi + 1.0
    pad = 0.05 * (hi - lo)
    return lo - pad, hi + pad


def _hexbin_or_scatter(ax: plt.Axes, x: np.ndarray, y: np.ndarray, color: str, cmap: str) -> None:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size == 0:
        return
    if x.size < 40:
        ax.scatter(x, y, s=8, c=color, alpha=0.45, linewidths=0, zorder=3)
        return
    ax.hexbin(
        x, y,
        gridsize=30,
        cmap=cmap,
        mincnt=1,
        alpha=0.75,
        linewidths=0.0,
        zorder=2,
    )


def plot_intercept_panel(
    ax: plt.Axes,
    by_condition: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    xlabel: str,
    ylabel: str,
    show_ylabel: bool,
) -> None:
    xs = []
    ys = []
    for condition, (x, y) in by_condition.items():
        cmap = "Blues" if condition == "perfect" else "Oranges"
        color = COLOR_PERFECT if condition == "perfect" else COLOR_IMPERFECT
        _hexbin_or_scatter(ax, x, y, color, cmap)
        xs.append(x)
        ys.append(y)
    lo, hi = _intercept_limits(xs, ys)
    ax.plot([lo, hi], [lo, hi], color="#444444", linewidth=0.9, linestyle="--", zorder=1)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(axis="both", labelsize=8)
    ax.grid(color="#dddddd", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, fontsize=8)
    if show_ylabel:
        ax.set_ylabel(ylabel, fontsize=8)
    else:
        ax.set_yticklabels([])


def load_coefficient_panel_data(
    local_cache: Path,
    domains: tuple[str, ...],
    grid: str,
    suffix: str = "",
    variables: tuple[str, ...] = TARGET_VARS,
) -> dict:
    data: dict = {}
    for domain in domains:
        land = None
        for condition in CONDITIONS:
            path = coef_path(local_cache, domain, condition, suffix)
            if not path.is_file():
                continue
            with xr.open_dataset(path) as ds:
                if land is None and grid == cc.GRID_LAND:
                    dummy = ds["intercept"].isel(fit=0, variable=0)
                    land = cc.land_mask_for_field(dummy, domain)
                for variable in variables:
                    mask = land if (grid == cc.GRID_LAND and variable == "tasmax") else None
                    a_train = _flat_masked(
                        ds["intercept"].sel(fit="train", variable=variable).values, mask,
                    )
                    a_end = _flat_masked(
                        ds["intercept"].sel(fit="end_century", variable=variable).values, mask,
                    )
                    data[(domain, condition, variable)] = (a_train, a_end)
    return data


def generate_coefficient_figure(
    local_cache: Path,
    output_dir: Path,
    *,
    domains: tuple[str, ...],
    grid: str = cc.GRID_ALL,
    suffix: str = "",
    pr_model: str = "linear",
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    row_vars = coef_variables(pr_model)
    panel_data = load_coefficient_panel_data(
        local_cache, domains, grid, suffix=suffix, variables=row_vars,
    )

    ncols = len(domains)
    intercept_labels = {
        "tasmax": (r"Train intercept [K]", r"End-century intercept [K]"),
        "pr": (r"Train intercept [mm d$^{-1}$]", r"End-century intercept [mm d$^{-1}$]"),
        "pr_occ": (
            r"Train occurrence intercept [logit]",
            r"End-century occurrence intercept [logit]",
        ),
        "pr_amt": (
            r"Train amount intercept [log mm d$^{-1}$]",
            r"End-century amount intercept [log mm d$^{-1}$]",
        ),
    }
    n_rows = len(row_vars)
    fig = plt.figure(figsize=(3.8 * ncols + 0.1, 2.9 * n_rows))
    gs = fig.add_gridspec(
        n_rows, ncols,
        height_ratios=[1.0] * n_rows,
        hspace=0.38,
        wspace=0.12,
        left=0.10,
        right=0.98,
        top=0.90,
        bottom=0.16,
    )
    axes = np.empty((n_rows, ncols), dtype=object)
    for row_idx in range(n_rows):
        for col_idx in range(ncols):
            axes[row_idx, col_idx] = fig.add_subplot(gs[row_idx, col_idx])

    for row_idx, variable in enumerate(row_vars):
        for col_idx, domain in enumerate(domains):
            ax = axes[row_idx, col_idx]
            show_ylabel = col_idx == 0
            by_cond = {
                condition: panel_data.get(
                    (domain, condition, variable),
                    (np.array([]), np.array([])),
                )
                for condition in CONDITIONS
            }
            xlabel, ylabel = intercept_labels[variable]
            plot_intercept_panel(
                ax, by_cond, xlabel=xlabel, ylabel=ylabel, show_ylabel=show_ylabel,
            )
            if row_idx == 0:
                ax.set_title(domain, fontweight="bold", fontsize=10, pad=10)

    legend_handles = [
        Patch(facecolor=COLOR_PERFECT, edgecolor=COLOR_PERFECT, label="Perfect"),
        Patch(facecolor=COLOR_IMPERFECT, edgecolor=COLOR_IMPERFECT, label="Imperfect"),
        plt.Line2D([0], [0], color="#444444", linestyle="--", linewidth=0.9, label="1:1"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, 0.02),
    )

    figure_name = "stationarity_coefficients" if not suffix else f"stationarity_coefficients_{suffix}"
    stem = cc.pdf_stem(output_dir / figure_name, grid)
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {stem}.pdf")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def neighbour_self_check() -> None:
    """KD-tree neighbour order on a tiny synthetic grid. No project data."""
    lat = np.array([0.0, 1.0])
    lon = np.array([10.0, 11.0])
    pred_lat, pred_lon = np.meshgrid(lat, lon, indexing="ij")
    tgt_lat = np.array([[0.0]])
    tgt_lon = np.array([[10.0]])
    iy, ix, dist = nearest_predictor_indices(pred_lat, pred_lon, tgt_lat, tgt_lon, 4)
    first = (int(iy[0, 0, 0]), int(ix[0, 0, 0]))
    if first != (0, 0):
        raise AssertionError(f"nearest node should be the co-located cell, got {first}")
    if not np.isclose(dist[0, 0, 0], 0.0, atol=1e-6):
        raise AssertionError(f"co-located distance should be 0, got {dist[0, 0, 0]}")
    got = {(int(iy[0, 0, rank]), int(ix[0, 0, rank])) for rank in range(4)}
    if got != {(0, 0), (0, 1), (1, 0), (1, 1)}:
        raise AssertionError(f"expected all four nodes, got {got}")
    second = (int(iy[0, 0, 1]), int(ix[0, 0, 1]))
    if second != (0, 1):
        raise AssertionError(f"equal-distance tie should prefer the smaller flat index, got {second}")
    print("neighbour_self_check OK", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "figs")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=SHARED_CACHE,
        help="Shared ESD cache (cc_signals.csv / cc_references.csv)",
    )
    parser.add_argument(
        "--local-cache-dir",
        type=Path,
        default=LOCAL_CACHE,
        help="Oracle signals and coefficient NetCDFs",
    )
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--mlbenchmark-root", type=Path, default=None)
    parser.add_argument(
        "--domains",
        nargs="+",
        choices=DOMAINS,
        default=None,
        metavar="DOMAIN",
        help="Domain subset (default: all)",
    )
    parser.add_argument(
        "--no-outlier-filter",
        action="store_true",
        help="Plot all model signals including outliers",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Refit the selected oracle even if its local cache exists",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Plot from local cache only (do not read predictor/target NetCDFs)",
    )
    parser.add_argument(
        "--pr-model",
        choices=("linear", "glm"),
        default="linear",
        help=(
            "Precipitation model. tasmax is always a ridge regression. "
            "glm is the Bernoulli–Gamma model (default: linear)."
        ),
    )
    parser.add_argument(
        "--glm-simulate",
        action="store_true",
        help="Stochastic Bernoulli–Gamma draws. Requires --pr-model glm. Default is deterministic.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Worker threads for per-cell fits (default: 1). Use OMP_NUM_THREADS=1 alongside it.",
    )
    parser.add_argument(
        "--n-neighbours",
        type=int,
        choices=(1, 4),
        default=1,
        help=(
            "Predictor nodes used at each target cell. "
            "1 keeps the co-located or bilinear value. "
            "4 uses the four nearest predictor-grid points as separate features."
        ),
    )
    parser.add_argument(
        "--apply-perfect-model",
        action="store_true",
        help=(
            "Recompute imperfect climate-change signals by applying the "
            "perfect-predictor training fit. Does not refit or rewrite coefficients."
        ),
    )
    parser.add_argument(
        "--variables",
        choices=VARIABLE_CHOICES,
        default="all",
        help=(
            "Rows of Figure A: all four metrics (default), or only tas / pr. "
            "A subset adds _tas / _pr to the PDF name and skips Figure B."
        ),
    )
    parser.add_argument(
        "--humidity",
        choices=HUMIDITY_CHOICES,
        default="q",
        help=(
            "Humidity predictors: specific humidity q (default) or relative "
            "humidity rh derived from q and t at each level. rh adds _rh to cache names."
        ),
    )
    parser.add_argument(
        "--standardise-ridge",
        action="store_true",
        help=(
            "Standardise ridge predictors per cell before fitting (penalty "
            "1e-3 * n, as in the GLM). Adds _std to cache names."
        ),
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=CONDITIONS,
        default=list(CONDITIONS),
        help=(
            "Conditions to fit (default: all). Fitting only perfect and then "
            "running --apply-perfect-model fills the imperfect signals; "
            "Figure B then lacks the imperfect fit."
        ),
    )
    cc.add_grid_argument(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.glm_simulate and args.pr_model != "glm":
        raise SystemExit("--glm-simulate requires --pr-model glm")
    if args.apply_perfect_model and args.plot_only:
        raise SystemExit("--apply-perfect-model cannot be combined with --plot-only")
    if args.n_jobs < 1:
        raise SystemExit("--n-jobs must be >= 1")
    configure_predictors(args.humidity, args.standardise_ridge)
    options = {"humidity": args.humidity, "standardise_ridge": args.standardise_ridge}
    suffix = variant_suffix(args.pr_model, args.n_neighbours, args.glm_simulate, **options)
    oracle_label = oracle_legend_label(
        args.pr_model, args.n_neighbours, args.glm_simulate, **options,
    )
    if args.variables == "tas":
        # tasmax is always the ridge, whatever the precipitation model.
        oracle_label = oracle_legend_label("linear", args.n_neighbours, False, **options)
    variant = suffix or "linear"
    domains = cc.resolve_domains(args.domains)
    data_root, _staging, _catalog = cc.default_paths()
    data_root = args.data_root or data_root
    mlbenchmark_root = args.mlbenchmark_root or cc.default_mlbenchmark_path()

    print(
        f"Loading area-mean cache from {args.cache_dir} "
        f"(grid={args.grid}, oracle={variant}) …",
        flush=True,
    )
    rows, references = cc.read_area_mean_cache(args.cache_dir, grid=args.grid)
    rows = cc.filter_by_configured_models(rows)
    selected = cc.resolve_models(None)
    if selected is not None:
        print(f"Model filter (config.yaml): {len(selected)} model(s)", flush=True)
    if not rows:
        raise RuntimeError("No model signals in cache; run analyses/ESD/cache/build_cache.py first.")

    if args.domains is not None:
        plot_domains = domains
        rows = [r for r in rows if r["domain"] in plot_domains]
        references = {k: v for k, v in references.items() if k[0] in plot_domains}
    else:
        plot_domains = tuple(dict.fromkeys(row["domain"] for row in rows)) or domains

    if args.apply_perfect_model:
        if not data_root.exists():
            raise FileNotFoundError(f"Data root not found: {data_root}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            apply_perfect_model(
                data_root, mlbenchmark_root, plot_domains, args.local_cache_dir,
                pr_model=args.pr_model, n_neighbours=args.n_neighbours,
                simulate=args.glm_simulate, n_jobs=args.n_jobs, suffix=suffix,
            )
    elif args.plot_only:
        if not cache_is_complete(args.local_cache_dir, plot_domains, suffix):
            raise RuntimeError(
                f"Incomplete oracle cache ({variant}) in {args.local_cache_dir}. "
                "Run without --plot-only to compute."
            )
        print(f"Loading oracle cache from {args.local_cache_dir} ({variant}) …", flush=True)
    elif not args.force and cache_is_complete(args.local_cache_dir, plot_domains, suffix):
        print(
            f"Oracle cache present in {args.local_cache_dir} ({variant}); loading "
            f"(--force to recompute).",
            flush=True,
        )
    else:
        if not data_root.exists():
            raise FileNotFoundError(f"Data root not found: {data_root}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            new_all, new_land, new_meta = compute_all(
                data_root, mlbenchmark_root, plot_domains, args.local_cache_dir,
                pr_model=args.pr_model, n_neighbours=args.n_neighbours,
                simulate=args.glm_simulate, n_jobs=args.n_jobs, suffix=suffix,
                conditions=tuple(args.conditions),
            )
        all_path = oracle_csv_path(args.local_cache_dir, cc.GRID_ALL, suffix)
        land_path = oracle_csv_path(args.local_cache_dir, cc.GRID_LAND, suffix)
        merged_all = upsert_rows(read_oracle_csv(all_path), new_all, plot_domains)
        merged_land = upsert_rows(read_oracle_csv(land_path), new_land, plot_domains)
        merged_meta = upsert_meta(read_csv_rows(args.local_cache_dir / CACHE_META), new_meta)
        write_csv(all_path, merged_all, ORACLE_FIELDS)
        write_csv(land_path, merged_land, ORACLE_FIELDS)
        write_csv(args.local_cache_dir / CACHE_META, merged_meta, META_FIELDS)
        print(f"Wrote oracle cache to {args.local_cache_dir} ({variant})", flush=True)

    oracle_rows = read_oracle_csv(oracle_csv_path(args.local_cache_dir, args.grid, suffix))
    oracle = oracle_dict(oracle_rows)

    generate_signal_figure(
        rows,
        references,
        oracle,
        args.output_dir,
        domains=plot_domains,
        filter_outliers=not args.no_outlier_filter,
        grid=args.grid,
        suffix=suffix,
        oracle_label=oracle_label,
        variables=args.variables,
    )
    if args.variables != "all":
        return
    generate_coefficient_figure(
        args.local_cache_dir,
        args.output_dir,
        domains=plot_domains,
        grid=args.grid,
        suffix=suffix,
        pr_model=args.pr_model,
    )


if __name__ == "__main__":
    main()
