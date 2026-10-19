"""Shared climate-change signal helpers for ESD figures.

Preserves the exact area-mean formulas from fig02_cc_signal and the exact
spatial formulas from fig05_spatial_cc_bias so migrated figures stay identical.
"""

from __future__ import annotations

import csv
import hashlib
import importlib
import json
import sys
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import xarray as xr
import yaml

CACHE_DIR = Path(__file__).resolve().parent
ESD_DIR = CACHE_DIR.parent
ROOT = ESD_DIR.parents[1]  # analyses/ESD -> analyses -> repo root
CONFIG_PATH = ESD_DIR / "config.yaml"

sys.path.insert(0, str(ROOT / "src"))

from cordex_bench_eval.mappings import GCM_TRAIN, PERIOD_DATES  # noqa: E402

DOMAINS = ("ALPS", "NZ", "SA")
DOMAIN_DIRS = {d: f"{d}_Domain" for d in DOMAINS}

DOMAINS_FILTER: tuple[str, ...] | None = None
# Optional in-code override (CLI / config.yaml take precedence in resolve_models).
MODELS_FILTER: tuple[str, ...] | None = None

EXPERIMENT = "ESD_pseudo_reality"
FUTURE_PERIODS = ("mid_century", "end_century")
BIAS_PERIODS = ("historical", "mid_century", "end_century")
CONDITIONS = ("perfect", "imperfect")
MEMBER_DIMS = ("member", "members", "realization", "ensemble")
DEFAULT_N_MEMBERS = 5

DEFAULT_EXCLUDED_MODELS = frozenset({
    "CorrDiff-TW1_NTNU-CWA",
    "Prithvi-UNet-orog_old",
})
# Kept for callers; prefer excluded_models() so config.yaml is honoured.
EXCLUDED_MODELS = set(DEFAULT_EXCLUDED_MODELS)

GENERATIVE_BASES = {
    "ResGAN", "ResGAN-v2", "FlowMatching-v1", "CorrDiff-TW1",
    "CorrDiff-TW1_NTNU-CWA", "spaGAN", "ViT-IFCAv1", "EnScale", "EnScale-linex",
    "DeepESDcrps_IFCAv2", "ParamDiffusion-orog", "RCMGEM-mv-orog",
    "RCMFlow-orog", "UiBCorrDiff-orog",
}
DETERMINISTIC_BASES = {
    "DetUNet", "DetUNet-v2", "Rossby-UNet", "Prithvi-UNet",
    "DeepESD-IFCAv1", "ANN", "CNRM-UNeT",
    "DeepESD_IDL", "ParamUNET", "DeepSensor", "XGBoost_IDL", "GNN4CD-orog",
}

CACHE_SIGNALS = "cc_signals.csv"
CACHE_REFERENCES = "cc_references.csv"
CACHE_SIGNALS_MEMBERS = "cc_signals_members.csv"
CACHE_BIAS_ABS_MEAN = "bias_abs_mean.csv"
CACHE_SIGNALS_LAND = "cc_signals_land.csv"
CACHE_REFERENCES_LAND = "cc_references_land.csv"
CACHE_BIAS_ABS_MEAN_LAND = "bias_abs_mean_land.csv"

GRID_ALL = "all"
GRID_LAND = "land"
GRID_CHOICES = (GRID_ALL, GRID_LAND)
TASMAX_METRIC_KEYS = frozenset({"mean_tasmax", "txx"})
TASMAX_VARIABLES = frozenset({"tasmax"})
DEFAULT_MASK_DIR = ESD_DIR / "land-sea-mask" / "masks"

OUTLIER_IQR_FACTOR = 3.0
OUTLIER_MIN_DELTA: dict[str, float] = {
    "mean_tasmax": 12.0,
    "txx": 12.0,
    "mean_pr": 40.0,
    "rx1day": 40.0,
}


@dataclass(frozen=True)
class MetricSpec:
    key: str
    variable: str
    index_kind: str  # "mean" | "extreme"
    relative: bool
    ylabel: str
    title: str
    cbar_label: str


METRICS: tuple[MetricSpec, ...] = (
    MetricSpec(
        "mean_tasmax", "tasmax", "mean", False,
        r"$\Delta$ Mean Tasmax [K]", "Δmean tasmax", r"$\Delta$mean tasmax [K]",
    ),
    MetricSpec(
        "txx", "tasmax", "extreme", False,
        r"$\Delta$ TXx [K]", "ΔTXx", r"$\Delta$TXx [K]",
    ),
    MetricSpec(
        "mean_pr", "pr", "mean", True,
        r"$\Delta$ Mean Pr. [%]", "Δmean pr", r"$\Delta$mean pr [%]",
    ),
    MetricSpec(
        "rx1day", "pr", "extreme", True,
        r"$\Delta$ Rx1day [%]", "ΔRx1day", r"$\Delta$Rx1day [%]",
    ),
)


@dataclass(frozen=True)
class BiasMetricSpec:
    key: str
    variable: str
    index_fn: str  # dotted path under evaluation.indices
    member_handling: str  # mean | member_mean
    ylabel: str
    title: str


BIAS_METRICS: tuple[BiasMetricSpec, ...] = (
    BiasMetricSpec(
        "mean_tasmax", "tasmax", "evaluation.indices.mean", "mean",
        r"Bias Mean [K]", "Bias Mean",
    ),
    BiasMetricSpec(
        "txx", "tasmax", "evaluation.indices.txx", "member_mean",
        r"Bias TXx [K]", "Bias TXx",
    ),
    BiasMetricSpec(
        "sdii", "pr", "evaluation.indices.sdii", "member_mean",
        r"Bias SDII [mm d$^{-1}$]", "Bias SDII",
    ),
    BiasMetricSpec(
        "rx1day", "pr", "evaluation.indices.rx1day", "member_mean",
        r"Bias Rx1day [mm d$^{-1}$]", "Bias Rx1day",
    ),
)


@dataclass
class DomainMetricCache:
    domain: str
    metric_key: str
    truth_signal: xr.DataArray
    pred_perfect: xr.DataArray
    pred_imperfect: xr.DataArray
    models_perfect: list[str]
    models_imperfect: list[str]


def default_paths() -> tuple[Path, Path, Path]:
    config_path = ROOT / "configs" / "config.json"
    with config_path.open() as fh:
        cfg = json.load(fh)
    return (
        Path(cfg["groundtruth_path"]),
        Path(cfg["staging_path"]),
        Path(cfg["catalog_path"]),
    )


def default_mlbenchmark_path() -> Path:
    config_path = ROOT / "configs" / "config.json"
    with config_path.open() as fh:
        cfg = json.load(fh)
    return Path(cfg.get("mlbenchmark_path", ROOT.parent / "ml-benchmark"))


def setup_ml_benchmark(mlbenchmark_path: Path | None = None) -> Path:
    """Ensure ml-benchmark root is on sys.path so ``evaluation`` imports work."""
    bench_root = (mlbenchmark_path or default_mlbenchmark_path()).expanduser().resolve()
    if str(bench_root) not in sys.path:
        sys.path.insert(0, str(bench_root))
    return bench_root


@lru_cache(maxsize=4)
def load_esd_config(path: str | None = None) -> dict:
    """Load analyses/ESD/config.yaml (models + exclude)."""
    cfg_path = Path(path) if path is not None else CONFIG_PATH
    if not cfg_path.is_file():
        return {"models": [], "exclude": sorted(DEFAULT_EXCLUDED_MODELS)}
    with cfg_path.open() as fh:
        raw = yaml.safe_load(fh) or {}
    models = raw.get("models") or []
    if not isinstance(models, list):
        raise ValueError(f"{cfg_path}: 'models' must be a list of catalog names")
    exclude = raw.get("exclude")
    if exclude is None:
        exclude = sorted(DEFAULT_EXCLUDED_MODELS)
    if not isinstance(exclude, list):
        raise ValueError(f"{cfg_path}: 'exclude' must be a list of catalog names")
    return {"models": [str(m) for m in models], "exclude": [str(m) for m in exclude]}


def excluded_models() -> set[str]:
    return set(load_esd_config()["exclude"])


def load_catalog_models(catalog_path: Path) -> list[dict]:
    raw = json.loads(catalog_path.read_text())
    skip = excluded_models()
    models = []
    for entry in raw.get("entries", []):
        name = entry["name"]
        if name in skip:
            continue
        extra = entry.get("extra", {})
        models.append({
            "name": name,
            "uses_orography": extra.get("uses_orography", "false") == "true",
            "probabilistic": extra.get("probabilistic", "false") == "true",
        })
    return sorted(models, key=lambda item: item["name"].lower())


def base_model_name(name: str) -> str:
    aliases = {
        "deepsensor_bas": "DeepSensor",
        "deepsensor_orog_bas": "DeepSensor-orog",
    }
    if name in aliases:
        return aliases[name]
    if name.endswith("-orog"):
        return name[:-5]
    if name.endswith("_orog"):
        return name[:-5]
    return name


@lru_cache(maxsize=1)
def _catalog_probabilistic_by_name() -> dict[str, bool]:
    _, _, catalog_path = default_paths()
    raw = json.loads(catalog_path.read_text())
    return {
        entry["name"]: entry.get("extra", {}).get("probabilistic", "false") == "true"
        for entry in raw.get("entries", [])
    }


def model_class(name: str, *, probabilistic: bool | None = None) -> str:
    base = base_model_name(name)
    if base in GENERATIVE_BASES or name in GENERATIVE_BASES:
        return "generative"
    if base in DETERMINISTIC_BASES or name in DETERMINISTIC_BASES:
        return "deterministic"
    if name == "ParamUNET":
        return "deterministic"
    if probabilistic is None:
        probabilistic = _catalog_probabilistic_by_name().get(name, False)
    return "generative" if probabilistic else "deterministic"


def resolve_domains(cli_domains: list[str] | None) -> tuple[str, ...]:
    if cli_domains is not None:
        selected = tuple(cli_domains)
    elif DOMAINS_FILTER is not None:
        selected = DOMAINS_FILTER
    else:
        return DOMAINS
    unknown = set(selected) - set(DOMAINS)
    if unknown:
        raise ValueError(f"Unknown domain(s): {sorted(unknown)}; choose from {DOMAINS}")
    return selected


def resolve_models(cli_models: list[str] | None) -> list[str] | None:
    """Return selected model names, or None for all catalog models.

    Priority: CLI ``--models`` > in-code ``MODELS_FILTER`` > ``config.yaml``.
    An empty ``models:`` list in the config means all (minus exclude).
    """
    if cli_models is not None:
        return list(cli_models)
    if MODELS_FILTER is not None:
        return list(MODELS_FILTER)
    configured = load_esd_config()["models"]
    if configured:
        return list(configured)
    return None


def filter_by_configured_models(
    rows: list[dict],
    *,
    model_key: str = "model",
    cli_models: list[str] | None = None,
) -> list[dict]:
    """Keep rows whose model is in the active selection (config / CLI)."""
    selected = resolve_models(cli_models)
    skip = excluded_models()
    selected_set = set(selected) if selected is not None else None
    out: list[dict] = []
    for row in rows:
        name = row[model_key]
        if name in skip:
            continue
        if selected_set is not None and name not in selected_set:
            continue
        out.append(row)
    return out


def truth_path(data_root: Path, domain: str, period: str) -> Path:
    gcm = GCM_TRAIN[domain]
    years = PERIOD_DATES[period]
    return data_root / f"{domain}_domain/test/{period}/target" / f"pr_tasmax_{gcm}_{years}.nc"


def prediction_path(staging_root: Path, model: str, domain: str, period: str, condition: str) -> Path:
    gcm = GCM_TRAIN[domain]
    years = PERIOD_DATES[period]
    return (
        staging_root / model / DOMAIN_DIRS[domain] / EXPERIMENT / period / condition
        / f"Predictions_pr_tasmax_{gcm}_{years}.nc"
    )


def _member_dim(da: xr.DataArray) -> str | None:
    for name in MEMBER_DIMS:
        if name in da.dims:
            return name
    return None


def _normalise_units(da: xr.DataArray, variable: str, *, domain: str, is_truth: bool) -> xr.DataArray:
    if variable == "tasmax":
        try:
            if float(da.max(skipna=True)) > 150:
                da = da - 273.15
                da.attrs["units"] = "degC"
        except ValueError:
            pass
    elif variable == "pr" and is_truth and domain == "SA":
        try:
            if float(da.max(skipna=True)) < 1.0:
                da = da * 86400.0
                da.attrs["units"] = "mm day-1"
        except ValueError:
            pass
    return da


def open_variable(path: Path, variable: str, *, domain: str, is_truth: bool) -> xr.DataArray:
    ds = xr.open_dataset(path)
    da = _normalise_units(ds[variable], variable, domain=domain, is_truth=is_truth)
    ds.close()
    return da


def _metric_by_key(key: str) -> MetricSpec:
    for metric in METRICS:
        if metric.key == key:
            return metric
    raise KeyError(key)


def tasmax_metrics() -> tuple[MetricSpec, ...]:
    return tuple(metric for metric in METRICS if metric.key in TASMAX_METRIC_KEYS)


def tasmax_bias_metrics() -> tuple[BiasMetricSpec, ...]:
    return tuple(metric for metric in BIAS_METRICS if metric.key in TASMAX_METRIC_KEYS)


def metric_uses_land(metric_key: str, grid: str = GRID_ALL) -> bool:
    """Land mask applies only to tasmax metrics when ``grid='land'``."""
    return grid == GRID_LAND and metric_key in TASMAX_METRIC_KEYS


def variable_uses_land(variable: str, grid: str = GRID_ALL) -> bool:
    """Land mask applies only to tasmax when ``grid='land'``."""
    return grid == GRID_LAND and variable in TASMAX_VARIABLES


def add_grid_argument(parser) -> None:
    parser.add_argument(
        "--grid",
        choices=GRID_CHOICES,
        default=GRID_ALL,
        help=(
            "all: every grid point (default). "
            "land: tasmax over land only; precipitation stays all-grid."
        ),
    )


def pdf_stem(base: Path, grid: str = GRID_ALL) -> Path:
    """Return a PDF stem; append ``_land`` when ``grid='land'``."""
    return Path(f"{base}_land") if grid == GRID_LAND else Path(base)


@lru_cache(maxsize=8)
def _load_landsea_mask_raw(domain: str, mask_dir: str) -> np.ndarray:
    path = Path(mask_dir) / f"{domain.lower()}_landsea.nc"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing land-sea mask {path}. "
            f"Run analyses/ESD/land-sea-mask/generate_mask.py first.",
        )
    with xr.open_dataset(path) as ds:
        if "landsea" not in ds:
            raise KeyError(f"{path}: no 'landsea' variable")
        land = np.squeeze(np.asarray(ds["landsea"].values))
    if land.ndim != 2:
        raise ValueError(f"{path}: expected 2-D landsea, got shape {land.shape}")
    return land > 0


def load_landsea_mask(domain: str, mask_dir: Path | None = None) -> np.ndarray:
    """Boolean 2-D mask (True = land) for an ESD domain."""
    resolved = Path(mask_dir) if mask_dir is not None else DEFAULT_MASK_DIR
    return _load_landsea_mask_raw(domain.upper(), str(resolved))


def land_mask_for_shape(
    domain: str,
    spatial_shape: tuple[int, int],
    mask_dir: Path | None = None,
) -> np.ndarray:
    land = load_landsea_mask(domain, mask_dir=mask_dir)
    if land.shape == spatial_shape:
        return land
    if land.shape == (spatial_shape[1], spatial_shape[0]):
        return land.T
    raise ValueError(
        f"{domain} land-sea mask shape {land.shape} does not match "
        f"spatial shape {spatial_shape}. Use land_mask_for_field() to regrid.",
    )


def _coord_name(da: xr.DataArray, candidates: tuple[str, ...]) -> str | None:
    for name in candidates:
        if name in da.coords or name in da.dims:
            return name
    return None


@lru_cache(maxsize=16)
def _interp_land_mask(
    domain: str,
    mask_dir: str,
    lat_values: tuple[float, ...],
    lon_values: tuple[float, ...],
) -> np.ndarray:
    path = Path(mask_dir) / f"{domain.lower()}_landsea.nc"
    with xr.open_dataset(path) as ds:
        land = ds["landsea"].squeeze(drop=True)
        mask_lat = _coord_name(land, ("lat", "latitude", "y"))
        mask_lon = _coord_name(land, ("lon", "longitude", "x"))
        if mask_lat is None or mask_lon is None:
            raise ValueError(f"{path}: cannot find lat/lon on landsea")
        aligned = land.interp(
            {mask_lat: np.asarray(lat_values), mask_lon: np.asarray(lon_values)},
            method="nearest",
        )
        values = np.squeeze(np.asarray(aligned.values))
    if values.ndim != 2:
        raise ValueError(
            f"{domain}: interpolated land mask has shape {values.shape}, expected 2-D",
        )
    return values > 0


def land_mask_for_field(
    field: xr.DataArray,
    domain: str,
    mask_dir: Path | None = None,
) -> np.ndarray:
    y_dim, x_dim = _spatial_dims(field)
    target_shape = (int(field.sizes[y_dim]), int(field.sizes[x_dim]))
    resolved = Path(mask_dir) if mask_dir is not None else DEFAULT_MASK_DIR
    try:
        return land_mask_for_shape(domain, target_shape, mask_dir=resolved)
    except ValueError:
        pass

    lat_name = _coord_name(field, ("lat", "latitude", y_dim))
    lon_name = _coord_name(field, ("lon", "longitude", x_dim))
    if lat_name is None or lon_name is None:
        raise ValueError(
            f"{domain}: cannot regrid land-sea mask; field has no lat/lon "
            f"and mask shape does not match {target_shape}",
        )
    lat = np.asarray(field[lat_name].values)
    lon = np.asarray(field[lon_name].values)
    if lat.ndim != 1 or lon.ndim != 1:
        raise ValueError(
            f"{domain}: land-mask regrid needs 1-D lat/lon, got "
            f"lat{lat.shape} lon{lon.shape}",
        )
    land = _interp_land_mask(
        domain.upper(),
        str(resolved),
        tuple(float(v) for v in lat),
        tuple(float(v) for v in lon),
    )
    if land.shape != target_shape:
        if land.shape == (target_shape[1], target_shape[0]):
            land = land.T
        else:
            raise ValueError(
                f"{domain}: interpolated mask {land.shape} != field {target_shape}",
            )
    return land


def apply_land_mask_values(values: np.ndarray, land: np.ndarray) -> np.ndarray:
    """Set sea cells to NaN on the last two axes."""
    out = np.asarray(values, dtype=float).copy()
    if out.shape[-2:] != land.shape:
        raise ValueError(
            f"Mask shape {land.shape} does not match spatial tail {out.shape[-2:]}",
        )
    out[..., ~np.asarray(land, dtype=bool)] = np.nan
    return out


# ---------------------------------------------------------------------------
# Area-mean CC signal (exact fig02 formulas)
# ---------------------------------------------------------------------------
def _extreme_index(da: xr.DataArray) -> xr.DataArray:
    annual_max = da.groupby("time.year").max("time")
    return annual_max.mean("year", skipna=True)


def spatial_index(da: xr.DataArray, *, index_kind: str) -> xr.DataArray:
    """Return a spatial index field; retain any ensemble member dimension."""
    mdim = _member_dim(da)
    if index_kind == "mean":
        return da.mean("time", skipna=True)

    if mdim is None:
        return _extreme_index(da)

    member_fields = [
        _extreme_index(da.isel({mdim: idx}))
        for idx in range(da.sizes[mdim])
    ]
    return xr.concat(member_fields, dim=mdim)


def area_mean(field: xr.DataArray, land_mask: np.ndarray | None = None) -> float:
    vals = np.asarray(field.values, dtype=float)
    if land_mask is not None:
        vals = apply_land_mask_values(vals, land_mask)
    vals = vals.ravel()
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan")
    return float(np.mean(vals))


def _cc_signal_one(
    hist_field: xr.DataArray,
    fut_field: xr.DataArray,
    *,
    relative: bool,
    land_mask: np.ndarray | None = None,
) -> float:
    if relative:
        signal = 100.0 * (fut_field - hist_field) / hist_field
    else:
        signal = fut_field - hist_field
    return area_mean(signal, land_mask=land_mask)


def _aligned_member_dim(
    hist_field: xr.DataArray,
    fut_field: xr.DataArray,
) -> tuple[str, int] | None:
    """Return (member_dim, n_members) when both fields share a member axis."""
    mdim = _member_dim(hist_field) or _member_dim(fut_field)
    if mdim is None:
        return None
    n_hist = hist_field.sizes.get(mdim)
    n_fut = fut_field.sizes.get(mdim)
    if n_hist is None or n_fut is None or n_hist != n_fut:
        raise ValueError(
            f"Member dimension '{mdim}' mismatch between historical and future "
            f"fields ({n_hist} vs {n_fut}).",
        )
    return mdim, int(n_hist)


def cc_signal_deltas_by_member(
    hist_field: xr.DataArray,
    fut_field: xr.DataArray,
    *,
    relative: bool,
    land_mask: np.ndarray | None = None,
) -> list[tuple[int, float]]:
    """Per-member area-mean CC signals as (member_index, signal).

    Returns an empty list when there is no ensemble member dimension.
    """
    aligned = _aligned_member_dim(hist_field, fut_field)
    if aligned is None:
        return []
    mdim, n_members = aligned
    return [
        (
            idx,
            _cc_signal_one(
                hist_field.isel({mdim: idx}),
                fut_field.isel({mdim: idx}),
                relative=relative,
                land_mask=land_mask,
            ),
        )
        for idx in range(n_members)
    ]


def cc_signal_delta(
    hist_field: xr.DataArray,
    fut_field: xr.DataArray,
    *,
    relative: bool,
    land_mask: np.ndarray | None = None,
) -> float:
    """Area-mean CC signal; for ensembles, mean of per-member signals."""
    member_signals = [
        signal for _, signal in cc_signal_deltas_by_member(
            hist_field, fut_field, relative=relative, land_mask=land_mask,
        )
    ]
    if not member_signals:
        return _cc_signal_one(
            hist_field, fut_field, relative=relative, land_mask=land_mask,
        )
    clean = [v for v in member_signals if np.isfinite(v)]
    if not clean:
        return float("nan")
    return float(np.mean(clean))


# ---------------------------------------------------------------------------
# Spatial CC signal (exact fig05 formulas)
# ---------------------------------------------------------------------------
def _spatial_dims(da: xr.DataArray) -> tuple[str, str]:
    for y_name, x_name in (("y", "x"), ("lat", "lon"), ("latitude", "longitude")):
        if y_name in da.dims and x_name in da.dims:
            return y_name, x_name
    raise ValueError(f"Cannot infer spatial dims from {da.dims}")


def _canonicalize_spatial(da: xr.DataArray) -> xr.DataArray:
    y_dim, x_dim = _spatial_dims(da)
    leading = [dim for dim in da.dims if dim not in {y_dim, x_dim}]
    return da.transpose(*leading, y_dim, x_dim)


def _extreme_index_field(da: xr.DataArray) -> xr.DataArray:
    annual_max = da.groupby("time.year").max("time")
    return annual_max.mean("year", skipna=True)


def spatial_index_field(da: xr.DataArray, *, index_kind: str) -> xr.DataArray:
    mdim = _member_dim(da)
    if index_kind == "mean":
        if mdim is not None:
            da = da.mean(mdim, skipna=True)
        return _canonicalize_spatial(da.mean("time", skipna=True))

    if mdim is None:
        return _canonicalize_spatial(_extreme_index_field(da))

    member_fields = []
    for idx in range(da.sizes[mdim]):
        member_fields.append(_extreme_index_field(da.isel({mdim: idx})))
    stacked = xr.concat(member_fields, dim="stacked_member")
    return _canonicalize_spatial(stacked.mean("stacked_member", skipna=True))


def spatial_index_field_by_member(da: xr.DataArray, *, index_kind: str) -> xr.DataArray | None:
    """Spatial index retaining the ensemble member dimension (coord name ``member``).

    Returns None when ``da`` has no member axis.
    """
    mdim = _member_dim(da)
    if mdim is None:
        return None

    member_fields = []
    for idx in range(da.sizes[mdim]):
        slice_i = da.isel({mdim: idx}, drop=True)
        if index_kind == "mean":
            field_i = slice_i.mean("time", skipna=True)
        else:
            field_i = _extreme_index_field(slice_i)
        member_fields.append(
            _canonicalize_spatial(field_i).expand_dims(member=[idx]),
        )
    return xr.concat(member_fields, dim="member")


def cc_signal_field(hist_field: xr.DataArray, fut_field: xr.DataArray, *, relative: bool) -> xr.DataArray:
    if relative:
        denom = hist_field.where(hist_field > 0.1)
        signal = 100.0 * (fut_field - hist_field) / denom
    else:
        signal = fut_field - hist_field
    return _canonicalize_spatial(signal)


def cc_signal_fields_by_member(
    hist_field: xr.DataArray,
    fut_field: xr.DataArray,
    *,
    relative: bool,
) -> xr.DataArray | None:
    """Per-member spatial CC signals with dims (member, y, x). None if no members."""
    aligned = _aligned_member_dim(hist_field, fut_field)
    if aligned is None:
        return None
    mdim, n_members = aligned
    member_fields = []
    for idx in range(n_members):
        signal_i = cc_signal_field(
            hist_field.isel({mdim: idx}, drop=True),
            fut_field.isel({mdim: idx}, drop=True),
            relative=relative,
        )
        member_fields.append(signal_i.expand_dims(member=[idx]))
    return xr.concat(member_fields, dim="member")


def align_to_reference(pred: xr.DataArray, reference: xr.DataArray, *, domain: str) -> xr.DataArray:
    pred = _canonicalize_spatial(pred)
    reference = _canonicalize_spatial(reference)
    y_dim, x_dim = _spatial_dims(reference)

    ref_y = reference.coords[y_dim]
    ref_x = reference.coords[x_dim]
    same_grid_shape = (
        pred.sizes.get(y_dim) == reference.sizes.get(y_dim)
        and pred.sizes.get(x_dim) == reference.sizes.get(x_dim)
    )

    if ref_y.ndim == 1 and ref_x.ndim == 1:
        try:
            pred = pred.sel({y_dim: ref_y.values, x_dim: ref_x.values}, method="nearest")
        except Exception as exc:
            warnings.warn(
                f"Nearest-neighbour alignment failed for {domain}; using xarray.align: {exc}",
            )
    elif not same_grid_shape:
        warnings.warn(
            f"Grid shape mismatch for {domain} "
            f"({y_dim}×{x_dim} {pred.sizes.get(y_dim)}×{pred.sizes.get(x_dim)} vs "
            f"{reference.sizes.get(y_dim)}×{reference.sizes.get(x_dim)}); using xarray.align.",
        )

    pred, _ = xr.align(pred, reference, join="inner")
    return _canonicalize_spatial(pred)


# ---------------------------------------------------------------------------
# Area-mean CSV cache I/O
# ---------------------------------------------------------------------------
# Combined files (single-process full run) and per-domain shards (parallel runs):
#   cc_signals.csv / cc_references.csv
#   cc_signals_{domain}.csv / cc_references_{domain}.csv
SIGNAL_FIELDNAMES = [
    "model", "model_class", "uses_orography",
    "domain", "metric", "period", "condition", "signal",
]
REFERENCE_FIELDNAMES = ["domain", "metric", "period", "reference"]


def area_mean_cache_paths(
    cache_dir: Path, grid: str = GRID_ALL,
) -> tuple[Path, Path]:
    if grid == GRID_LAND:
        return cache_dir / CACHE_SIGNALS_LAND, cache_dir / CACHE_REFERENCES_LAND
    return cache_dir / CACHE_SIGNALS, cache_dir / CACHE_REFERENCES


def area_mean_shard_paths(
    cache_dir: Path, domain: str, grid: str = GRID_ALL,
) -> tuple[Path, Path]:
    key = domain.lower()
    if grid == GRID_LAND:
        return (
            cache_dir / f"cc_signals_land_{key}.csv",
            cache_dir / f"cc_references_land_{key}.csv",
        )
    return (
        cache_dir / f"cc_signals_{key}.csv",
        cache_dir / f"cc_references_{key}.csv",
    )


def _csv_nonempty(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _domains_in_signal_rows(rows: list[dict]) -> set[str]:
    return {str(row["domain"]) for row in rows}


def _read_signal_csv(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            row["uses_orography"] = row["uses_orography"] in {"True", "true", "1"}
            row["signal"] = float(row["signal"])
            row["model_class"] = model_class(row["model"])
            rows.append(row)
    return rows


def _read_reference_csv(path: Path) -> dict[tuple[str, str, str], float]:
    references: dict[tuple[str, str, str], float] = {}
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            key = (row["domain"], row["metric"], row["period"])
            references[key] = float(row["reference"])
    return references


def area_mean_cache_is_complete(
    cache_dir: Path,
    domains: tuple[str, ...] = DOMAINS,
    grid: str = GRID_ALL,
) -> bool:
    """True if each requested domain is present via a shard or the combined CSV."""
    signal_path, ref_path = area_mean_cache_paths(cache_dir, grid=grid)
    combined_domains: set[str] = set()
    if _csv_nonempty(signal_path) and _csv_nonempty(ref_path):
        combined_domains = _domains_in_signal_rows(_read_signal_csv(signal_path))

    for domain in domains:
        shard_signal, shard_ref = area_mean_shard_paths(cache_dir, domain, grid=grid)
        if _csv_nonempty(shard_signal) and _csv_nonempty(shard_ref):
            continue
        if domain in combined_domains:
            continue
        return False
    return True


def write_area_mean_cache(
    cache_dir: Path,
    rows: list[dict],
    references: dict[tuple[str, str, str], float],
    *,
    domains: tuple[str, ...] | None = None,
    grid: str = GRID_ALL,
) -> None:
    """Write area-mean CSVs.

    With one domain (typical parallel job): write only that domain's shard files.
    With all domains: write the combined CSVs (and matching shards).
    ``grid='land'`` writes ``*_land_*`` files and never touches all-point CSVs.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    if domains is None:
        domains = tuple(sorted(_domains_in_signal_rows(rows))) or DOMAINS

    for domain in domains:
        domain_rows = [r for r in rows if r["domain"] == domain]
        domain_refs = {
            key: value for key, value in references.items() if key[0] == domain
        }
        signal_path, ref_path = area_mean_shard_paths(cache_dir, domain, grid=grid)
        with signal_path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=SIGNAL_FIELDNAMES)
            writer.writeheader()
            writer.writerows(domain_rows)
        print(f"Wrote {signal_path}")

        with ref_path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=REFERENCE_FIELDNAMES)
            writer.writeheader()
            for (dom, metric, period), value in sorted(domain_refs.items()):
                writer.writerow({
                    "domain": dom,
                    "metric": metric,
                    "period": period,
                    "reference": value,
                })
        print(f"Wrote {ref_path}")

    # Combined files when this write covers every ESD domain (single full job,
    # or convenience after the last shard). Safe: only overwrite if we have all.
    if set(domains) >= set(DOMAINS):
        signal_path, ref_path = area_mean_cache_paths(cache_dir, grid=grid)
        with signal_path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=SIGNAL_FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {signal_path}")

        with ref_path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=REFERENCE_FIELDNAMES)
            writer.writeheader()
            for (domain, metric, period), value in sorted(references.items()):
                writer.writerow({
                    "domain": domain,
                    "metric": metric,
                    "period": period,
                    "reference": value,
                })
        print(f"Wrote {ref_path}")


def _read_area_mean_cache_files(
    cache_dir: Path, grid: str,
) -> tuple[list[dict], dict[tuple[str, str, str], float]]:
    rows: list[dict] = []
    references: dict[tuple[str, str, str], float] = {}
    seen_domains: set[str] = set()

    for domain in DOMAINS:
        shard_signal, shard_ref = area_mean_shard_paths(cache_dir, domain, grid=grid)
        if _csv_nonempty(shard_signal) and _csv_nonempty(shard_ref):
            rows.extend(_read_signal_csv(shard_signal))
            references.update(_read_reference_csv(shard_ref))
            seen_domains.add(domain)

    signal_path, ref_path = area_mean_cache_paths(cache_dir, grid=grid)
    if _csv_nonempty(signal_path) and _csv_nonempty(ref_path):
        combined_rows = _read_signal_csv(signal_path)
        combined_refs = _read_reference_csv(ref_path)
        for row in combined_rows:
            if row["domain"] not in seen_domains:
                rows.append(row)
        for key, value in combined_refs.items():
            if key[0] not in seen_domains:
                references[key] = value
    return rows, references


def read_area_mean_cache(
    cache_dir: Path, grid: str = GRID_ALL,
) -> tuple[list[dict], dict[tuple[str, str, str], float]]:
    """Load area-mean cache. ``grid='land'`` stitches land tasmax + all-point precip."""
    all_rows, all_refs = _read_area_mean_cache_files(cache_dir, GRID_ALL)
    if not all_rows:
        raise FileNotFoundError(
            f"Incomplete area-mean cache in {cache_dir}. "
            f"Run analyses/ESD/cache/build_cache.py first "
            f"(optionally per domain: --domain ALPS).",
        )
    if grid != GRID_LAND:
        return all_rows, all_refs

    land_rows, land_refs = _read_area_mean_cache_files(cache_dir, GRID_LAND)
    land_rows = [r for r in land_rows if metric_uses_land(r["metric"], GRID_LAND)]
    land_refs = {
        key: value for key, value in land_refs.items()
        if metric_uses_land(key[1], GRID_LAND)
    }
    if not land_rows:
        raise FileNotFoundError(
            f"Incomplete land area-mean cache in {cache_dir}. "
            f"Run analyses/ESD/rebuild_land_cache.sh first.",
        )
    rows = land_rows + [
        r for r in all_rows if not metric_uses_land(r["metric"], GRID_LAND)
    ]
    references = dict(land_refs)
    references.update({
        key: value for key, value in all_refs.items()
        if not metric_uses_land(key[1], GRID_LAND)
    })
    return rows, references


# ---------------------------------------------------------------------------
# Per-member area-mean CC signal CSV cache (generative ensembles)
# ---------------------------------------------------------------------------
MEMBER_SIGNAL_FIELDNAMES = [
    "model", "model_class", "uses_orography",
    "domain", "metric", "period", "condition", "member", "signal",
]


def area_mean_member_cache_path(cache_dir: Path) -> Path:
    return cache_dir / CACHE_SIGNALS_MEMBERS


def area_mean_member_shard_path(cache_dir: Path, domain: str) -> Path:
    return cache_dir / f"cc_signals_members_{domain.lower()}.csv"


def area_mean_member_cache_is_complete(
    cache_dir: Path,
    domains: tuple[str, ...] = DOMAINS,
) -> bool:
    """True if each requested domain has a member-signal shard or combined CSV."""
    combined = area_mean_member_cache_path(cache_dir)
    combined_domains: set[str] = set()
    if _csv_nonempty(combined):
        combined_domains = _domains_in_signal_rows(_read_member_signal_csv(combined))

    for domain in domains:
        shard = area_mean_member_shard_path(cache_dir, domain)
        if _csv_nonempty(shard):
            continue
        if domain in combined_domains:
            continue
        return False
    return True


def _read_member_signal_csv(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            row["uses_orography"] = row["uses_orography"] in {"True", "true", "1"}
            row["member"] = int(row["member"])
            row["signal"] = float(row["signal"])
            row["model_class"] = model_class(row["model"])
            rows.append(row)
    return rows


def write_area_mean_member_cache(
    cache_dir: Path,
    rows: list[dict],
    *,
    domains: tuple[str, ...] | None = None,
) -> None:
    """Write per-member area-mean CC signal CSVs (generative models only)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    if domains is None:
        domains = tuple(sorted(_domains_in_signal_rows(rows))) or DOMAINS

    for domain in domains:
        domain_rows = [r for r in rows if r["domain"] == domain]
        path = area_mean_member_shard_path(cache_dir, domain)
        with path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=MEMBER_SIGNAL_FIELDNAMES)
            writer.writeheader()
            writer.writerows(domain_rows)
        print(f"Wrote {path} ({len(domain_rows)} rows)")

    if set(domains) >= set(DOMAINS):
        path = area_mean_member_cache_path(cache_dir)
        with path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=MEMBER_SIGNAL_FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {path} ({len(rows)} rows)")


def read_area_mean_member_cache(cache_dir: Path) -> list[dict]:
    """Load per-member area-mean signals from domain shards and/or combined CSV."""
    rows: list[dict] = []
    seen_domains: set[str] = set()

    for domain in DOMAINS:
        shard = area_mean_member_shard_path(cache_dir, domain)
        if _csv_nonempty(shard):
            rows.extend(_read_member_signal_csv(shard))
            seen_domains.add(domain)

    combined = area_mean_member_cache_path(cache_dir)
    if _csv_nonempty(combined):
        for row in _read_member_signal_csv(combined):
            if row["domain"] not in seen_domains:
                rows.append(row)

    if not rows:
        raise FileNotFoundError(
            f"Incomplete per-member area-mean cache in {cache_dir}. "
            f"Run analyses/ESD/cache/build_cache.py --members-only "
            f"(optionally per domain: --domain ALPS).",
        )
    return rows


# ---------------------------------------------------------------------------
# Spatial NetCDF cache I/O
# ---------------------------------------------------------------------------
def spatial_cache_dir(cache_dir: Path) -> Path:
    return cache_dir / "spatial"


def spatial_cache_path(cache_dir: Path, domain: str, metric_key: str, period: str) -> Path:
    return spatial_cache_dir(cache_dir) / f"{domain.lower()}_{metric_key}_{period}.nc"


def spatial_cache_is_complete(
    cache_dir: Path,
    domains: tuple[str, ...],
    metric_keys: tuple[str, ...],
    periods: tuple[str, ...] = FUTURE_PERIODS,
) -> bool:
    for domain in domains:
        for metric_key in metric_keys:
            for period in periods:
                path = spatial_cache_path(cache_dir, domain, metric_key, period)
                if not path.is_file() or path.stat().st_size == 0:
                    return False
    return True


def write_domain_cache(
    cache_dir: Path,
    domain: str,
    metric: MetricSpec,
    period: str,
    *,
    truth_signal: xr.DataArray,
    pred_perfect: dict[str, xr.DataArray],
    pred_imperfect: dict[str, xr.DataArray],
) -> None:
    out_dir = spatial_cache_dir(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = spatial_cache_path(cache_dir, domain, metric.key, period)

    models_perfect = sorted(pred_perfect)
    models_imperfect = sorted(pred_imperfect)
    y_dim, x_dim = _spatial_dims(truth_signal)

    ds_vars: dict[str, xr.DataArray] = {
        "truth_signal": truth_signal.rename("truth_signal"),
    }
    if models_perfect:
        ds_vars["pred_perfect"] = xr.concat(
            [pred_perfect[name].expand_dims(model=[name]) for name in models_perfect],
            dim="model",
        )
    if models_imperfect:
        ds_vars["pred_imperfect"] = xr.concat(
            [pred_imperfect[name].expand_dims(model=[name]) for name in models_imperfect],
            dim="model",
        )

    ds = xr.Dataset(ds_vars)
    ds.attrs.update(
        domain=domain,
        metric=metric.key,
        future_period=period,
        n_models_perfect=len(models_perfect),
        n_models_imperfect=len(models_imperfect),
        spatial_dims=f"{y_dim},{x_dim}",
    )
    ds.to_netcdf(path)
    ds.close()
    print(f"Wrote {path} ({len(models_perfect)} perfect, {len(models_imperfect)} imperfect models)")


def read_domain_cache(path: Path) -> DomainMetricCache:
    ds = xr.open_dataset(path)
    truth_signal = ds["truth_signal"].load()
    models_perfect: list[str] = []
    models_imperfect: list[str] = []
    pred_perfect = ds["pred_perfect"].load() if "pred_perfect" in ds else None
    pred_imperfect = ds["pred_imperfect"].load() if "pred_imperfect" in ds else None
    if pred_perfect is not None:
        models_perfect = [str(v) for v in pred_perfect["model"].values]
    if pred_imperfect is not None:
        models_imperfect = [str(v) for v in pred_imperfect["model"].values]
    domain = str(ds.attrs.get("domain", path.stem.split("_", 1)[0].upper()))
    metric_key = str(ds.attrs.get("metric", ""))
    if not metric_key:
        # Fallback: {domain}_{metric}_{period} with multi-token metrics.
        parts = path.stem.split("_")
        # period is last two tokens if mid/end_century
        if path.stem.endswith("_mid_century") or path.stem.endswith("_end_century"):
            period_tokens = 2
            metric_key = "_".join(parts[1:-period_tokens])
        else:
            metric_key = "_".join(parts[1:])
    ds.close()
    if pred_perfect is None:
        y_dim, x_dim = _spatial_dims(truth_signal)
        pred_perfect = xr.DataArray(
            np.empty((0, truth_signal.sizes[y_dim], truth_signal.sizes[x_dim])),
            dims=("model", y_dim, x_dim),
            coords={"model": []},
        )
    if pred_imperfect is None:
        y_dim, x_dim = _spatial_dims(truth_signal)
        pred_imperfect = xr.DataArray(
            np.empty((0, truth_signal.sizes[y_dim], truth_signal.sizes[x_dim])),
            dims=("model", y_dim, x_dim),
            coords={"model": []},
        )
    return DomainMetricCache(
        domain=domain,
        metric_key=metric_key,
        truth_signal=truth_signal,
        pred_perfect=pred_perfect,
        pred_imperfect=pred_imperfect,
        models_perfect=models_perfect,
        models_imperfect=models_imperfect,
    )


# ---------------------------------------------------------------------------
# Per-member spatial CC signal NetCDF cache (generative ensembles)
# ---------------------------------------------------------------------------
def spatial_member_cache_dir(cache_dir: Path) -> Path:
    return cache_dir / "spatial_members"


def spatial_member_cache_path(
    cache_dir: Path, domain: str, metric_key: str, period: str,
) -> Path:
    return spatial_member_cache_dir(cache_dir) / f"{domain.lower()}_{metric_key}_{period}.nc"


def spatial_member_cache_is_complete(
    cache_dir: Path,
    domains: tuple[str, ...],
    metric_keys: tuple[str, ...],
    periods: tuple[str, ...] = FUTURE_PERIODS,
) -> bool:
    for domain in domains:
        for metric_key in metric_keys:
            for period in periods:
                path = spatial_member_cache_path(cache_dir, domain, metric_key, period)
                if not path.is_file() or path.stat().st_size == 0:
                    return False
    return True


def write_spatial_member_cache(
    cache_dir: Path,
    domain: str,
    metric: MetricSpec,
    period: str,
    *,
    pred_perfect: dict[str, xr.DataArray],
    pred_imperfect: dict[str, xr.DataArray],
) -> None:
    """Write per-member spatial CC signals (dims: model, member, y, x)."""
    out_dir = spatial_member_cache_dir(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = spatial_member_cache_path(cache_dir, domain, metric.key, period)

    models_perfect = sorted(pred_perfect)
    models_imperfect = sorted(pred_imperfect)
    ds_vars: dict[str, xr.DataArray] = {}

    def _stack_models(fields: dict[str, xr.DataArray], names: list[str]) -> xr.DataArray:
        stacked = []
        for name in names:
            arr = fields[name]
            if "member" not in arr.dims:
                raise ValueError(f"{name}: expected member dimension in spatial member cache")
            stacked.append(_canonicalize_spatial(arr).expand_dims(model=[name]))
        return xr.concat(stacked, dim="model")

    if models_perfect:
        ds_vars["pred_perfect"] = _stack_models(pred_perfect, models_perfect)
    if models_imperfect:
        ds_vars["pred_imperfect"] = _stack_models(pred_imperfect, models_imperfect)

    if not ds_vars:
        # Marker file so completeness checks pass when no generative ensembles
        # are available for this domain/metric/period.
        ds = xr.Dataset(
            {"n_models": ((), 0)},
            attrs={
                "domain": domain,
                "metric": metric.key,
                "future_period": period,
                "n_models_perfect": 0,
                "n_models_imperfect": 0,
                "note": "no generative ensemble members available",
            },
        )
    else:
        sample = next(iter(ds_vars.values()))
        y_dim, x_dim = _spatial_dims(sample)
        ds = xr.Dataset(ds_vars)
        ds.attrs.update(
            domain=domain,
            metric=metric.key,
            future_period=period,
            n_models_perfect=len(models_perfect),
            n_models_imperfect=len(models_imperfect),
            spatial_dims=f"{y_dim},{x_dim}",
        )

    ds.to_netcdf(path)
    ds.close()
    print(
        f"Wrote {path} "
        f"({len(models_perfect)} perfect, {len(models_imperfect)} imperfect generative models)",
    )


def read_spatial_member_cache(path: Path) -> dict[str, xr.DataArray | list[str] | str]:
    """Load a per-member spatial CC NetCDF.

    Returns dict with keys domain, metric_key, pred_perfect, pred_imperfect,
    models_perfect, models_imperfect.
    """
    ds = xr.open_dataset(path)
    pred_perfect = ds["pred_perfect"].load() if "pred_perfect" in ds else None
    pred_imperfect = ds["pred_imperfect"].load() if "pred_imperfect" in ds else None
    models_perfect = (
        [str(v) for v in pred_perfect["model"].values] if pred_perfect is not None else []
    )
    models_imperfect = (
        [str(v) for v in pred_imperfect["model"].values] if pred_imperfect is not None else []
    )
    domain = str(ds.attrs.get("domain", path.stem.split("_", 1)[0].upper()))
    metric_key = str(ds.attrs.get("metric", ""))
    ds.close()
    return {
        "domain": domain,
        "metric_key": metric_key,
        "pred_perfect": pred_perfect,
        "pred_imperfect": pred_imperfect,
        "models_perfect": models_perfect,
        "models_imperfect": models_imperfect,
    }


# ---------------------------------------------------------------------------
# Outlier helpers (fig02 / fig022)
# ---------------------------------------------------------------------------
def _robust_limits(values: list[float], *, iqr_factor: float = OUTLIER_IQR_FACTOR) -> tuple[float, float] | None:
    clean = [v for v in values if np.isfinite(v)]
    if len(clean) < 4:
        return None
    arr = np.asarray(clean, dtype=float)
    q1, q3 = np.percentile(arr, [25, 75])
    iqr = q3 - q1
    if iqr > 0:
        return (
            float(q1 - iqr_factor * iqr),
            float(q3 + iqr_factor * iqr),
        )
    median = float(np.median(arr))
    mad = float(np.median(np.abs(arr - median)))
    if mad == 0:
        return None
    spread = 3.0 * 1.4826 * mad
    return median - spread, median + spread


# ---------------------------------------------------------------------------
# Map helpers used by spatial figures
# ---------------------------------------------------------------------------
def _resolve_plot_coords(field: xr.DataArray) -> tuple[np.ndarray, np.ndarray, str, str]:
    y_dim, x_dim = _spatial_dims(field)
    lon_name = next((n for n in ("lon", "longitude") if n in field.coords), None)
    lat_name = next((n for n in ("lat", "latitude") if n in field.coords), None)
    if lon_name is not None and lat_name is not None:
        return field[lon_name].values, field[lat_name].values, lat_name, lon_name
    return field[y_dim].values, field[x_dim].values, y_dim, x_dim


def _try_import_cartopy():
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        return ccrs, cfeature, True
    except ImportError:
        return None, None, False


def _map_projection(domain: str, ccrs):
    if ccrs is None:
        return None
    return ccrs.PlateCarree()


def _add_map_features(ax, cfeature) -> None:
    if cfeature is None:
        return
    try:
        ax.coastlines(resolution="50m", linewidth=0.5, color="#222222", alpha=0.9)
        ax.add_feature(cfeature.BORDERS, linewidth=0.25, edgecolor="#555555", alpha=0.7)
    except Exception:
        pass


def _set_map_extent(ax, lon: np.ndarray, lat: np.ndarray, ccrs) -> None:
    if ccrs is None:
        return
    try:
        ax.set_extent(
            [float(np.nanmin(lon)), float(np.nanmax(lon)),
             float(np.nanmin(lat)), float(np.nanmax(lat))],
            crs=ccrs.PlateCarree(),
        )
    except Exception:
        pass


def _symmetric_limit(arrays: list[np.ndarray | None], *, percentile: float = 98.0) -> float:
    values = []
    for arr in arrays:
        if arr is None:
            continue
        clean = arr[np.isfinite(arr)]
        if clean.size:
            values.append(np.abs(clean))
    if not values:
        return 1.0
    stacked = np.concatenate(values)
    limit = float(np.nanpercentile(stacked, percentile))
    return max(limit, 1e-6)


# ---------------------------------------------------------------------------
# Period bias via evaluation.indices + diagnostics.bias_index
# ---------------------------------------------------------------------------
def _bias_metric_by_key(key: str) -> BiasMetricSpec:
    for metric in BIAS_METRICS:
        if metric.key == key:
            return metric
    raise KeyError(key)


def _import_index_function(index_path: str):
    module_name, func_name = index_path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, func_name)


def open_pair(
    path_pred: Path,
    path_truth: Path,
    variable: str,
    *,
    domain: str,
) -> tuple[xr.Dataset, xr.Dataset]:
    with xr.open_dataset(path_pred) as pred_ds, xr.open_dataset(path_truth) as truth_ds:
        pred_da = _normalise_units(
            pred_ds[variable].load(), variable, domain=domain, is_truth=False,
        )
        truth_da = _normalise_units(
            truth_ds[variable].load(), variable, domain=domain, is_truth=True,
        )
    pred = xr.Dataset({variable: pred_da})
    truth = xr.Dataset({variable: truth_da})
    return xr.align(pred, truth, join="inner")


def _deterministic_member_index(n_members: int, selection_context: str) -> int:
    digest = hashlib.sha256(selection_context.encode("utf-8")).hexdigest()
    return int(digest, 16) % n_members


def _deterministic_member_indices(
    n_available: int, n_select: int, selection_context: str,
) -> list[int]:
    n_select = min(n_select, n_available)
    indices: list[int] = []
    seen: set[int] = set()
    attempt = 0
    while len(indices) < n_select:
        ctx = f"{selection_context}|{attempt}"
        idx = _deterministic_member_index(n_available, ctx)
        if idx not in seen:
            seen.add(idx)
            indices.append(idx)
        attempt += 1
    return sorted(indices)


def _rename_member_dim(ds: xr.Dataset) -> xr.Dataset:
    for name in MEMBER_DIMS:
        if name in ds.dims:
            if name != "member":
                return ds.rename({name: "member"})
            return ds
    return ds


def _reduce_member_dim(ds: xr.Dataset, strategy: str, selection_context: str) -> xr.Dataset:
    ds = _rename_member_dim(ds)
    if "member" not in ds.dims:
        return ds
    if strategy == "mean":
        return ds.mean("member", skipna=True)
    if strategy == "member_mean":
        n_available = ds.sizes["member"]
        if DEFAULT_N_MEMBERS < n_available:
            indices = _deterministic_member_indices(
                n_available, DEFAULT_N_MEMBERS, selection_context,
            )
            return ds.isel(member=indices)
        return ds
    raise ValueError(f"Unknown member strategy: {strategy}")


def abs_mean_field(field: xr.DataArray, land_mask: np.ndarray | None = None) -> float:
    vals = np.asarray(field.values, dtype=float)
    if land_mask is not None:
        vals = apply_land_mask_values(vals, land_mask)
    vals = np.abs(vals).ravel()
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan")
    return float(np.mean(vals))


def _bias_index_field(
    pred_ds: xr.Dataset,
    truth_ds: xr.Dataset,
    metric: BiasMetricSpec,
) -> xr.DataArray:
    import evaluation.diagnostics as diagnostics

    index_fn = _import_index_function(metric.index_fn)
    result = diagnostics.bias_index(
        x0=truth_ds,
        x1=pred_ds,
        index_fn=index_fn,
        season=None,
        var=metric.variable,
    )
    return result[metric.variable]


def compute_bias_field_and_abs_mean(
    pred_ds: xr.Dataset,
    truth_ds: xr.Dataset,
    metric: BiasMetricSpec,
    *,
    context: str,
) -> tuple[xr.DataArray, float]:
    """Return (bias field, abs_mean scalar) using evaluation.bias_index."""
    pred_ds = _rename_member_dim(pred_ds)
    truth_ds = _rename_member_dim(truth_ds)

    if metric.member_handling == "member_mean" and "member" in pred_ds.dims:
        pred_ds = _reduce_member_dim(pred_ds, "member_mean", context)
        member_fields: list[xr.DataArray] = []
        member_scalars: list[float] = []
        for idx in range(pred_ds.sizes["member"]):
            pred_i = pred_ds.isel(member=idx, drop=True)
            truth_i = (
                truth_ds.isel(member=idx, drop=True)
                if "member" in truth_ds.dims else truth_ds
            )
            bias_i = _bias_index_field(pred_i, truth_i, metric)
            member_fields.append(bias_i)
            member_scalars.append(abs_mean_field(bias_i))
        stacked = xr.concat(member_fields, dim="stacked_member")
        bias_field = stacked.mean("stacked_member", skipna=True)
        clean = [v for v in member_scalars if np.isfinite(v)]
        scalar = float(np.mean(clean)) if clean else float("nan")
        return bias_field, scalar

    pred_proc = _reduce_member_dim(pred_ds, metric.member_handling, context)
    truth_proc = _reduce_member_dim(truth_ds, metric.member_handling, f"{context}|gt")
    bias_field = _bias_index_field(pred_proc, truth_proc, metric)
    return bias_field, abs_mean_field(bias_field)


def model_has_bias_period_data(
    staging_root: Path, model: str, domain: str, period: str,
) -> bool:
    for condition in CONDITIONS:
        if not prediction_path(staging_root, model, domain, period, condition).exists():
            return False
    return True


# ---------------------------------------------------------------------------
# Bias abs-mean CSV + spatial bias NetCDF I/O
# ---------------------------------------------------------------------------
BIAS_FIELDNAMES = [
    "model", "model_class", "uses_orography",
    "domain", "metric", "period", "condition", "abs_mean_bias",
]


def bias_abs_mean_cache_path(cache_dir: Path, grid: str = GRID_ALL) -> Path:
    if grid == GRID_LAND:
        return cache_dir / CACHE_BIAS_ABS_MEAN_LAND
    return cache_dir / CACHE_BIAS_ABS_MEAN


def bias_abs_mean_shard_path(
    cache_dir: Path, domain: str, grid: str = GRID_ALL,
) -> Path:
    key = domain.lower()
    if grid == GRID_LAND:
        return cache_dir / f"bias_abs_mean_land_{key}.csv"
    return cache_dir / f"bias_abs_mean_{key}.csv"


def bias_spatial_dir(cache_dir: Path) -> Path:
    return cache_dir / "bias"


def bias_spatial_path(cache_dir: Path, domain: str, metric_key: str, period: str) -> Path:
    return bias_spatial_dir(cache_dir) / f"{domain.lower()}_{metric_key}_{period}.nc"


def bias_abs_mean_cache_is_complete(
    cache_dir: Path,
    domains: tuple[str, ...] = DOMAINS,
    grid: str = GRID_ALL,
) -> bool:
    combined = bias_abs_mean_cache_path(cache_dir, grid=grid)
    combined_domains: set[str] = set()
    if _csv_nonempty(combined):
        combined_domains = _domains_in_signal_rows(_read_bias_csv(combined))

    for domain in domains:
        shard = bias_abs_mean_shard_path(cache_dir, domain, grid=grid)
        if _csv_nonempty(shard):
            continue
        if domain in combined_domains:
            continue
        return False
    return True


def bias_spatial_cache_is_complete(
    cache_dir: Path,
    domains: tuple[str, ...],
    metric_keys: tuple[str, ...],
    periods: tuple[str, ...] = BIAS_PERIODS,
) -> bool:
    for domain in domains:
        for metric_key in metric_keys:
            for period in periods:
                path = bias_spatial_path(cache_dir, domain, metric_key, period)
                if not path.is_file() or path.stat().st_size == 0:
                    return False
    return True


def _read_bias_csv(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            row["uses_orography"] = row["uses_orography"] in {"True", "true", "1"}
            row["abs_mean_bias"] = float(row["abs_mean_bias"])
            row["model_class"] = model_class(row["model"])
            rows.append(row)
    return rows


def write_bias_abs_mean_cache(
    cache_dir: Path,
    rows: list[dict],
    *,
    domains: tuple[str, ...] | None = None,
    grid: str = GRID_ALL,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    if domains is None:
        domains = tuple(sorted(_domains_in_signal_rows(rows))) or DOMAINS

    for domain in domains:
        domain_rows = [r for r in rows if r["domain"] == domain]
        path = bias_abs_mean_shard_path(cache_dir, domain, grid=grid)
        with path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=BIAS_FIELDNAMES)
            writer.writeheader()
            writer.writerows(domain_rows)
        print(f"Wrote {path} ({len(domain_rows)} rows)")

    if set(domains) >= set(DOMAINS):
        path = bias_abs_mean_cache_path(cache_dir, grid=grid)
        with path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=BIAS_FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {path} ({len(rows)} rows)")


def _read_bias_abs_mean_cache_files(cache_dir: Path, grid: str) -> list[dict]:
    rows: list[dict] = []
    seen_domains: set[str] = set()

    for domain in DOMAINS:
        shard = bias_abs_mean_shard_path(cache_dir, domain, grid=grid)
        if _csv_nonempty(shard):
            rows.extend(_read_bias_csv(shard))
            seen_domains.add(domain)

    combined = bias_abs_mean_cache_path(cache_dir, grid=grid)
    if _csv_nonempty(combined):
        for row in _read_bias_csv(combined):
            if row["domain"] not in seen_domains:
                rows.append(row)
    return rows


def read_bias_abs_mean_cache(cache_dir: Path, grid: str = GRID_ALL) -> list[dict]:
    """Load bias abs-mean cache. ``grid='land'`` stitches land tasmax + all-point precip."""
    all_rows = _read_bias_abs_mean_cache_files(cache_dir, GRID_ALL)
    if not all_rows:
        raise FileNotFoundError(
            f"Incomplete bias abs-mean cache in {cache_dir}. "
            f"Run analyses/ESD/cache/build_cache.py (bias products) first.",
        )
    if grid != GRID_LAND:
        return all_rows

    land_rows = [
        r for r in _read_bias_abs_mean_cache_files(cache_dir, GRID_LAND)
        if metric_uses_land(r["metric"], GRID_LAND)
    ]
    if not land_rows:
        raise FileNotFoundError(
            f"Incomplete land bias abs-mean cache in {cache_dir}. "
            f"Run analyses/ESD/rebuild_land_cache.sh first.",
        )
    return land_rows + [
        r for r in all_rows if not metric_uses_land(r["metric"], GRID_LAND)
    ]


def write_bias_spatial_cache(
    cache_dir: Path,
    domain: str,
    metric: BiasMetricSpec,
    period: str,
    *,
    bias_perfect: dict[str, xr.DataArray],
    bias_imperfect: dict[str, xr.DataArray],
) -> None:
    out_dir = bias_spatial_dir(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = bias_spatial_path(cache_dir, domain, metric.key, period)

    models_perfect = sorted(bias_perfect)
    models_imperfect = sorted(bias_imperfect)
    if not models_perfect and not models_imperfect:
        print(f"Skip empty bias cache for {domain}/{metric.key}/{period}")
        return

    ref = next(iter(bias_perfect.values() if models_perfect else bias_imperfect.values()))
    y_dim, x_dim = _spatial_dims(ref)

    data_vars = {}
    if models_perfect:
        data_vars["bias_perfect"] = xr.concat(
            [bias_perfect[name].expand_dims(model=[name]) for name in models_perfect],
            dim="model",
        )
    if models_imperfect:
        data_vars["bias_imperfect"] = xr.concat(
            [bias_imperfect[name].expand_dims(model=[name]) for name in models_imperfect],
            dim="model",
        )

    ds = xr.Dataset(data_vars)
    ds.attrs.update(
        domain=domain,
        metric=metric.key,
        period=period,
        variable=metric.variable,
        index_fn=metric.index_fn,
        member_handling=metric.member_handling,
        n_models_perfect=len(models_perfect),
        n_models_imperfect=len(models_imperfect),
        y_dim=y_dim,
        x_dim=x_dim,
    )
    ds.to_netcdf(path)
    print(
        f"Wrote {path} ({len(models_perfect)} perfect, "
        f"{len(models_imperfect)} imperfect models)",
    )


def _bias_da_to_model_map(da: xr.DataArray | None) -> dict[str, xr.DataArray]:
    if da is None:
        return {}
    out: dict[str, xr.DataArray] = {}
    for name in da["model"].values:
        field = da.sel(model=name)
        if "model" in field.dims:
            field = field.squeeze("model", drop=True)
        elif "model" in field.coords:
            field = field.reset_coords("model", drop=True)
        out[str(name)] = _canonicalize_spatial(field)
    return out


def read_bias_spatial_cache(
    cache_dir: Path,
    domain: str,
    metric_key: str,
    period: str,
) -> dict[str, dict[str, xr.DataArray] | list[str] | str]:
    """Load spatial bias fields as per-model maps.

    Returns ``bias_perfect`` / ``bias_imperfect`` dicts keyed by catalog name,
    plus ``models_perfect``, ``models_imperfect``, ``domain``, ``metric_key``,
    and ``period``.
    """
    path = bias_spatial_path(cache_dir, domain, metric_key, period)
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(
            f"Missing spatial bias cache: {path}. "
            f"Run analyses/ESD/cache/build_cache.py --bias-only first.",
        )

    ds = xr.open_dataset(path)
    try:
        bias_perfect_da = ds["bias_perfect"].load() if "bias_perfect" in ds else None
        bias_imperfect_da = (
            ds["bias_imperfect"].load() if "bias_imperfect" in ds else None
        )
        domain_attr = str(ds.attrs.get("domain", domain))
        metric_attr = str(ds.attrs.get("metric", metric_key))
        period_attr = str(ds.attrs.get("period", period))
    finally:
        ds.close()

    bias_perfect = _bias_da_to_model_map(bias_perfect_da)
    bias_imperfect = _bias_da_to_model_map(bias_imperfect_da)
    return {
        "domain": domain_attr,
        "metric_key": metric_attr,
        "period": period_attr,
        "bias_perfect": bias_perfect,
        "bias_imperfect": bias_imperfect,
        "models_perfect": sorted(bias_perfect),
        "models_imperfect": sorted(bias_imperfect),
    }
