#!/usr/bin/env python3
"""
Area-mean index time series (historical / mid-century / end-century).

One PDF per domain. Columns = Perfect | Imperfect; rows = Mean / TXx /
(spacer) / SDII / Rx1day. Absolute index values (not climate-change signal).

Deterministic models: single line. Generative: ensemble mean + min–max shadow
over up to 5 members (random subset with fixed seed when more exist).

Default model selection: the top N models per index from
``agreement_biases/cache/agreement_counts.csv`` (same set in Perfect and
Imperfect). ``--best`` ranks by RMSE vs RCM per panel instead.

See README.md.
"""

from __future__ import annotations

import argparse
import csv
import sys
import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib import colors as mcolors
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
SHARED_CACHE = HERE.parents[1] / "cache"
ROOT = HERE.parents[3]
LOCAL_CACHE = HERE / "cache"
DEFAULT_AGREEMENT_CACHE = (
    HERE.parent / "agreement_biases" / "cache" / "agreement_counts.csv"
)

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SHARED_CACHE))

import cc_lib as cc  # noqa: E402

DOMAINS = cc.DOMAINS
PERIODS = cc.BIAS_PERIODS
CONDITIONS = cc.CONDITIONS
PERIOD_DATES = cc.PERIOD_DATES
DEFAULT_N_BEST = 4
MEMBER_SEED = 0
WET_THRESHOLD = 1.0
GAP_YEARS = 8.0

COLOR_RCM = "#111111"
COLOR_SPINE = "#333333"
COLOR_GRID = "#dddddd"

FONT_COL = 11
FONT_YLABEL = 9
FONT_TICK = 8
FONT_PERIOD = 8
FONT_LEGEND = 9
FONT_GUTTER = 12

PERIOD_LABELS = {
    "historical": "Historical",
    "mid_century": "Mid-century",
    "end_century": "End-century",
}


@dataclass(frozen=True)
class IndexSpec:
    key: str
    variable: str
    kind: str  # mean | extreme | sdii
    ylabel: str
    title: str


INDICES: tuple[IndexSpec, ...] = (
    IndexSpec("mean_tasmax", "tasmax", "mean", r"Mean [°C]", "Mean"),
    IndexSpec("txx", "tasmax", "extreme", r"TXx [°C]", "TXx"),
    IndexSpec("sdii", "pr", "sdii", r"SDII [mm d$^{-1}$]", "SDII"),
    IndexSpec("rx1day", "pr", "extreme", r"Rx1day [mm d$^{-1}$]", "Rx1day"),
)
VAR_GUTTER = {"tasmax": r"Tasmax", "pr": r"Pr"}


# ---------------------------------------------------------------------------
# Paths / helpers
# ---------------------------------------------------------------------------
def default_paths() -> tuple[Path, Path, Path]:
    return cc.default_paths()


def resample_code(freq: str) -> str:
    if freq == "annual":
        return "YS"
    if freq == "monthly":
        return "MS"
    raise ValueError(f"Unknown freq: {freq!r}; choose annual or monthly")


def cache_shard_path(
    cache_dir: Path,
    *,
    domain: str,
    metric: str,
    freq: str,
    period: str,
    condition: str,
    grid: str = cc.GRID_ALL,
) -> Path:
    """Shard path. ``grid='land'`` appends ``_land`` for tasmax metrics only."""
    suffix = "_land" if cc.metric_uses_land(metric, grid) else ""
    return (
        cache_dir
        / f"{domain.lower()}_{metric}_{freq}_{period}_{condition}{suffix}.nc"
    )


def indices_for_grid(grid: str) -> tuple[IndexSpec, ...]:
    """Metrics written for a cache build. Land builds tasmax only."""
    if grid == cc.GRID_LAND:
        return tuple(spec for spec in INDICES if spec.variable == "tasmax")
    return INDICES


# Qualitative pool used to pick N mutually distant colours (Lab maximin).
# Near-black (RCM) and light yellows are omitted.
_COLOR_CANDIDATES: tuple[str, ...] = (
    "#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#a65628", "#f781bf",
    "#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#a6761d",
    "#e69f00", "#56b4e9", "#009e73", "#0072b2", "#d55e00", "#cc79a7",
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
    "#e377c2", "#17becf", "#393b79", "#637939", "#8c6d31", "#843c39",
    "#7b4173", "#3182bd", "#e6550d", "#31a354", "#756bb1", "#ad494a",
    "#a55194", "#8ca252", "#bd9e39", "#6baed6", "#fd8d3c", "#74c476",
    "#9e9ac8", "#ce6dbd", "#8c6d31", "#c7e9c0", "#9ecae1",
)


def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    def _lin(channel: float) -> float:
        return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4

    red, green, blue = (_lin(float(v)) for v in rgb)
    x = 0.4124564 * red + 0.3575761 * green + 0.1804375 * blue
    y = 0.2126729 * red + 0.7151522 * green + 0.0721750 * blue
    z = 0.0193339 * red + 0.1191920 * green + 0.9503041 * blue
    xn, yn, zn = 0.95047, 1.0, 1.08883

    def _f(t: float) -> float:
        return t ** (1.0 / 3.0) if t > 0.008856 else (7.787 * t + 16.0 / 116.0)

    fx, fy, fz = _f(x / xn), _f(y / yn), _f(z / zn)
    return np.array([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)])


def _hex_to_lab(color: str) -> np.ndarray:
    return _srgb_to_lab(np.asarray(mcolors.to_rgb(color), dtype=float))


def _rel_luminance(color: str) -> float:
    r, g, b = mcolors.to_rgb(color)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _usable_candidates() -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for color in _COLOR_CANDIDATES:
        key = color.lower()
        if key in seen:
            continue
        lum = _rel_luminance(color)
        if lum < 0.14 or lum > 0.78:
            continue
        seen.add(key)
        out.append(color)
    return out


def _select_distinct_colors(n: int) -> list[str]:
    """Greedy maximin selection in CIE Lab from the qualitative pool."""
    if n <= 0:
        return []
    pool = _usable_candidates()
    labs = {color: _hex_to_lab(color) for color in pool}
    chosen: list[str] = [pool[0]]
    remaining = pool[1:]
    while len(chosen) < n and remaining:
        def _min_dist(color: str) -> float:
            lab = labs[color]
            return min(float(np.linalg.norm(lab - labs[c])) for c in chosen)

        best = max(remaining, key=_min_dist)
        chosen.append(best)
        remaining.remove(best)

    extra = 0
    while len(chosen) < n:
        hue = (extra * 0.61803398875) % 1.0
        sat = 0.88 if extra % 2 == 0 else 0.62
        val = 0.68 if extra % 3 == 0 else 0.84
        chosen.append(_color_from_hue_sv(hue, sat, val))
        extra += 1
    return chosen[:n]


def _color_from_hue_sv(hue: float, sat: float, val: float) -> str:
    return mcolors.to_hex(mcolors.hsv_to_rgb((float(hue) % 1.0, sat, val)))


def _model_family(name: str) -> str:
    """Strip variant suffixes so orog/v2 siblings share a family."""
    skip = {"orog", "v1", "v2", "linex", "bas", "mv"}
    parts = [
        part for part in name.lower().replace("_", "-").split("-")
        if part and part not in skip
    ]
    return "-".join(parts) or name.lower()


def _interleave_families(models: list[str]) -> list[str]:
    """Deal models round-robin by family so siblings are not adjacent."""
    families: dict[str, list[str]] = {}
    for name in sorted(models, key=str.lower):
        families.setdefault(_model_family(name), []).append(name)
    grouped = [families[key] for key in sorted(families)]
    ordered: list[str] = []
    depth = max((len(group) for group in grouped), default=0)
    for slot in range(depth):
        for group in grouped:
            if slot < len(group):
                ordered.append(group[slot])
    return ordered


def assign_model_colors(models: list[str]) -> dict[str, str]:
    """Perceptually distinct colours for the models in one figure."""
    ordered = _interleave_families(list(dict.fromkeys(models)))
    palette = _select_distinct_colors(len(ordered))
    return {name: palette[i] for i, name in enumerate(ordered)}


def select_member_indices(n_members: int, n_keep: int = cc.DEFAULT_N_MEMBERS) -> np.ndarray:
    if n_members <= n_keep:
        return np.arange(n_members, dtype=int)
    rng = np.random.default_rng(MEMBER_SEED)
    return np.sort(rng.choice(n_members, size=n_keep, replace=False))


def _spatial_area_mean(field: xr.DataArray) -> xr.DataArray:
    y_dim, x_dim = cc._spatial_dims(field)
    return field.mean(dim=(y_dim, x_dim), skipna=True)


def _apply_land_mask(da: xr.DataArray, land: np.ndarray) -> xr.DataArray:
    """Set sea cells to NaN so later skipna means average land only."""
    y_dim, x_dim = cc._spatial_dims(da)
    if land.shape != (int(da.sizes[y_dim]), int(da.sizes[x_dim])):
        raise ValueError(
            f"Land mask shape {land.shape} does not match "
            f"{y_dim}×{x_dim} {da.sizes[y_dim]}×{da.sizes[x_dim]}",
        )
    mask = xr.DataArray(land, dims=(y_dim, x_dim))
    return da.where(mask)


def _time_to_float_years(time_coord: xr.DataArray) -> np.ndarray:
    """Convert time coordinate to float years (month fraction for monthly)."""
    values = time_coord.values
    out = np.empty(len(values), dtype=float)
    for i, t in enumerate(values):
        if hasattr(t, "year"):
            out[i] = float(t.year) + (float(getattr(t, "month", 1)) - 1.0) / 12.0
            continue
        ts = pd.Timestamp(t)
        out[i] = float(ts.year) + (float(ts.month) - 1.0) / 12.0
    return out


def _align_time_coord(series: xr.DataArray) -> xr.DataArray:
    years = _time_to_float_years(series["time"])
    return series.assign_coords(time=("time", years))


def compute_index_series(
    da: xr.DataArray,
    *,
    kind: str,
    freq: str,
    land_mask: np.ndarray | None = None,
) -> xr.DataArray:
    """Spatial-then-area-mean index series along time (and optional member).

    ``land_mask`` (True = land) is applied before the temporal aggregate, so
    sea cells do not enter the mean or the annual/monthly maximum.
    """
    if land_mask is not None:
        da = _apply_land_mask(da, land_mask)
    code = resample_code(freq)
    mdim = cc._member_dim(da)

    def _one(field: xr.DataArray) -> xr.DataArray:
        if kind == "mean":
            agg = field.resample(time=code).mean(skipna=True)
        elif kind == "extreme":
            agg = field.resample(time=code).max(skipna=True)
        elif kind == "sdii":
            wet = field.where(field >= WET_THRESHOLD)
            agg = wet.resample(time=code).mean(skipna=True)
        else:
            raise ValueError(f"Unknown index kind: {kind!r}")
        return _spatial_area_mean(agg)

    if mdim is None:
        return _one(da).expand_dims(member=[0])

    n_members = int(da.sizes[mdim])
    keep = select_member_indices(n_members)
    parts = [
        _one(da.isel({mdim: int(i)})).expand_dims(member=[int(j)])
        for j, i in enumerate(keep)
    ]
    return xr.concat(parts, dim="member")


def open_loaded(path: Path, variable: str, *, domain: str, is_truth: bool) -> xr.DataArray:
    return cc.open_variable(path, variable, domain=domain, is_truth=is_truth).load()


# ---------------------------------------------------------------------------
# Cache build / load
# ---------------------------------------------------------------------------
def list_catalog_models(
    catalog_path: Path,
    staging_root: Path,
    domains: tuple[str, ...],
    cli_models: list[str] | None,
) -> list[dict]:
    selected = cc.resolve_models(cli_models)
    selected_set = set(selected) if selected is not None else None
    skip = cc.excluded_models()
    catalog = cc.load_catalog_models(catalog_path)
    out: list[dict] = []
    for entry in catalog:
        name = entry["name"]
        if name in skip:
            continue
        if selected_set is not None and name not in selected_set:
            continue
        if not _model_has_complete_data(staging_root, name, domains):
            continue
        mclass = cc.model_class(name, probabilistic=entry["probabilistic"])
        out.append({
            "name": name,
            "model_class": mclass,
            "uses_orography": entry["uses_orography"],
        })
    return sorted(out, key=lambda item: item["name"].lower())


def _model_has_complete_data(
    staging_root: Path,
    model: str,
    domains: tuple[str, ...],
) -> bool:
    for domain in domains:
        for period in PERIODS:
            for condition in CONDITIONS:
                path = cc.prediction_path(staging_root, model, domain, period, condition)
                if not path.is_file():
                    return False
    return True


def write_series_cache(
    path: Path,
    *,
    rcm: xr.DataArray,
    pred: xr.DataArray,
    models: list[str],
    model_classes: list[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rcm_out = _align_time_coord(rcm)
    if "member" in rcm_out.dims:
        rcm_out = rcm_out.isel(member=0, drop=True)
    rcm_out = rcm_out.squeeze(drop=True)
    pred_out = _align_time_coord(pred)
    pred_out = pred_out.assign_coords(model=("model", list(models)))
    ds = xr.Dataset(
        {
            "rcm": rcm_out,
            "pred": pred_out,
            "model_class": ("model", list(model_classes)),
        },
    )
    ds.to_netcdf(path)
    ds.close()


def read_series_cache(path: Path) -> xr.Dataset:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing timeseries cache shard: {path}. "
            f"Run without --plot-only (add --force to rebuild).",
        )
    return xr.open_dataset(path)


def cache_is_complete(
    cache_dir: Path,
    *,
    domains: tuple[str, ...],
    freq: str,
    metrics: tuple[IndexSpec, ...] = INDICES,
    grid: str = cc.GRID_ALL,
) -> bool:
    for domain in domains:
        for metric in metrics:
            for period in PERIODS:
                for condition in CONDITIONS:
                    path = cache_shard_path(
                        cache_dir,
                        domain=domain,
                        metric=metric.key,
                        freq=freq,
                        period=period,
                        condition=condition,
                        grid=grid,
                    )
                    if not path.is_file():
                        return False
    return True


def _pad_members(parts: list[xr.DataArray]) -> xr.DataArray:
    max_members = max(int(p.sizes.get("member", 1)) for p in parts)
    padded: list[xr.DataArray] = []
    for part in parts:
        n_mem = int(part.sizes.get("member", 1))
        if n_mem < max_members:
            fill_coords = list(range(n_mem, max_members))
            template = part.isel(member=0, drop=True)
            fill = template.expand_dims(member=fill_coords) * np.nan
            part = xr.concat([part, fill], dim="member")
        padded.append(part)
    return xr.concat(padded, dim="model")


def _series_land_mask(
    da: xr.DataArray,
    *,
    domain: str,
    variable: str,
    grid: str,
    reported: set[str],
) -> np.ndarray | None:
    """Land mask for tasmax under ``grid='land'``. None otherwise."""
    if not cc.variable_uses_land(variable, grid):
        return None
    land = cc.land_mask_for_field(da, domain)
    if domain not in reported:
        n_land = int(np.count_nonzero(land))
        print(
            f"  {domain} land cells: {n_land}/{land.size} "
            f"({100.0 * n_land / land.size:.1f}%)",
            flush=True,
        )
        reported.add(domain)
    return land


def build_cache(
    cache_dir: Path,
    *,
    data_root: Path,
    staging_root: Path,
    catalog_path: Path,
    domains: tuple[str, ...],
    freq: str,
    cli_models: list[str] | None,
    force: bool,
    grid: str = cc.GRID_ALL,
) -> list[dict]:
    models = list_catalog_models(catalog_path, staging_root, domains, cli_models)
    if not models:
        raise RuntimeError("No models with complete staging data after filters.")
    built = indices_for_grid(grid)
    print(
        f"Building timeseries cache ({freq}, grid={grid}) for {len(models)} model(s) "
        f"× domains={domains} × metrics={[s.key for s in built]} …",
        flush=True,
    )

    by_variable: dict[str, list[IndexSpec]] = {}
    for spec in built:
        by_variable.setdefault(spec.variable, []).append(spec)

    reported_land: set[str] = set()

    for domain in domains:
        for period in PERIODS:
            truth_file = cc.truth_path(data_root, domain, period)
            if not truth_file.is_file():
                raise FileNotFoundError(f"Missing RCM truth: {truth_file}")

            rcm_series: dict[str, xr.DataArray] = {}
            for variable, specs in by_variable.items():
                da = open_loaded(truth_file, variable, domain=domain, is_truth=True)
                land = _series_land_mask(
                    da, domain=domain, variable=variable, grid=grid,
                    reported=reported_land,
                )
                for spec in specs:
                    rcm_series[spec.key] = compute_index_series(
                        da, kind=spec.kind, freq=freq, land_mask=land,
                    )

            for condition in CONDITIONS:
                # Skip only if all metric shards exist and not forcing.
                shards = [
                    cache_shard_path(
                        cache_dir,
                        domain=domain,
                        metric=spec.key,
                        freq=freq,
                        period=period,
                        condition=condition,
                        grid=grid,
                    )
                    for spec in built
                ]
                if (not force) and all(p.is_file() for p in shards):
                    print(
                        f"  skip existing {domain}/{period}/{condition}",
                        flush=True,
                    )
                    continue

                pred_parts: dict[str, list[xr.DataArray]] = {s.key: [] for s in built}
                classes: list[str] = []
                kept_names: list[str] = []

                for meta in models:
                    model = meta["name"]
                    pred_file = cc.prediction_path(
                        staging_root, model, domain, period, condition,
                    )
                    if not pred_file.is_file():
                        print(f"  skip missing {pred_file}", flush=True)
                        continue
                    print(f"  {domain}/{period}/{condition}/{model}", flush=True)
                    kept_names.append(model)
                    classes.append(meta["model_class"])
                    for variable, specs in by_variable.items():
                        da = open_loaded(
                            pred_file, variable, domain=domain, is_truth=False,
                        )
                        land = _series_land_mask(
                            da, domain=domain, variable=variable, grid=grid,
                            reported=reported_land,
                        )
                        for spec in specs:
                            series = compute_index_series(
                                da, kind=spec.kind, freq=freq, land_mask=land,
                            )
                            pred_parts[spec.key].append(
                                series.expand_dims(model=[model]),
                            )

                if not kept_names:
                    print(
                        f"  warning: no models for {domain}/{period}/{condition}",
                        flush=True,
                    )
                    continue

                for spec in built:
                    path = cache_shard_path(
                        cache_dir,
                        domain=domain,
                        metric=spec.key,
                        freq=freq,
                        period=period,
                        condition=condition,
                        grid=grid,
                    )
                    if path.is_file() and not force:
                        continue
                    pred = _pad_members(pred_parts[spec.key])
                    write_series_cache(
                        path,
                        rcm=rcm_series[spec.key],
                        pred=pred,
                        models=kept_names,
                        model_classes=classes,
                    )
                    print(f"  wrote {path.name}", flush=True)

    return models


def models_from_cache_sample(
    cache_dir: Path, domain: str, freq: str, grid: str = cc.GRID_ALL,
) -> list[dict]:
    sample = cache_shard_path(
        cache_dir,
        domain=domain,
        metric=INDICES[0].key,
        freq=freq,
        period=PERIODS[0],
        condition=CONDITIONS[0],
        grid=grid,
    )
    ds = read_series_cache(sample)
    try:
        names = [str(m) for m in ds["model"].values]
        if "model_class" in ds:
            classes = [str(c) for c in np.asarray(ds["model_class"].values)]
        else:
            classes = [cc.model_class(n) for n in names]
        return [
            {
                "name": n,
                "model_class": c,
                "uses_orography": ("-orog" in n) or ("_orog" in n),
            }
            for n, c in zip(names, classes)
        ]
    finally:
        ds.close()


# ---------------------------------------------------------------------------
# Model selection
# ---------------------------------------------------------------------------
def load_agreement_best(
    path: Path,
    *,
    n_best: int,
) -> tuple[dict[str, list[str]], dict[str, dict]]:
    """Top-N models per metric from agreement_biases (n_total, then name)."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing agreement cache: {path}\n"
            "Generate it with:\n"
            "  cd analyses/ESD/figures/agreement_biases\n"
            "  python generate_figure.py",
        )
    ranked: dict[str, list[tuple[int, str]]] = defaultdict(list)
    seen: dict[str, set[str]] = defaultdict(set)
    meta: dict[str, dict] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            metric = str(row["metric"])
            model = str(row["model"])
            if model in seen[metric]:
                continue
            seen[metric].add(model)
            ranked[metric].append((int(row["n_total"]), model))
            meta[model] = {
                "name": model,
                "model_class": str(row.get("model_class", "")),
                "uses_orography": str(row.get("uses_orography", "")).lower()
                in {"true", "1"},
            }

    chosen: dict[str, list[str]] = {}
    for metric, items in ranked.items():
        items.sort(key=lambda item: (-item[0], item[1].lower()))
        chosen[metric] = [name for _, name in items[:n_best]]
    return chosen, meta


def series_rmse_vs_rcm(pred: xr.DataArray, rcm: xr.DataArray) -> float:
    if "member" in pred.dims:
        pred_mean = pred.mean("member", skipna=True)
    else:
        pred_mean = pred
    a, b = xr.align(pred_mean, rcm, join="inner")
    diff = np.asarray(a.values, dtype=float).ravel() - np.asarray(b.values, dtype=float).ravel()
    mask = np.isfinite(diff)
    if not mask.any():
        return float("nan")
    return float(np.sqrt(np.mean(diff[mask] ** 2)))


def select_best_models_for_panel(
    cache_dir: Path,
    *,
    domain: str,
    metric: str,
    condition: str,
    freq: str,
    n_best: int,
    candidate_models: list[str] | None = None,
    verbose: bool = True,
    grid: str = cc.GRID_ALL,
) -> list[str]:
    """Lowest RMSE vs RCM pooled over the three periods for this condition."""
    scores: dict[str, list[float]] = {}
    for period in PERIODS:
        path = cache_shard_path(
            cache_dir,
            domain=domain,
            metric=metric,
            freq=freq,
            period=period,
            condition=condition,
            grid=grid,
        )
        ds = read_series_cache(path)
        try:
            models = [str(m) for m in ds["model"].values]
            rcm = ds["rcm"]
            for model in models:
                if candidate_models is not None and model not in candidate_models:
                    continue
                pred = ds["pred"].sel(model=model)
                rmse = series_rmse_vs_rcm(pred, rcm)
                if np.isfinite(rmse):
                    scores.setdefault(model, []).append(rmse)
        finally:
            ds.close()

    ranked = sorted(
        (
            (model, float(np.mean(vals)))
            for model, vals in scores.items()
            if vals
        ),
        key=lambda item: item[1],
    )
    chosen = [m for m, _ in ranked[:n_best]]
    if chosen and verbose:
        detail = ", ".join(f"{m} ({s:.3g})" for m, s in ranked[:n_best])
        print(f"  best {domain}/{metric}/{condition}: {detail}", flush=True)
    return chosen


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def period_year_start(period: str) -> int:
    return int(PERIOD_DATES[period].split("-")[0])


def period_year_end(period: str) -> int:
    return int(PERIOD_DATES[period].split("-")[1])


def period_plot_offset(period: str) -> float:
    starts = {
        "historical": 0.0,
        "mid_century": 20.0 + GAP_YEARS,
        "end_century": 40.0 + 2.0 * GAP_YEARS,
    }
    return starts[period]


def to_plot_x(time_years: np.ndarray, period: str) -> np.ndarray:
    t0 = period_year_start(period)
    offset = period_plot_offset(period)
    return offset + (np.asarray(time_years, dtype=float) - float(t0))


def period_mid_x(period: str) -> float:
    t0 = period_year_start(period)
    t1 = period_year_end(period)
    return period_plot_offset(period) + 0.5 * (t1 - t0)


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(COLOR_SPINE)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(
        axis="both",
        which="both",
        direction="out",
        length=3.0,
        width=0.6,
        colors=COLOR_SPINE,
    )
    ax.grid(axis="y", color=COLOR_GRID, linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)


def period_tick_positions() -> tuple[list[float], list[str]]:
    ticks: list[float] = []
    labels: list[str] = []
    for period in PERIODS:
        t0 = period_year_start(period)
        t1 = period_year_end(period)
        for year in (t0, t1):
            ticks.append(float(period_plot_offset(period) + (year - t0)))
            labels.append(str(year))
    return ticks, labels


def load_panel_series(
    cache_dir: Path,
    *,
    domain: str,
    metric: str,
    condition: str,
    freq: str,
    models: list[str],
    grid: str = cc.GRID_ALL,
) -> tuple[
    dict[str, tuple[np.ndarray, np.ndarray]],
    dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]],
]:
    rcm_by_period: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    model_series: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {
        m: {} for m in models
    }

    for period in PERIODS:
        path = cache_shard_path(
            cache_dir,
            domain=domain,
            metric=metric,
            freq=freq,
            period=period,
            condition=condition,
            grid=grid,
        )
        ds = read_series_cache(path)
        try:
            rcm = ds["rcm"]
            t = np.asarray(rcm["time"].values, dtype=float)
            y = np.asarray(rcm.values, dtype=float).ravel()
            rcm_by_period[period] = (to_plot_x(t, period), y)

            available = {str(m) for m in ds["model"].values}
            for model in models:
                if model not in available:
                    continue
                pred = ds["pred"].sel(model=model)
                t_p = np.asarray(pred["time"].values, dtype=float)
                if "member" in pred.dims:
                    ordered = pred.transpose("member", "time")
                    vals = np.asarray(ordered.values, dtype=float)
                    mean = np.nanmean(vals, axis=0)
                    lo = np.nanmin(vals, axis=0)
                    hi = np.nanmax(vals, axis=0)
                else:
                    mean = lo = hi = np.asarray(pred.values, dtype=float).ravel()
                model_series[model][period] = (
                    to_plot_x(t_p, period), mean, lo, hi,
                )
        finally:
            ds.close()

    return rcm_by_period, model_series


def plot_panel(
    ax: plt.Axes,
    cache_dir: Path,
    *,
    domain: str,
    metric: IndexSpec,
    condition: str,
    freq: str,
    models: list[str],
    model_meta: dict[str, dict],
    color_map: dict[str, str],
    show_ylabel: bool,
    show_period_labels: bool,
    grid: str = cc.GRID_ALL,
) -> set[str]:
    rcm_by_period, model_series = load_panel_series(
        cache_dir,
        domain=domain,
        metric=metric.key,
        condition=condition,
        freq=freq,
        models=models,
        grid=grid,
    )
    plotted: set[str] = set()

    for period in PERIODS:
        x, y = rcm_by_period[period]
        ax.plot(x, y, color=COLOR_RCM, linewidth=1.6, zorder=5, solid_capstyle="round")

    for model in models:
        color = color_map[model]
        mclass = model_meta.get(model, {}).get("model_class", "deterministic")
        linestyle = "--" if mclass == "generative" else "-"
        for period in PERIODS:
            if period not in model_series.get(model, {}):
                continue
            x, mean, lo, hi = model_series[model][period]
            if mclass == "generative":
                ax.fill_between(
                    x, lo, hi, color=color, alpha=0.18, linewidth=0, zorder=2,
                )
            ax.plot(
                x, mean, color=color, linewidth=1.15, linestyle=linestyle,
                zorder=3, solid_capstyle="round",
            )
            plotted.add(model)

    ticks, labels = period_tick_positions()
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=FONT_TICK, rotation=30, ha="right")
    ax.set_ylabel(metric.ylabel if show_ylabel else "", fontsize=FONT_YLABEL)

    for period in ("mid_century", "end_century"):
        x0 = period_plot_offset(period) - GAP_YEARS / 2.0
        ax.axvline(x0, color="#cccccc", linewidth=0.7, linestyle=":", zorder=1)

    if show_period_labels:
        for period in PERIODS:
            ax.text(
                period_mid_x(period),
                1.03,
                PERIOD_LABELS[period],
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=FONT_PERIOD,
                color="#444444",
                clip_on=False,
            )

    _style_axes(ax)
    ax.tick_params(axis="y", labelsize=FONT_TICK)
    if not show_ylabel:
        ax.tick_params(axis="y", labelleft=False)
    return plotted


def generate_figure(
    cache_dir: Path,
    output_dir: Path,
    *,
    domain: str,
    freq: str,
    selection_mode: str,
    explicit_models: list[str] | None,
    n_best: int,
    all_models: list[dict],
    agreement_by_metric: dict[str, list[str]] | None = None,
    grid: str = cc.GRID_ALL,
) -> None:
    model_meta = {m["name"]: m for m in all_models}
    candidate_names = [m["name"] for m in all_models]

    fig = plt.figure(figsize=(10.5, 11.8))
    gs = fig.add_gridspec(
        5, 2,
        height_ratios=[1.0, 1.0, 0.22, 1.0, 1.0],
        hspace=0.36,
        wspace=0.12,
        left=0.11,
        right=0.98,
        top=0.92,
        bottom=0.16,
    )
    metric_gs_rows = (0, 1, 3, 4)
    axes = np.empty((len(INDICES), 2), dtype=object)
    for row_idx, gs_row in enumerate(metric_gs_rows):
        for col_idx in range(2):
            sharex = axes[0, 0] if (row_idx, col_idx) != (0, 0) else None
            sharey = axes[row_idx, 0] if col_idx == 1 else None
            axes[row_idx, col_idx] = fig.add_subplot(
                gs[gs_row, col_idx], sharex=sharex, sharey=sharey,
            )

    legend_models: list[str] = []
    seen_legend: set[str] = set()
    panel_models: list[list[list[str]]] = [
        [[] for _ in CONDITIONS] for _ in INDICES
    ]

    for row_idx, metric in enumerate(INDICES):
        for col_idx, condition in enumerate(CONDITIONS):
            if selection_mode == "models":
                models = list(explicit_models or [])
            elif selection_mode == "agreement":
                models = list((agreement_by_metric or {}).get(metric.key, []))
            elif selection_mode == "best":
                models = select_best_models_for_panel(
                    cache_dir,
                    domain=domain,
                    metric=metric.key,
                    condition=condition,
                    freq=freq,
                    n_best=n_best,
                    candidate_models=candidate_names,
                    grid=grid,
                )
            else:
                models = list(candidate_names)
            panel_models[row_idx][col_idx] = models
            for name in models:
                if name not in seen_legend:
                    legend_models.append(name)
                    seen_legend.add(name)

    color_map = assign_model_colors(legend_models)

    for row_idx, metric in enumerate(INDICES):
        for col_idx, condition in enumerate(CONDITIONS):
            ax = axes[row_idx, col_idx]
            models = panel_models[row_idx][col_idx]
            plot_panel(
                ax,
                cache_dir,
                domain=domain,
                metric=metric,
                condition=condition,
                freq=freq,
                models=models,
                model_meta=model_meta,
                color_map=color_map,
                show_ylabel=(col_idx == 0),
                show_period_labels=(row_idx == 0),
                grid=grid,
            )
            if row_idx == 0:
                ax.set_title(
                    condition.capitalize(),
                    fontweight="bold",
                    fontsize=FONT_COL,
                    pad=18,
                )

    for ax in axes.ravel():
        ax.tick_params(axis="x", labelbottom=True)

    for var_key, row_indices in (("tasmax", (0, 1)), ("pr", (2, 3))):
        top = axes[row_indices[0], 0].get_position()
        bot = axes[row_indices[1], 0].get_position()
        y_mid = 0.5 * (top.y1 + bot.y0)
        fig.text(
            0.025,
            y_mid,
            VAR_GUTTER[var_key],
            rotation=90,
            va="center",
            ha="center",
            fontsize=FONT_GUTTER,
            fontweight="bold",
        )

    handles: list = [
        Line2D([0], [0], color=COLOR_RCM, linewidth=1.8, label="RCM"),
    ]
    for model in legend_models:
        mclass = model_meta.get(model, {}).get("model_class", "deterministic")
        handles.append(
            Line2D(
                [0], [0],
                color=color_map[model],
                linewidth=1.4,
                linestyle="--" if mclass == "generative" else "-",
                label=model,
            ),
        )

    ncol = min(5, max(1, len(handles)))
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=ncol,
        frameon=False,
        fontsize=FONT_LEGEND,
        bbox_to_anchor=(0.5, 0.005),
        columnspacing=1.2,
        handletextpad=0.5,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = cc.pdf_stem(output_dir / f"timeseries_{freq}_{domain}", grid)
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {stem}.pdf", flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "figs")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=LOCAL_CACHE,
        help="Local timeseries cache directory",
    )
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--staging-root", type=Path, default=None)
    parser.add_argument("--catalog-path", type=Path, default=None)
    parser.add_argument(
        "--domains",
        nargs="+",
        choices=DOMAINS,
        default=None,
        metavar="DOMAIN",
    )
    parser.add_argument(
        "--freq",
        choices=("annual", "monthly"),
        default="annual",
        help="Temporal aggregation (default: annual)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        metavar="MODEL",
        help="Plot these DL models in every panel (+ RCM)",
    )
    parser.add_argument(
        "--best",
        action="store_true",
        help="Per-panel: top N models by RMSE vs RCM (pooled over 3 periods)",
    )
    parser.add_argument(
        "--n-best",
        type=int,
        default=DEFAULT_N_BEST,
        help=(
            f"Number of models per index from agreement_biases "
            f"(default: {DEFAULT_N_BEST}); also used with --best"
        ),
    )
    parser.add_argument(
        "--agreement-cache",
        type=Path,
        default=DEFAULT_AGREEMENT_CACHE,
        help="agreement_biases agreement_counts.csv",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild cache shards even if they exist",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Plot from local cache only (do not read staging NetCDFs)",
    )
    cc.add_grid_argument(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.n_best < 1:
        raise ValueError("--n-best must be >= 1")
    if args.models is not None and args.best:
        raise ValueError("Use either --models or --best, not both")

    domains = cc.resolve_domains(args.domains)
    data_root, staging_root, catalog_path = default_paths()
    data_root = args.data_root or data_root
    staging_root = args.staging_root or staging_root
    catalog_path = args.catalog_path or catalog_path
    freq = args.freq

    if args.models is not None:
        selection_mode = "models"
    elif args.best:
        selection_mode = "best"
    else:
        selection_mode = "agreement"
        if args.grid == cc.GRID_LAND and args.agreement_cache == DEFAULT_AGREEMENT_CACHE:
            args.agreement_cache = DEFAULT_AGREEMENT_CACHE.with_name(
                "agreement_counts_land.csv",
            )
        print(
            f"No --models/--best; using agreement_biases top {args.n_best} "
            f"per index from {args.agreement_cache}",
            flush=True,
        )

    complete = cache_is_complete(
        args.cache_dir, domains=domains, freq=freq,
        metrics=indices_for_grid(args.grid), grid=args.grid,
    )
    need_build = args.force or not complete

    if args.plot_only and not complete:
        raise RuntimeError(
            f"Incomplete timeseries cache in {args.cache_dir} for freq={freq}. "
            f"Re-run without --plot-only (optionally with --force).",
        )

    # Cache must contain the full candidate set for --best rankings.
    # For --models, only those models are required (smoke / focused plots).
    cache_model_filter = args.models if selection_mode == "models" else None

    if not args.plot_only and need_build:
        all_models = build_cache(
            args.cache_dir,
            data_root=data_root,
            staging_root=staging_root,
            catalog_path=catalog_path,
            domains=domains,
            freq=freq,
            cli_models=cache_model_filter,
            force=args.force,
            grid=args.grid,
        )
    elif args.plot_only:
        all_models = models_from_cache_sample(
            args.cache_dir, domains[0], freq, grid=args.grid,
        )
    else:
        print(f"Using existing cache in {args.cache_dir}", flush=True)
        all_models = models_from_cache_sample(
            args.cache_dir, domains[0], freq, grid=args.grid,
        )

    agreement_by_metric: dict[str, list[str]] | None = None
    if selection_mode == "agreement":
        agreement_by_metric, agreement_meta = load_agreement_best(
            args.agreement_cache, n_best=args.n_best,
        )
        missing_metrics = [
            spec.key for spec in INDICES if spec.key not in agreement_by_metric
        ]
        if missing_metrics:
            print(
                f"Warning: no agreement rows for {', '.join(missing_metrics)}",
                flush=True,
            )
        needed = {name for names in agreement_by_metric.values() for name in names}
        have = {m["name"] for m in all_models}
        for name in sorted(needed - have):
            extra = agreement_meta.get(name, {})
            all_models.append({
                "name": name,
                "model_class": extra.get("model_class", cc.model_class(name)),
                "uses_orography": extra.get(
                    "uses_orography",
                    ("-orog" in name) or ("_orog" in name),
                ),
            })
        print("Agreement top models (same set in Perfect and Imperfect):", flush=True)
        for spec in INDICES:
            names = agreement_by_metric.get(spec.key, [])
            print(f"  {spec.key}: {', '.join(names) or 'none'}", flush=True)

    if args.models is not None:
        allow = set(args.models)
        filtered = [m for m in all_models if m["name"] in allow]
        missing = sorted(allow - {m["name"] for m in filtered})
        if missing:
            # Still allow plotting if present in cache under another sample domain.
            for name in missing:
                filtered.append({
                    "name": name,
                    "model_class": cc.model_class(name),
                    "uses_orography": ("-orog" in name) or ("_orog" in name),
                })
        all_models = filtered

    excluded = sorted(cc.excluded_models())
    if excluded:
        print(f"Excluding: {', '.join(excluded)}", flush=True)

    print(
        f"timeseries: domains={domains} freq={freq} mode={selection_mode} "
        f"n_models_meta={len(all_models)}",
        flush=True,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for domain in domains:
            generate_figure(
                args.cache_dir,
                args.output_dir,
                domain=domain,
                freq=freq,
                selection_mode=selection_mode,
                explicit_models=args.models,
                n_best=args.n_best,
                all_models=all_models,
                agreement_by_metric=agreement_by_metric,
                grid=args.grid,
            )


if __name__ == "__main__":
    main()
